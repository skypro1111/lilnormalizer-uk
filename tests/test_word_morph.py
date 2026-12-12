"""v3 train-time-only word_morph_head: targets, gradient into Part 1, never in best.pt / inference."""
import importlib.util
import json
import random
from pathlib import Path

import pytest
import torch

from lilnormalizer import taxonomy as tx
from lilnormalizer.data import Encoder, WordMorph, collate, wm_key
from lilnormalizer.infer import Normalizer
from lilnormalizer.init_weights import init_from_checkpoint
from lilnormalizer.model import WordMorphHead
from lilnormalizer.vocab import Vocab

from .helpers import ROWS, tiny_model, vocab

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "normalizer"


def _mask(attr, *vals):
    idx = tx.WM_ATTRS[attr]
    return sum(1 << idx.index(v) for v in vals)


WORDS = {
    "книг": [_mask("upos", "NOUN"), _mask("case", "GEN"), _mask("gender", "FEM"), _mask("number", "PL")],
    "просто": [_mask("upos", "OTHER"), _mask("case", "NA"), _mask("gender", "NA"), _mask("number", "NA")],
    "речення": [_mask("upos", "NOUN"), _mask("case", "NOM", "GEN", "ACC"), _mask("gender", "NEUT"), _mask("number", "SG", "PL")],
    "х": [_mask("upos", "OTHER"), _mask("case", "NA"), _mask("gender", "NA"), _mask("number", "NA")],
}


def load_train():
    spec = importlib.util.spec_from_file_location("train_script", ROOT / "scripts/train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_targets_last_char_token_and_skips():
    text = "Просто 4 книг, 2х3 м, ПРОСТО речення."
    v = Vocab.build([text], 1)
    wm = WordMorph(WORDS)
    ids, offs = v.encode(text)
    t = wm.targets(text, offs)
    ends = [offs[p] for p, _ in t]
    # "Просто" (last char 5), "книг" (12), "ПРОСТО" (25 .. lowercased key), "речення"; the `х` inside 2х3 is skipped
    assert ends == [text.index("Просто") + 5, text.index("книг") + 3, text.index("ПРОСТО") + 5, text.index("речення") + 6]
    assert t[1][1] == WORDS["книг"]
    assert wm_key("обʼєкт") == wm_key("об’єкт") == "об'єкт"


def test_collate_masks_and_gradient_reaches_part1():
    v = vocab()
    m = tiny_model(v)
    head = WordMorphHead(m.cfg.d, 32, dropout=0.0)
    enc = Encoder(v, word_morph=WordMorph(WORDS))
    batch = collate([enc(r) for r in ROWS])
    assert "wm_b" in batch and len(batch["wm_b"]) >= 2
    for a, k in enumerate(tx.WM_SIZES):
        assert batch["wm_allowed"][a].shape == (len(batch["wm_b"]), k)
        assert batch["wm_allowed"][a].any(-1).all()
    out = m.losses(batch, weights={"word_morph": 1.0, "crf": 0.0, "cls": 0.0, "morph": 0.0, "dec": 0.0},
                   word_morph_head=head)
    assert out["word_morph"] > 0 and all(f"wm_{n}" in out for n in tx.WM_NAMES)
    out["loss"].backward()
    g = m.part1.layers[0].attn.qkv.weight.grad
    assert g is not None and g.abs().sum() > 0           # the auxiliary loss trains Part 1
    assert m.part3.out.weight.grad is None or m.part3.out.weight.grad.abs().sum() == 0
    # the head is not a submodule: the model's state dict has no word-morph key
    assert not any("morph_head" in k or k.startswith("wm") for k in m.state_dict())


def test_losses_unchanged_without_head():
    v = vocab()
    m = tiny_model(v)
    m.eval()
    b1 = collate([Encoder(v)(r) for r in ROWS])
    b2 = collate([Encoder(v, word_morph=WordMorph(WORDS))(r) for r in ROWS])
    torch.manual_seed(0)
    l1 = m.losses(b1)["loss"]
    torch.manual_seed(0)
    l2 = m.losses(b2)["loss"]
    assert torch.allclose(l1, l2)


def test_train_cli_best_pt_has_no_head(tmp_path):
    """train.py --augment --word-morph-weight: best.pt = plain v2 format, last.pt carries the head, resume works."""
    rows = [dict(r, split="train", id=f"r{i}") for i, r in enumerate(ROWS)]
    f = tmp_path / "train.jsonl"
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    wmf = tmp_path / "wm.json"
    wmf.write_text(json.dumps({"attrs": tx.WM_ATTRS, "words": WORDS}, ensure_ascii=False))
    out = tmp_path / "run"
    args = ["--train-file", str(f), "--vocab-file", str(f), "--val-file", str(f), "--heldout", "", "--out", str(out),
            "--device", "cpu", "--steps", "3", "--batch-size", "2", "--warmup", "1", "--save-every", "3",
            "--eval-every", "3", "--eval-rows", "2", "--log-every", "1", "--vocab-min-count", "1",
            "--augment", "--disagree-file", "", "--word-morph-weight", "0.15", "--word-morph-file", str(wmf)]
    load_train().main(args)
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    last = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    assert "word_morph_head" not in best and "word_morph_head" in last
    nz = Normalizer.from_checkpoint(str(out / "best.pt"))
    assert set(best["model"]) == set(nz.model.state_dict())
    assert sum(p.numel() for p in nz.model.parameters()) == sum(t.numel() for k, t in best["model"].items()
                                                                if k != "part3.out.weight")
    assert nz.normalize(ROWS[2]["original"]) is not None
    metrics = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]
    assert any("word_morph" in m for m in metrics)
    load_train().main(args[:args.index("--steps") + 1] + ["4"] + args[args.index("--steps") + 2:] + ["--resume"])
    last = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    assert last["step"] == 4


@pytest.mark.skipif(not (ROOT / "work/norm_v2/best.pt").exists() or not (DATA / "train.jsonl").exists(),
                    reason="work/norm_v2/best.pt or data not present")
def test_init_weights_v2_best_reproduces_300_val_rows():
    """--init-weights work/norm_v2/best.pt on the v3 train vocabulary (extend) normalizes 300 val rows exactly like v2."""
    ckp = ROOT / "work/norm_v2/best.pt"
    ck = torch.load(ckp, map_location="cpu", weights_only=True)
    ref = Normalizer.from_checkpoint(str(ckp))
    old = set(Vocab.from_dict(ck["vocab"]).chars)
    rows = [json.loads(l) for l in open(DATA / "val.jsonl")]
    rows = [r for r in rows if set(r["original"]) <= old]
    random.Random(0).shuffle(rows)
    rows = rows[:300]
    texts = (t for l in open(DATA / "train.jsonl") for r in [json.loads(l)] for t in (r["original"], r["verbalized"]))
    torch.set_num_threads(4)
    model, v, cfg, st = init_from_checkpoint(ck, texts, "extend", 3, dropout=ck["config"]["dropout"])
    assert st["vocab_size"] > st["old_vocab_size"] and set(st["new_chars"]) == set("^•℃")
    model.eval()
    got = Normalizer(model, v, torch.device("cpu")).analyze_batch([r["original"] for r in rows])
    exp = ref.analyze_batch([r["original"] for r in rows])
    assert sum(g["output"] == e["output"] for g, e in zip(got, exp)) == 300
