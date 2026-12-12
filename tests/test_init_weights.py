"""--init-weights: full-model init from a checkpoint, identical and expanded vocabulary."""
import importlib.util
import json
from pathlib import Path

import torch

from lilnormalizer.init_weights import VOCAB_KEYS, init_from_checkpoint, new_vocab
from lilnormalizer.vocab import FIRST_CHAR, Vocab

from .helpers import ROWS, tiny_model, vocab

ROOT = Path(__file__).resolve().parents[1]


def load_train():
    spec = importlib.util.spec_from_file_location("train_script", ROOT / "scripts/train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ckpt(model, v):
    return {"model": model.state_dict(), "config": model.cfg.to_dict(), "vocab": v.to_dict(), "step": 1234}


def _texts(rows):
    for r in rows:
        yield r["original"]
        yield r["verbalized"]


def _same_outputs(m1, m2, v1, v2, text):
    """Encoder states and class logits for a text made only of shared characters."""
    out = []
    for m, v in ((m1, v1), (m2, v2)):
        m.eval()
        ids, _ = v.encode(text)
        x = torch.tensor([ids])
        with torch.no_grad():
            out.append(m.part1.encode(x, torch.ones_like(x, dtype=torch.bool)))
    return out


def test_identical_vocab_loads_exactly():
    v = vocab()
    m = tiny_model(v)
    model, v2, cfg, st = init_from_checkpoint(_ckpt(m, v), _texts(ROWS), "extend", min_count=1, dropout=0.0)
    assert st["identical_vocab"] and v2.chars == v.chars and cfg.vocab_size == len(v)
    a, b = m.state_dict(), model.state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_expanded_vocab_maps_by_character():
    v = vocab()
    m = tiny_model(v)
    extra = [{"original": "Ціна 5…7 грн 🤩", "verbalized": "від п'яти до семи гривень"}]
    for policy in ("extend", "rebuild"):
        model, v2, cfg, st = init_from_checkpoint(_ckpt(m, v), _texts(ROWS + extra), policy, min_count=1, dropout=0.0)
        assert not st["identical_vocab"]
        assert "…" in v2.chars and "🤩" in v2.chars and set(v.chars) <= set(v2.chars)
        if policy == "extend":
            assert v2.chars[: len(v.chars)] == v.chars  # old ids unchanged
        sd_old, sd_new = m.state_dict(), model.state_dict()
        for k in VOCAB_KEYS:
            o, n = sd_old[k], sd_new[k]
            assert n.shape[0] == len(v2)
            assert torch.equal(n[:FIRST_CHAR], o[:FIRST_CHAR])          # specials + bytes by id
            for i, ch in enumerate(v.chars):                              # characters by string
                assert torch.equal(n[v2.char_to_id[ch]], o[FIRST_CHAR + i])
        # tied output projection stays tied
        assert model.part3.out.weight.data_ptr() == model.part3.tok.weight.data_ptr()
        for k in sd_old:
            if k not in VOCAB_KEYS:
                assert torch.equal(sd_old[k], sd_new[k]), k
        h1, h2 = _same_outputs(m, model, v, v2, ROWS[2]["original"])
        assert torch.allclose(h1, h2, atol=1e-6)


def test_reuse_policy_keeps_old_vocab():
    v = vocab()
    nv = new_vocab(v, ["…… 🤩🤩🤩"], "reuse", 1)
    assert nv.chars == v.chars


def test_train_cli_init_weights(tmp_path):
    """train.py --init-weights runs a few steps from a checkpoint with an expanded vocabulary."""
    v = vocab()
    m = tiny_model(v)
    ck = tmp_path / "init.pt"
    torch.save(_ckpt(m, v), ck)
    rows = ROWS + [dict(ROWS[2], original="Нове… речення 🤩", verbalized="Нове… речення 🤩", spans=[])]
    f = tmp_path / "train.jsonl"
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    out = tmp_path / "run"
    load_train().main(["--train-file", str(f), "--vocab-file", str(f), "--val-file", "", "--heldout", "", "--out", str(out),
            "--device", "cpu", "--steps", "3", "--batch-size", "2", "--warmup", "1", "--save-every", "3",
            "--log-every", "1", "--vocab-min-count", "1", "--init-weights", str(ck)])
    cfg = json.loads((out / "config.json").read_text())
    st = cfg["init_weights"]
    assert st["init_step"] == 1234 and st["policy"] == "extend" and "…" in st["new_chars"]
    last = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    assert last["step"] == 3 and "…" in Vocab.from_dict(last["vocab"]).chars
    assert last["config"]["d"] == m.cfg.d and last["config"]["vocab_size"] == st["vocab_size"]
