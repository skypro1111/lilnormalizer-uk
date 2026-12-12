#!/usr/bin/env python3
"""Part 1 pretraining: char-span MLM + optional Contextual Feature Distillation (training time only).

Mode A (default, --teacher ""):
  Spans of 3-8 characters are replaced by <mask> (~15% of tokens), and Part 1 (embedding +
  conv stem + 6 transformer layers) restores them via a tied char MLM head (thrown away).

Mode B (--teacher FacebookAI/xlm-roberta-large):
  Masked Feature Distillation (Data2Vec style) + char-span MLM:
  The frozen teacher runs in bf16 (no_grad) on the UNMASKED text and produces contextual
  hidden states (mean of its last 4 layers, layer-normalized per token). Student Part 1
  encodes the MASKED text (15% char-span masking + byte dropout) and projects each character
  state via a train-time-only MLP to match the teacher's contextual representation of the
  subword covering that character (cosine + MSE loss, masked chars weighted 2x), alongside
  char-span MLM. The projector and MLM head are discarded on save: `encoder.pt` holds ONLY
  Part 1 weights (`emb.`, `stem.`, `layers.`, `ln.`) + the exact normalizer vocab, so
  `train.py --init-encoder CKPT` adds ZERO inference parameters and ZERO latency.

Corpus: .txt, .jsonl (fields original/verbalized/text), or .jsonl.zst (read-only via zstd).
Strict leak control: --exclude-eval drops any sentence matching val/test/external eval sets,
and --heldout drops any line containing a held-out English word.

Example (GPU):
  python3 scripts/pretrain_encoder.py \
      --vocab-file data/normalizer/train.jsonl \
      --train-file data/normalizer/train.jsonl \
      --corpus data/unlabeled_uk.jsonl.zst \
      --exclude-eval data/normalizer/val.jsonl data/normalizer/test.jsonl \
      --heldout data/normalizer/heldout_words.json \
      --teacher FacebookAI/xlm-roberta-large \
      --out runs/enc_distill --device cuda --bf16 --steps 30000 --batch-size 128
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from lilnormalizer import data as D  # noqa: E402
from lilnormalizer.model import ModelConfig, Part1, Rope, TextNormalizer  # noqa: E402
from lilnormalizer.vocab import MASK, PAD, Vocab  # noqa: E402

ENCODER_PREFIXES = ("emb.", "stem.", "layers.", "ln.")
_LAT_WORD = re.compile(r"[A-Za-z]{2,}")


def _open_lines(path: str):
    """Yield raw lines from .txt, .jsonl, or .jsonl.zst (read-only)."""
    if path.endswith(".zst"):
        try:
            import zstandard as zstd
            with open(path, "rb") as fh:
                dctx = zstd.ZstdDecompressor()
                with dctx.stream_reader(fh) as reader:
                    for line in io.TextIOWrapper(reader, encoding="utf-8"):
                        yield line
            return
        except ImportError:
            proc = subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE, text=True, encoding="utf-8")
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    yield line
            finally:
                proc.stdout.close()
                proc.wait()
            return
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield line


def load_exclusions(paths: list[str], heldout_path: str | None) -> tuple[set[str], set[str]]:
    excl: set[str] = set()
    for p in paths:
        if not p or not Path(p).exists():
            continue
        for line in _open_lines(p):
            s = line.strip()
            if not s:
                continue
            if p.endswith(".jsonl") or p.endswith(".jsonl.zst"):
                r = json.loads(s)
                for k in ("original", "verbalized", "text"):
                    if r.get(k):
                        excl.add(r[k].strip().lower())
            else:
                excl.add(s.lower())
    held: set[str] = set()
    if heldout_path and Path(heldout_path).exists():
        hw = json.load(open(heldout_path, encoding="utf-8"))
        held = {w.lower() for w in hw.get("held_val", []) + hw.get("held_test", [])}
    return excl, held


def read_corpus(paths: list[str], max_chars: int, excl: set[str] | None = None,
                held: set[str] | None = None, max_lines: int | None = None) -> list[str]:
    excl = excl or set()
    held = held or set()
    out: list[str] = []
    dropped = 0
    for p in paths:
        if not p or not Path(p).exists():
            continue
        is_jsonl = p.endswith(".jsonl") or p.endswith(".jsonl.zst")
        for line in _open_lines(p):
            s = line.strip()
            if not s:
                continue
            cands = []
            if is_jsonl:
                r = json.loads(s)
                for k in ("original", "verbalized", "text"):
                    if r.get(k):
                        t = r[k].replace("*", "") if k == "text" else r[k]
                        cands.append(t.replace("\n", " ").strip())
            else:
                cands.append(s)
            for t in cands:
                if not t:
                    continue
                t = t[:max_chars]
                tl = t.lower()
                if tl in excl or (held and any(w in held for w in _LAT_WORD.findall(tl))):
                    dropped += 1
                    continue
                out.append(t)
                if max_lines and len(out) >= max_lines:
                    print(f"read_corpus: capped at {len(out)} lines (dropped {dropped} leaks)", flush=True)
                    return out
    if dropped:
        print(f"read_corpus: kept {len(out)} lines, dropped {dropped} eval/heldout matches", flush=True)
    return out


def build_corpus(train: str, dst: str):
    seen, n = set(), 0
    with open(dst, "w", encoding="utf-8") as f:
        for r in D.read_jsonl(train):
            for t in (r["original"], r["verbalized"]):
                t = t.replace("\n", " ")
                if t not in seen:
                    seen.add(t)
                    f.write(t + "\n")
                    n += 1
    print(f"wrote {n} lines to {dst}")


def mask_spans(ids: list[int], rng: random.Random, ratio=0.15, lo=3, hi=8):
    n = len(ids)
    target = max(1, int(round(n * ratio)))
    masked = [False] * n
    cnt, tries = 0, 0
    while cnt < target and tries < 50:
        tries += 1
        ln = rng.randint(lo, hi)
        s = rng.randrange(0, max(1, n - ln + 1))
        for k in range(s, min(n, s + ln)):
            if not masked[k]:
                masked[k] = True
                cnt += 1
    inp = [MASK if m else t for t, m in zip(ids, masked)]
    lab = [t if m else PAD for t, m in zip(ids, masked)]
    return inp, lab


def align_chars_to_subwords(char_offs: list[int], subword_offsets: list[tuple[int, int]]) -> list[int]:
    """Map each student token position t (owning char index char_offs[t]) to the teacher
    subword index j whose [cs, ce) span covers char_offs[t], or -1 if unmapped."""
    # Build char_idx -> subword_idx map (special tokens have cs == ce == 0 and are skipped).
    if not char_offs:
        return []
    max_c = max(char_offs) + 1
    c2sw = [-1] * max_c
    for j, (cs, ce) in enumerate(subword_offsets):
        if ce <= cs:
            continue
        hi = min(ce, max_c)
        for c in range(cs, hi):
            if c >= 0:
                c2sw[c] = j
    return [c2sw[c] if 0 <= c < max_c else -1 for c in char_offs]


class MLM(nn.Module):
    def __init__(self, cfg: ModelConfig, teacher_dim: int = 0):
        super().__init__()
        self.rope = Rope(cfg.d // cfg.heads, cfg.max_pos)
        self.enc = Part1(cfg, self.rope)
        self.head = nn.Linear(cfg.d, cfg.vocab_size, bias=False)
        self.head.weight = self.enc.emb.weight
        self.proj = None
        if teacher_dim > 0:
            hid = max(cfg.d * 2, 512)
            self.proj = nn.Sequential(nn.Linear(cfg.d, hid), nn.GELU(), nn.Linear(hid, teacher_dim))
        self.apply(TextNormalizer._init)

    def forward(self, ids, mask, return_hidden: bool = False):
        h = self.enc.encode(ids, mask)
        logits = self.head(h)
        if return_hidden:
            return logits, h
        return logits


def distill_feature_loss(student_h: torch.Tensor, proj: nn.Module, teacher_h: torch.Tensor,
                         sw_idx: torch.Tensor, masked_tok: torch.Tensor,
                         masked_weight: float = 2.0) -> tuple[torch.Tensor, float]:
    """Aligned masked feature distillation loss (0.5 * (1 - cos) + 0.5 * MSE on LN-normalized teacher).

    student_h: (B, L, d), teacher_h: (B, T_sub, D_t) float32 LN-normalized,
    sw_idx: (B, L) long (-1 = ignore), masked_tok: (B, L) bool.
    """
    valid = sw_idx >= 0
    if not valid.any():
        return student_h.sum() * 0.0, 0.0
    b_idx, t_idx = valid.nonzero(as_tuple=True)
    s_vec = proj(student_h[b_idx, t_idx]).float()                 # (M, D_t)
    t_vec = teacher_h[b_idx, sw_idx[b_idx, t_idx]].float()        # (M, D_t)
    w = torch.where(masked_tok[b_idx, t_idx], masked_weight, 1.0)
    cos = F.cosine_similarity(s_vec, t_vec, dim=-1)
    cos_loss = ((1.0 - cos) * w).sum() / w.sum()
    mse = (F.mse_loss(s_vec, t_vec, reduction="none").mean(dim=-1) * w).sum() / w.sum()
    return 0.5 * cos_loss + 0.5 * mse, float(cos.detach().mean().item())


def save_encoder(out: Path, model: MLM, vocab: Vocab, cfg: ModelConfig, step: int, meta: dict):
    enc_sd = {k: v for k, v in model.enc.state_dict().items() if k.startswith(ENCODER_PREFIXES)}
    ck = {"encoder": enc_sd, "vocab": vocab.to_dict(), "config": cfg.to_dict(), "step": step, **meta}
    torch.save(ck, out / "encoder.tmp")
    os.replace(out / "encoder.tmp", out / "encoder.pt")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build-corpus", action="store_true")
    p.add_argument("--train-file", default="data/normalizer/train.jsonl")
    p.add_argument("--corpus", nargs="*", default=["data/normalizer/pretrain_corpus.txt"])
    p.add_argument("--train-mix", type=float, default=0.35,
                   help="fraction of each batch sampled from --train-file when external --corpus is also given")
    p.add_argument("--exclude-eval", nargs="*",
                   default=["data/normalizer/val.jsonl", "data/normalizer/test.jsonl"])
    p.add_argument("--heldout", default="data/normalizer/heldout_words.json")
    p.add_argument("--max-corpus-lines", type=int, default=None)
    p.add_argument("--vocab-file", default="data/normalizer/train.jsonl")
    p.add_argument("--vocab-min-count", type=int, default=3)
    p.add_argument("--teacher", default="",
                   help="HF encoder model for feature distillation (e.g. FacebookAI/xlm-roberta-large); '' = MLM only")
    p.add_argument("--teacher-layers", type=int, default=4, help="average the last K teacher layers")
    p.add_argument("--w-distill", type=float, default=1.0)
    p.add_argument("--w-mlm", type=float, default=0.25)
    p.add_argument("--masked-distill-weight", type=float, default=2.0)
    p.add_argument("--out", default="runs/normalizer/pretrain")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--max-chars", type=int, default=256)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    os.chdir(os.environ.get("NORMALIZER_WORKDIR", ROOT))
    if a.build_corpus:
        build_corpus(a.train_file, "data/normalizer/pretrain_corpus.txt")
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    excl, held = load_exclusions(a.exclude_eval, a.heldout)
    print(f"exclusions: {len(excl)} eval texts, {len(held)} held-out English words", flush=True)

    texts = []
    for r in D.read_jsonl(a.vocab_file):
        texts += [r["original"], r["verbalized"]]
    vocab = Vocab.build(texts, a.vocab_min_count)

    ext_corpus = read_corpus(a.corpus, a.max_chars, excl=excl, held=held, max_lines=a.max_corpus_lines)
    train_corpus: list[str] = []
    if a.train_file and Path(a.train_file).exists() and a.train_mix > 0 and a.train_file not in a.corpus:
        train_corpus = read_corpus([a.train_file], a.max_chars, excl=excl, held=held)
    if not ext_corpus and train_corpus:
        ext_corpus, train_corpus = train_corpus, []
    assert ext_corpus, "empty pretrain corpus"
    print(f"ext_corpus={len(ext_corpus):,} train_corpus={len(train_corpus):,} vocab={len(vocab)}", flush=True)

    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    teacher = None
    tok = None
    teacher_dim = 0
    if a.teacher:
        from transformers import AutoModel, AutoTokenizer
        print(f"loading frozen teacher {a.teacher}...", flush=True)
        tok = AutoTokenizer.from_pretrained(a.teacher, use_fast=True)
        teacher = AutoModel.from_pretrained(a.teacher, torch_dtype=torch.bfloat16 if a.bf16 else torch.float32)
        teacher.eval().to(dev)
        for param in teacher.parameters():
            param.requires_grad_(False)
        teacher_dim = int(teacher.config.hidden_size)
        print(f"teacher ready: hidden_size={teacher_dim}, layers={a.teacher_layers}", flush=True)

    cfg = ModelConfig(vocab_size=len(vocab))
    model = MLM(cfg, teacher_dim=teacher_dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)

    start_step = 0
    ckpt_last = out / "last_pretrain.pt"
    if a.resume and ckpt_last.exists():
        ck = torch.load(ckpt_last, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        rng = random.Random(a.seed + start_step)
        print(f"resumed pretrain from step {start_step}", flush=True)

    meta = {"teacher": a.teacher, "teacher_layers": a.teacher_layers, "distill": bool(teacher)}
    log = open(out / "metrics.jsonl", "a")
    t0 = time.time()
    model.train()
    use_bf16 = a.bf16 and dev.type in ("cuda", "cpu", "mps")

    for step in range(start_step + 1, a.steps + 1):
        lr = a.lr * min(1.0, step / a.warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / a.steps))))
        for g in opt.param_groups:
            g["lr"] = lr

        batch_texts: list[str] = []
        for _ in range(a.batch_size):
            if train_corpus and rng.random() < a.train_mix:
                batch_texts.append(rng.choice(train_corpus))
            else:
                batch_texts.append(rng.choice(ext_corpus))

        enc_items = [vocab.encode(t, byte_dropout=0.05, rng=rng) for t in batch_texts]
        L = max(len(ids) for ids, _ in enc_items)
        ids = torch.full((len(batch_texts), L), PAD, dtype=torch.long)
        lab = torch.full((len(batch_texts), L), PAD, dtype=torch.long)
        mask = torch.zeros((len(batch_texts), L), dtype=torch.bool)
        for b, (t_ids, _) in enumerate(enc_items):
            inp, tg = mask_spans(t_ids, rng)
            ids[b, :len(t_ids)] = torch.tensor(inp)
            lab[b, :len(t_ids)] = torch.tensor(tg)
            mask[b, :len(t_ids)] = True

        sw_idx = None
        teacher_h = None
        if teacher is not None and tok is not None:
            t_enc = tok(batch_texts, padding=True, truncation=True, max_length=256,
                        return_offsets_mapping=True, return_tensors="pt")
            off_maps = t_enc.pop("offset_mapping").tolist()
            sw_idx = torch.full((len(batch_texts), L), -1, dtype=torch.long)
            for b, (_, c_offs) in enumerate(enc_items):
                al = align_chars_to_subwords(c_offs, off_maps[b])
                sw_idx[b, :len(al)] = torch.tensor(al, dtype=torch.long)
            t_enc = {k: v.to(dev, non_blocking=dev.type == "cuda") for k, v in t_enc.items()}
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                tout = teacher(**t_enc, output_hidden_states=True)
                hs = torch.stack(tout.hidden_states[-a.teacher_layers:], dim=0).mean(dim=0).float()
                teacher_h = F.layer_norm(hs, (hs.shape[-1],))
            sw_idx = sw_idx.to(dev, non_blocking=dev.type == "cuda")

        ids = ids.to(dev, non_blocking=dev.type == "cuda")
        lab = lab.to(dev, non_blocking=dev.type == "cuda")
        mask = mask.to(dev, non_blocking=dev.type == "cuda")

        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, h = model(ids, mask, return_hidden=True)

        mlm_loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), lab.view(-1), ignore_index=PAD)
        cos_val = 0.0
        if teacher is not None and model.proj is not None:
            d_loss, cos_val = distill_feature_loss(h, model.proj, teacher_h, sw_idx, lab != PAD,
                                                   masked_weight=a.masked_distill_weight)
            loss = a.w_distill * d_loss + a.w_mlm * mlm_loss
        else:
            d_loss = mlm_loss * 0.0
            loss = mlm_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % a.log_every == 0 or step == a.steps:
            with torch.no_grad():
                sel = lab != PAD
                acc = (logits.argmax(-1)[sel] == lab[sel]).float().mean().item()
            rec = {"step": step, "loss": round(loss.item(), 4), "mlm": round(mlm_loss.item(), 4),
                   "distill": round(d_loss.item(), 4), "cos": round(cos_val, 4),
                   "acc": round(acc, 4), "lr": round(lr, 7), "sec": round(time.time() - t0, 1)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % a.save_every == 0 or step == a.steps:
            save_encoder(out, model, vocab, cfg, step, meta)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step},
                       out / "last_pretrain.tmp")
            os.replace(out / "last_pretrain.tmp", ckpt_last)
    log.close()
    print(f"pretrain done step {a.steps} in {time.time() - t0:.0f}s -> {out / 'encoder.pt'}", flush=True)


if __name__ == "__main__":
    main()
