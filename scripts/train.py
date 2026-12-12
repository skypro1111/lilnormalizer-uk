#!/usr/bin/env python3
"""Joint training of the 3-part normalizer.

loss = crf + λ_cls·class + λ_morph·form/case (marginal over morph_alts) + λ_dec·verbalizer

Part 3 is conditioned on a per-span mix of predicted soft distributions and the
teacher distribution; the teacher share starts at --tf-start and is annealed
linearly to 0 by --tf-end-frac of training, so late training (and inference) see
predicted distributions only.

v3 (V3_BRIEF.md, train time only; inference and best.pt are unchanged):
  --augment                 online augmentation of TRAIN rows (src/augment.py): noun disagreement from
                            --disagree-file, typography (№ × ² °C decimal dot, ranges, ISO currency codes,
                            apostrophes) and brackets; val/test rows are never augmented
  --word-morph-weight W     adds W * loss of a WordMorphHead on Part 1 (upos/case/gender/number of every
                            Cyrillic word, targets from --word-morph-file). The head is NOT part of the model:
                            best.pt has exactly the v2 keys; last.pt keeps it under "word_morph_head" for --resume

Example (GPU):
  python scripts/train.py --out runs/normalizer/v1 --device cuda --bf16 --prefetch 6
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from lilnormalizer import data as D  # noqa: E402
from lilnormalizer.evaluation import evaluate, summary_line  # noqa: E402
from lilnormalizer.infer import Normalizer  # noqa: E402
from lilnormalizer.init_weights import init_from_checkpoint  # noqa: E402
from lilnormalizer.augment import Augmenter  # noqa: E402
from lilnormalizer.model import ModelConfig, TextNormalizer, WordMorphHead  # noqa: E402
from lilnormalizer.vocab import Vocab  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-file", default="data/normalizer/train.jsonl")
    p.add_argument("--val-file", default="data/normalizer/val.jsonl")
    p.add_argument("--vocab-file", default="data/normalizer/train.jsonl",
                   help="jsonl whose original+verbalized texts define the char vocabulary")
    p.add_argument("--vocab-min-count", type=int, default=3)
    p.add_argument("--heldout", default="data/normalizer/heldout_words.json")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                   ("mps" if torch.backends.mps.is_available() else "cpu"))
    p.add_argument("--steps", type=int, default=80000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr-frac", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--ff", type=int, default=1024)
    p.add_argument("--enc-layers", type=int, default=6)
    p.add_argument("--dec-layers", type=int, default=4)
    p.add_argument("--byte-dropout", type=float, default=0.05,
                   help="share of symbol/emoji chars sent to the byte fallback in training")
    p.add_argument("--tf-start", type=float, default=0.3)
    p.add_argument("--tf-end-frac", type=float, default=0.6)
    p.add_argument("--w-cls", type=float, default=0.5)
    p.add_argument("--w-morph", type=float, default=0.3)
    p.add_argument("--w-dec", type=float, default=1.0)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--no-tf32", action="store_true")
    p.add_argument("--prefetch", type=int, default=0, help="DataLoader worker processes (fork)")
    p.add_argument("--init-encoder", default=None, help="checkpoint of pretrain_encoder.py")
    p.add_argument("--init-weights", default=None,
                   help="full TextNormalizer checkpoint (e.g. runs/normalizer/v1/best.pt) to fine-tune from: its weights "
                        "and model config (vocab remapped by character, see src/init_weights.py); fresh optimizer, "
                        "step 0 and a new LR schedule")
    p.add_argument("--init-vocab", default="extend", choices=["extend", "reuse", "rebuild"],
                   help="vocabulary with --init-weights: extend = checkpoint chars + new chars appended (default), "
                        "reuse = checkpoint vocab exactly, rebuild = built from --vocab-file and mapped by character")
    p.add_argument("--resume", action="store_true", help="continue from OUT/last.pt")
    p.add_argument("--augment", action="store_true", help="v3 online train-row augmentation (src/augment.py)")
    p.add_argument("--disagree-file", default="data/normalizer/disagree_v3.json",
                   help="noun-disagreement table for --augment (scripts/build_v3_tables.py); '' = typography only")
    p.add_argument("--aug-p-noun", type=float, default=0.25, help="probability per table entry of a noun swap")
    p.add_argument("--aug-scale", type=float, default=1.0, help="multiply every typographic probability")
    p.add_argument("--word-morph-weight", type=float, default=0.0,
                   help="v3 weight of the train-time-only word-morphology head (0 = off)")
    p.add_argument("--word-morph-file", default="data/normalizer/word_morph_v3.json")
    p.add_argument("--word-morph-hidden", type=int, default=256)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=5000)
    p.add_argument("--eval-rows", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--limit", type=int, default=None, help="use only the first N train rows")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def git_commit() -> str:
    if os.environ.get("NORMALIZER_COMMIT"):
        return os.environ["NORMALIZER_COMMIT"]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def lr_at(step: int, a) -> float:
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    t = min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup))
    return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * t)))


def tf_at(step: int, a) -> float:
    end = a.tf_end_frac * a.steps
    return 0.0 if step >= end else a.tf_start * (1 - step / end)


def selection_score(m: dict) -> float:
    """Composite checkpoint selection score: weights non-heldout-English EM (0.50),
    overall EM (0.30) and Span F1 (0.20) so a handful of noisy held-out English vowel
    flips cannot outweigh real Ukrainian normalization and span-boundary gains."""
    se = m["sentence_em"]
    all_em = se["all"]["acc"] or 0.0
    non_en = se.get("non_heldout_english", {}).get("acc")
    sf1 = m["span_boundary"]["f1"] or 0.0
    if non_en is None:
        return round(0.80 * all_em + 0.20 * sf1, 6)
    return round(0.50 * non_en + 0.30 * all_em + 0.20 * sf1, 6)


def _worker_init(_):
    torch.set_num_threads(1)


def save_ckpt(path: Path, model, opt, step, cfg, vocab, args, extra=None):
    ck = {"model": model.state_dict(), "opt": opt.state_dict() if opt else None, "step": step,
          "config": cfg.to_dict(), "vocab": vocab.to_dict(), "args": vars(args), "commit": git_commit()}
    if extra:
        ck.update(extra)
    tmp = path.with_suffix(".tmp")
    torch.save(ck, tmp)
    os.replace(tmp, path)


def main(argv=None):
    a = parse_args(argv)
    # relative data/run paths resolve against the repo root (or NORMALIZER_WORKDIR when the
    # code runs from an unpacked git archive, see train_gpu.sh)
    os.chdir(os.environ.get("NORMALIZER_WORKDIR", ROOT))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    resume = None
    if a.resume and (out / "last.pt").exists():
        resume = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    if a.init_weights and a.init_encoder:
        raise SystemExit("--init-weights and --init-encoder are exclusive")
    init_enc = torch.load(a.init_encoder, map_location="cpu", weights_only=True) if a.init_encoder and not resume else None
    init_full = torch.load(a.init_weights, map_location="cpu", weights_only=True) if a.init_weights and not resume else None
    init_stats = None

    # vocabulary: from the checkpoint we continue, else from the full model or encoder we start
    # from, else built
    model = None
    if resume:
        vocab = Vocab.from_dict(resume["vocab"])
    elif init_full:
        def texts():
            for r in D.read_jsonl(a.vocab_file):
                yield r["original"]
                yield r["verbalized"]
        model, vocab, cfg, init_stats = init_from_checkpoint(init_full, texts(), a.init_vocab, a.vocab_min_count,
                                                             dropout=a.dropout, seed=a.seed)
        print(f"init weights from {a.init_weights} (step {init_stats['init_step']}): vocab {init_stats['policy']} "
              f"{init_stats['old_vocab_size']} -> {init_stats['vocab_size']} tokens, new chars "
              f"{''.join(init_stats['new_chars'])!r}, dropped {''.join(init_stats['dropped_chars'])!r}", flush=True)
        del init_full
    elif init_enc:
        vocab = Vocab.from_dict(init_enc["vocab"])
    else:
        texts = []
        for r in D.read_jsonl(a.vocab_file):
            texts += [r["original"], r["verbalized"]]
        vocab = Vocab.build(texts, a.vocab_min_count)
    print(f"vocab {len(vocab)} tokens ({len(vocab.chars)} chars)", flush=True)

    rows = D.read_jsonl(a.train_file, a.limit)
    augmenter = None
    if a.augment:
        from lilnormalizer.augment import P_DEFAULT
        p = {k: min(1.0, v * a.aug_scale) for k, v in P_DEFAULT.items()}
        p["noun"] = a.aug_p_noun
        augmenter = Augmenter.from_files(a.disagree_file or None, p=p)
        print(f"augment: {len(augmenter.disagree)} rows with noun-disagreement entries, p={p}", flush=True)
    word_morph = D.WordMorph.load(a.word_morph_file) if a.word_morph_weight > 0 else None
    if word_morph:
        print(f"word morph: {len(word_morph.words)} word types, weight {a.word_morph_weight}", flush=True)
    enc = D.Encoder(vocab, byte_dropout=a.byte_dropout, augment=augmenter, word_morph=word_morph)
    ds = D.RowDataset(rows, enc)
    lengths = [len(r["original"]) for r in rows]
    sampler = D.BucketBatchSampler(lengths, a.batch_size, seed=a.seed + (resume["step"] if resume else 0))
    if a.prefetch > 0:
        import multiprocessing as mp
        loader = torch.utils.data.DataLoader(
            ds, batch_sampler=sampler, collate_fn=D.collate, num_workers=a.prefetch,
            multiprocessing_context=mp.get_context("fork"), worker_init_fn=_worker_init,
            persistent_workers=True, prefetch_factor=4, pin_memory=a.device.startswith("cuda"))
    else:
        loader = torch.utils.data.DataLoader(ds, batch_sampler=sampler, collate_fn=D.collate)
    it = iter(loader)          # forks the workers before CUDA/MPS is initialised

    dev = torch.device(a.device)
    if dev.type == "cuda" and not a.no_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if model is None:
        cfg = (ModelConfig(**resume["config"]) if resume else
               ModelConfig(vocab_size=len(vocab), d=a.d_model, heads=a.heads, ff=a.ff,
                           enc_layers=a.enc_layers, dec_layers=a.dec_layers, dropout=a.dropout))
        model = TextNormalizer(cfg)
    if init_enc and not resume:
        missing, unexpected = model.part1.load_state_dict(init_enc["encoder"], strict=False)
        print(f"init encoder from {a.init_encoder}: missing {len(missing)} (heads), unexpected {len(unexpected)}")
    model.to(dev)
    pb = model.param_breakdown()
    print("params " + " ".join(f"{k}={v:,}" for k, v in pb.items()), flush=True)
    wm_head = None
    if a.word_morph_weight > 0:
        wm_head = WordMorphHead(cfg.d, a.word_morph_hidden, dropout=cfg.dropout).to(dev)
        print(f"word_morph_head (train only, not in best.pt): {sum(p.numel() for p in wm_head.parameters()):,} params",
              flush=True)
    named = list(model.named_parameters()) + ([("wm." + n, p) for n, p in wm_head.named_parameters()] if wm_head else [])
    train_params = [p for _, p in named]

    decay = [p for n, p in named if p.dim() >= 2 and "emb" not in n and "tok" not in n]
    no_decay = [p for n, p in named if not (p.dim() >= 2 and "emb" not in n and "tok" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.98))
    step = 0
    best = -1.0
    best_tf0 = False
    if resume:
        model.load_state_dict(resume["model"])
        if wm_head is not None:
            if "word_morph_head" not in resume:
                raise SystemExit("--resume with --word-morph-weight > 0 needs a last.pt saved with the head")
            wm_head.load_state_dict(resume["word_morph_head"])
        opt.load_state_dict(resume["opt"])
        step = resume["step"]
        best = resume.get("best", -1.0)
        best_tf0 = resume.get("best_tf0", False)
        print(f"resumed from step {step}", flush=True)

    val_rows = D.read_jsonl(a.val_file) if a.val_file and Path(a.val_file).exists() else []
    if val_rows and a.eval_rows:
        random.Random(1).shuffle(val_rows)
        val_rows = val_rows[: a.eval_rows]
    held = set()
    if a.heldout and Path(a.heldout).exists():
        hw = json.load(open(a.heldout))
        held = set(hw.get("held_val", [])) | set(hw.get("held_test", []))

    with open(out / "config.json", "w") as f:
        json.dump({"args": vars(a), "config": cfg.to_dict(), "params": pb, "commit": git_commit(),
                   "init_weights": init_stats}, f, indent=1)
    log = open(out / "metrics.jsonl", "a")
    weights = {"cls": a.w_cls, "morph": a.w_morph, "dec": a.w_dec, "word_morph": a.word_morph_weight}
    last_extra = (lambda: {"word_morph_head": wm_head.state_dict()}) if wm_head is not None else (lambda: {})
    use_bf16 = a.bf16 and dev.type in ("cuda", "mps", "cpu")
    model.train()
    if wm_head is not None:
        wm_head.train()
    t0 = time.time()
    acc = {}
    n_acc = 0
    while step < a.steps:
        lr = lr_at(step, a)
        for g in opt.param_groups:
            g["lr"] = lr
        tf = tf_at(step, a)
        opt.zero_grad(set_to_none=True)
        for _ in range(a.grad_accum):
            batch = D.to_device(next(it), dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                ls = model.losses(batch, tf_ratio=tf, weights=weights, word_morph_head=wm_head)
            (ls["loss"] / a.grad_accum).backward()
            for k, v in ls.items():
                acc[k] = acc.get(k, 0.0) + float(v.detach())
            n_acc += 1
        gn = torch.nn.utils.clip_grad_norm_(train_params, a.clip)
        opt.step()
        step += 1
        if step % a.log_every == 0 or step == a.steps:
            rec = {"step": step, "lr": round(lr, 7), "tf": round(tf, 4), "gnorm": round(float(gn), 3),
                   "sec": round(time.time() - t0, 1)}
            rec.update({k: round(v / n_acc, 5) for k, v in acc.items()})
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            acc, n_acc = {}, 0
        if step % a.save_every == 0 or step == a.steps:
            save_ckpt(out / "last.pt", model, opt, step, cfg, vocab, a,
                      {"best": best, "best_tf0": best_tf0, **last_extra()})
        if val_rows and (step % a.eval_every == 0 or step == a.steps):
            model.eval()
            m = evaluate(Normalizer(model, vocab, dev), val_rows, held, keep_errors=10)
            model.train()
            em_all = m["sentence_em"]["all"]["acc"]
            em_non_en = m["sentence_em"].get("non_heldout_english", {}).get("acc")
            score = selection_score(m)
            # Once teacher-forcing hits 0.0, reset `best` once so only tf=0.0 evals
            # compete for the final best.pt (early tf>0 runs still get a best.pt if stopped).
            if tf == 0.0 and not best_tf0:
                best = -1.0
                best_tf0 = True
            rec = {"step": step, "eval": True, "em": em_all, "non_en_em": em_non_en,
                   "sel_score": score, "tf": round(tf, 4), "summary": summary_line(m),
                   "fpr": m["negatives"]["neg_all"]["fpr"], "span_f1": m["span_boundary"]["f1"]}
            print(json.dumps(rec, ensure_ascii=False), flush=True)
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()
            with open(out / f"eval_{step:07d}.json", "w") as f:
                json.dump(m, f, ensure_ascii=False, indent=1)
            if score > best:
                best = score
                save_ckpt(out / "best.pt", model, None, step, cfg, vocab, a,
                          {"best": best, "best_tf0": best_tf0})   # no train-only head
                save_ckpt(out / "last.pt", model, opt, step, cfg, vocab, a,
                          {"best": best, "best_tf0": best_tf0, **last_extra()})
    log.close()
    print(f"done step {step} in {time.time() - t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    main()
