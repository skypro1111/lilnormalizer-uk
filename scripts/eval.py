#!/usr/bin/env python3
"""Evaluate a normalizer checkpoint end to end on val/test.

Reports (lilnormalizer/evaluation.py):
  - sentence exact match: overall, template_seen=False, held-out English rows,
    rows with 4-13 digit numbers, multi-span rows, rows with spans;
  - false-positive rate on negatives (spans = []): clean (hard=False), hard, all;
  - span exact-boundary precision / recall / F1;
  - per-class span accuracy (boundaries and norm exact), class accuracy on matched spans;
  - digit-exact accuracy of 4-13 digit number spans;
  - Part 2 on the gold slice (gold_spans.jsonl), scored on gold boundaries:
    class, case, gender, number, animacy (also on inflected spans only),
    reading_mode overall and excluding URL/EMAIL/HASHTAG/MENTION/CODE.

  python scripts/eval.py --ckpt runs/normalizer/v1/best.pt --split val test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from lilnormalizer import data as D  # noqa: E402
from lilnormalizer.evaluation import evaluate, summary_line  # noqa: E402
from lilnormalizer.infer import Normalizer  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", nargs="+", default=["val"])
    p.add_argument("--data-dir", default="data/normalizer")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--beam", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", default=None, help="json file (default: next to the checkpoint)")
    a = p.parse_args()

    dd = ROOT / a.data_dir
    nz = Normalizer.from_checkpoint(a.ckpt, a.device)
    hw = json.load(open(dd / "heldout_words.json"))
    gold = {}
    gpath = dd / "gold_spans.jsonl"
    if gpath.exists():
        gold = {g["key"]: g for g in D.read_jsonl(str(gpath))}
    report = {"ckpt": a.ckpt, "beam": a.beam}
    for split in a.split:
        rows = D.read_jsonl(str(dd / f"{split}.jsonl"), a.limit)
        held = set(hw.get(f"held_{split}", []))
        m = evaluate(nz, rows, held, gold, a.batch_size, a.beam)
        report[split] = m
        print(f"[{split}] {summary_line(m)}")
        print(f"[{split}] negatives {json.dumps(m['negatives'])}")
        print(f"[{split}] span boundary {json.dumps(m['span_boundary'])}")
        print(f"[{split}] big-number spans {json.dumps(m['big_number_spans_digit_exact'])}")
        for c, v in m["per_class"].items():
            print(f"    {c:11s} n={v['n']:5d} span_acc={v['span_acc']:.4f} bound={v['boundary_acc']:.4f} "
                  f"cls={v['class_acc_on_matched']}")
        if "part2_gold" in m:
            print(f"[{split}] Part 2 on gold slice (gold boundaries):")
            for k, v in m["part2_gold"].items():
                print(f"    {k:24s} {v['acc']} (n={v['n']})")
    out = a.out or str(Path(a.ckpt).with_suffix("")) + f"_eval_{'_'.join(a.split)}_b{a.beam}.json"
    with open(out, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
