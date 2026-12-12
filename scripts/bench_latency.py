#!/usr/bin/env python3
"""Single-sentence inference latency (ms per sentence, p50 / p95) on CPU and MPS.

Sentences are drawn from the val split (real length and span mix); each call is
`Normalizer.normalize(text)` end to end, one sentence at a time.

  python scripts/bench_latency.py --ckpt runs/normalizer/smoke/last.pt --device cpu mps
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from lilnormalizer import data as D  # noqa: E402
from lilnormalizer.infer import Normalizer  # noqa: E402


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--device", nargs="+", default=["cpu"])
    p.add_argument("--rows", default="data/normalizer/val.jsonl")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--threads", type=int, nargs="+", default=[0, 1], help="CPU threads (0 = torch default)")
    p.add_argument("--beam", type=int, nargs="+", default=[1])
    p.add_argument("--out", default=None)
    a = p.parse_args()
    rows = D.read_jsonl(str(ROOT / a.rows))
    random.Random(0).shuffle(rows)
    texts = [r["original"] for r in rows[: a.n]]
    lens = [len(t) for t in texts]
    print(f"{len(texts)} sentences, chars mean {statistics.mean(lens):.0f}, "
          f"with spans {sum(1 for r in rows[:a.n] if r['spans'])}")
    default_threads = torch.get_num_threads()
    res = []
    for dev in a.device:
        for th in (a.threads if dev == "cpu" else [0]):
            torch.set_num_threads(th or default_threads)
            nz = Normalizer.from_checkpoint(str(ROOT / a.ckpt), dev)
            for beam in a.beam:
                for t in texts[:10]:
                    nz.normalize(t, beam)
                ts = []
                for t in texts:
                    t0 = time.perf_counter()
                    nz.normalize(t, beam)
                    if dev == "mps":
                        torch.mps.synchronize()
                    ts.append((time.perf_counter() - t0) * 1000)
                r = {"device": dev, "threads": th or default_threads if dev == "cpu" else None, "beam": beam,
                     "p50_ms": round(pct(ts, 0.5), 2), "p95_ms": round(pct(ts, 0.95), 2),
                     "mean_ms": round(statistics.mean(ts), 2)}
                print(json.dumps(r))
                res.append(r)
    torch.set_num_threads(default_threads)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
