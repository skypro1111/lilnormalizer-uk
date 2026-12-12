#!/usr/bin/env python3
"""ONNX export readiness check (SPEC §Phase 2.3).

Exports the three graphs an ONNX runtime needs and compares onnxruntime with PyTorch:
  encoder.onnx  ids, mask              -> hidden, emissions          (Part 1)
  spans.onnx    hidden, mask, b, s, e  -> class logits, 5 attr logits, prefix, memory, memory mask
  decoder.onnx  prefix, tgt_in, memory, memory mask -> logits        (Part 3, uncached)
The spans graph uses a constant memory width (FIXED_W, padded); CRF Viterbi, the decode loop and the splice stay in host code (a few lines in any
language). The KV-cached step graph is not exported here.

  python scripts/onnx_check.py --ckpt runs/normalizer/smoke/last.pt
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from lilnormalizer import data as D  # noqa: E402
from lilnormalizer.model import ModelConfig, TextNormalizer  # noqa: E402
from lilnormalizer.vocab import Vocab  # noqa: E402


FIXED_W = 2 * 48 + 64   # constant memory window for the exported spans graph


class Enc(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.eval()   # export restores the wrapper's mode onto the model

    def forward(self, ids, mask):
        return self.m.encode(ids, mask)


class Spans(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.eval()   # export restores the wrapper's mode onto the model

    def forward(self, h, mask, sb, ss, se):
        cls, z, attrs = self.m.span_heads(h, mask, sb, ss, se)
        prefix = self.m.conditioning(cls.softmax(-1), z, [a.softmax(-1) for a in attrs])
        mem, mm = self.m.part3.memory(h, mask, sb, ss, se, fixed_w=FIXED_W)
        return (cls, *attrs, prefix, mem, mm)


class Dec(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.eval()   # export restores the wrapper's mode onto the model

    def forward(self, prefix, tgt_in, mem, mm):
        return self.m.part3(prefix, tgt_in, mem, mm)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None, help="checkpoint (random weights if omitted)")
    p.add_argument("--out-dir", default=None)
    a = p.parse_args()
    import onnxruntime as ort

    if a.ckpt:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
        m = TextNormalizer(ModelConfig(**ck["config"]))
        m.load_state_dict(ck["model"])
        v = Vocab.from_dict(ck["vocab"])
    else:
        v = Vocab.build(["Зустріч о 10:30, ціна 721,61 грн. tools.io"], 1)
        m = TextNormalizer(ModelConfig(vocab_size=len(v)))
    m.eval()
    rows = [{"original": "Зустріч о 10:30, ціна 721,61 грн.", "spans": []},
            {"original": "Сайт tools.io працює.", "spans": []}]
    enc = D.Encoder(v)
    b = D.collate([enc(r) for r in rows])
    ids, mask = b["ids"], b["mask"]
    sb = torch.tensor([0, 0, 1])
    ss = torch.tensor([10, 22, 5])
    se = torch.tensor([15, 32, 13])
    out_dir = Path(a.out_dir or tempfile.mkdtemp())
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = True
    with torch.no_grad():
        h, em = m.encode(ids, mask)
        sp = Spans(m)(h, mask, sb, ss, se)
        ref_mem, _ = m.part3.memory(h, mask, sb, ss, se)
        assert torch.allclose(sp[-2][:, :ref_mem.shape[1]], ref_mem, atol=1e-6)   # fixed W only pads
        prefix, mem, mm = sp[-3], sp[-2], sp[-1]
        t1, t2 = v.encode("ціна")[0], v.encode("о")[0]
        tgt = torch.tensor([[1] + t1[:3], [1] + t2 + [0, 0], [1, 0, 0, 0]])
        logits = m.part3(prefix, tgt, mem, mm)
    graphs = [
        ("encoder", Enc(m), (ids, mask), ["ids", "mask"], ["hidden", "emissions"],
         {"ids": {0: "B", 1: "L"}, "mask": {0: "B", 1: "L"}}, (h, em)),
        ("spans", Spans(m), (h, mask, sb, ss, se), ["hidden", "mask", "sb", "ss", "se"],
         ["cls", "case", "gender", "number", "animacy", "mode", "prefix", "memory", "memory_mask"],
         {"hidden": {0: "B", 1: "L"}, "mask": {0: "B", 1: "L"}, "sb": {0: "N"}, "ss": {0: "N"}, "se": {0: "N"}},
         sp),
        ("decoder", Dec(m), (prefix, tgt, mem, mm), ["prefix", "tgt_in", "memory", "memory_mask"], ["logits"],
         {"prefix": {0: "N"}, "tgt_in": {0: "N", 1: "T"}, "memory": {0: "N", 1: "W"}, "memory_mask": {0: "N", 1: "W"}},
         (logits,)),
    ]
    for name, mod, args, inn, outn, dyn, ref in graphs:
        path = out_dir / f"{name}.onnx"
        try:
            torch.onnx.export(mod, args, str(path), input_names=inn, output_names=outn,
                              dynamic_axes=dyn, opset_version=17, dynamo=False)
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            feeds = {k: t.numpy() for k, t in zip(inn, args)}
            res = sess.run(None, feeds)
            diff = max(float((torch.from_numpy(r).float() - t.float()).abs().max()) for r, t in zip(res, ref))
            status = "OK" if diff < 1e-3 else "MISMATCH"
            ok &= diff < 1e-3
            print(f"{name:8s} exported {path.stat().st_size / 1e6:.1f} MB, max |ort - torch| = {diff:.2e} {status}")
        except Exception as e:  # report and continue
            ok = False
            print(f"{name:8s} FAILED: {type(e).__name__}: {str(e)[:300]}")
    # dynamic shapes: other batch size, length, span count and target length than at export
    try:
        rows2 = [{"original": t, "spans": []} for t in
                 ["Ок.", "Курс 41,25 грн за долар, сайт tools.io, о 18:05 зустріч.", "Без змін тут."]]
        b2 = D.collate([enc(r) for r in rows2])
        sb2, ss2, se2 = torch.tensor([1, 1, 1, 0]), torch.tensor([5, 22, 35, 0]), torch.tensor([14, 30, 40, 2])
        t3 = v.encode("сорок")[0]
        seqs = [[1] + t3, [1] + t3[:2], [1], [1] + t3[:1]]
        T2 = max(map(len, seqs))
        tgt2 = torch.tensor([q + [0] * (T2 - len(q)) for q in seqs])
        with torch.no_grad():
            h2, em2 = m.encode(b2["ids"], b2["mask"])
            sp2 = Spans(m)(h2, b2["mask"], sb2, ss2, se2)
            lg2 = m.part3(sp2[-3], tgt2, sp2[-2], sp2[-1])
        checks = [("encoder", {"ids": b2["ids"], "mask": b2["mask"]}, (h2, em2)),
                  ("spans", {"hidden": h2, "mask": b2["mask"], "sb": sb2, "ss": ss2, "se": se2}, sp2),
                  ("decoder", {"prefix": sp2[-3], "tgt_in": tgt2, "memory": sp2[-2], "memory_mask": sp2[-1]}, (lg2,))]
        for name, feeds, ref in checks:
            sess = ort.InferenceSession(str(out_dir / f"{name}.onnx"), providers=["CPUExecutionProvider"])
            res = sess.run(None, {k: t.numpy() for k, t in feeds.items()})
            diff = max(float((torch.from_numpy(r).float() - t.float()).abs().max()) for r, t in zip(res, ref))
            ok &= diff < 1e-3
            print(f"{name:8s} new shapes: max |ort - torch| = {diff:.2e} {'OK' if diff < 1e-3 else 'MISMATCH'}")
    except Exception as e:
        ok = False
        print(f"dynamic-shape check FAILED: {type(e).__name__}: {str(e)[:300]}")
    print("ONNX readiness:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
