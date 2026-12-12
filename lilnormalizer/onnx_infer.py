"""Pure-ONNX CPU inference for lilnormalizer-uk (requires only onnxruntime + numpy, zero torch).

Runs the 3 unified KV-cached FP32 ONNX graphs exported by `scripts/export_onnx.py`:
  - encoder.onnx      (Part 1 char encoder -> hidden states + BIOES emissions)
  - spans.onnx        (Part 1 pooler+cls + Part 2 morphology + Part 3 cross-attention K/V)
  - decoder_step.onnx (Part 3 single-step autoregressive KV-cached decoder)

Usage:
    from lilnormalizer import OnnxNormalizer

    norm = OnnxNormalizer.from_pretrained("skypro1111/lilnormalizer-uk")
    print(norm.normalize("Замовлення №2103 на суму $150,50 доставлять 12.05.2026."))
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort

from . import taxonomy as tx
from .vocab import BOS, EOS, Vocab, token_span_to_chars
from .windowing import MAX_LEN, OVERLAP, merge_spans, plan_windows, splice


class OnnxNormalizer:
    """Zero-PyTorch CPU normalizer backed by ONNX Runtime."""

    def __init__(
        self,
        model_dir: str | Path,
        threads: int = 1,
        providers: Sequence[str] | None = None,
        max_len: int = MAX_LEN,
        overlap: int = OVERLAP,
    ):
        model_dir = Path(model_dir)
        self.model_dir = model_dir
        self.cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.vocab = Vocab(list(self.cfg["vocab_chars"]))
        self.trans = np.asarray(self.cfg["crf"]["trans"], dtype=np.float32)
        self.start = np.asarray(self.cfg["crf"]["start"], dtype=np.float32)
        self.end = np.asarray(self.cfg["crf"]["end"], dtype=np.float32)
        self.max_len = max_len
        self.overlap = overlap

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        prov = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self.enc = ort.InferenceSession(str(model_dir / "encoder.onnx"), opts, providers=prov)
        self.sp = ort.InferenceSession(str(model_dir / "spans.onnx"), opts, providers=prov)
        self.dec = ort.InferenceSession(str(model_dir / "decoder_step.onnx"), opts, providers=prov)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "skypro1111/lilnormalizer-uk",
        subfolder: str = "onnx",
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        **kwargs,
    ) -> "OnnxNormalizer":
        """Download ONNX files from Hugging Face Hub (or load from a local directory)."""
        local = Path(repo_id)
        if local.is_dir():
            sub = local / subfolder if subfolder and (local / subfolder / "config.json").exists() else local
            return cls(sub, **kwargs)
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "huggingface_hub is required for from_pretrained(). "
                "Install it with `pip install huggingface_hub` or pass a local directory."
            ) from exc
        prefix = f"{subfolder}/" if subfolder else ""
        allow = ["config.json"] + [f"{prefix}{name}" for name in ("config.json", "encoder.onnx", "spans.onnx", "decoder_step.onnx")]
        snap = Path(
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                cache_dir=cache_dir,
                allow_patterns=allow,
            )
        )
        return cls(snap / subfolder if subfolder else snap, **kwargs)

    def _viterbi(self, em: np.ndarray, length: int) -> list[int]:
        n = self.trans.shape[0]
        score = self.start + em[0]
        bps = []
        for t in range(1, length):
            cand = score[:, None] + self.trans
            bp = cand.argmax(axis=0)
            score = cand[bp, np.arange(n)] + em[t]
            bps.append(bp)
        score = score + self.end
        tag = int(score.argmax())
        path = [tag]
        for t in range(length - 2, -1, -1):
            tag = int(bps[t][tag])
            path.append(tag)
        return path[::-1]

    def normalize(self, text: str) -> str:
        return self.analyze(text)["output"]

    def normalize_batch(self, texts: Sequence[str]) -> list[str]:
        return [self.analyze(t)["output"] for t in texts]

    def analyze_batch(self, texts: Sequence[str]) -> list[dict]:
        return [self.analyze(t) for t in texts]

    def analyze(self, text: str) -> dict:
        """Normalize text and return both the spliced output and per-span metadata."""
        if not text:
            return {"output": "", "spans": []}
        wins = plan_windows(text, self.max_len, self.overlap, 0)
        found: list[dict] = []
        for w in wins:
            chunk = text[w.start:w.end]
            ids, offs = self.vocab.encode(chunk)
            if not ids:
                continue
            ids_arr = np.asarray([ids], dtype=np.int64)
            mask_arr = np.ones_like(ids_arr, dtype=bool)
            h, em = self.enc.run(None, {"ids": ids_arr, "mask": mask_arr})
            path = self._viterbi(em[0], len(ids))
            spans_tok = tx.spans_from_tags(path)
            sb, ss, se, meta = [], [], [], []
            for ts, te in spans_tok:
                cs, ce = token_span_to_chars(offs, len(chunk), ts, te)
                cs, ce = cs + w.start, ce + w.start
                if w.core_lo <= cs < w.core_hi:
                    sb.append(0)
                    ss.append(ts)
                    se.append(te)
                    meta.append((cs, ce))
            if not sb:
                continue

            N = len(sb)
            ctx = int(self.cfg["ctx"])
            L_len = len(ids)
            win_w = max(min(L_len, e + ctx) - max(0, s - ctx) for s, e in zip(ss, se))
            sp_out = self.sp.run(
                None,
                {
                    "hidden": h,
                    "mask": mask_arr,
                    "sb": np.asarray(sb, dtype=np.int64),
                    "ss": np.asarray(ss, dtype=np.int64),
                    "se": np.asarray(se, dtype=np.int64),
                    "win_w": np.asarray([win_w], dtype=np.int64),
                },
            )
            cls_logits = sp_out[0]
            attr_logits = sp_out[1:6]
            prefix, mem_mask, cross_k, cross_v = sp_out[6], sp_out[7], sp_out[8], sp_out[9]

            L_dec = int(self.cfg["dec_layers"])
            H = int(self.cfg["heads"])
            dh = int(self.cfg["dh"])
            d_model = int(self.cfg["d"])
            zeros_vec = np.zeros((N, d_model), dtype=np.float32)
            zeros_tok = np.zeros((N,), dtype=np.int64)
            bos_tok = np.full((N,), BOS, dtype=np.int64)

            # pos=0: conditioning prefix token 0
            _, k0, v0 = self.dec.run(
                None,
                {
                    "tok_id": zeros_tok,
                    "prefix_vec": prefix[:, 0, :],
                    "use_prefix": np.asarray([True], dtype=bool),
                    "pos": np.asarray([0], dtype=np.int64),
                    "past_k": np.zeros((L_dec, N, H, 1, dh), dtype=np.float32),
                    "past_v": np.zeros((L_dec, N, H, 1, dh), dtype=np.float32),
                    "past_valid": np.asarray([False], dtype=bool),
                    "cross_k": cross_k,
                    "cross_v": cross_v,
                    "mem_mask": mem_mask,
                },
            )
            # pos=1: conditioning prefix token 1
            _, k1, v1 = self.dec.run(
                None,
                {
                    "tok_id": zeros_tok,
                    "prefix_vec": prefix[:, 1, :],
                    "use_prefix": np.asarray([True], dtype=bool),
                    "pos": np.asarray([1], dtype=np.int64),
                    "past_k": k0,
                    "past_v": v0,
                    "past_valid": np.asarray([True], dtype=bool),
                    "cross_k": cross_k,
                    "cross_v": cross_v,
                    "mem_mask": mem_mask,
                },
            )
            pk = np.concatenate([k0, k1], axis=3)
            pv = np.concatenate([v0, v1], axis=3)
            # pos=2: BOS
            logits, k2, v2 = self.dec.run(
                None,
                {
                    "tok_id": bos_tok,
                    "prefix_vec": zeros_vec,
                    "use_prefix": np.asarray([False], dtype=bool),
                    "pos": np.asarray([2], dtype=np.int64),
                    "past_k": pk,
                    "past_v": pv,
                    "past_valid": np.ones((2,), dtype=bool),
                    "cross_k": cross_k,
                    "cross_v": cross_v,
                    "mem_mask": mem_mask,
                },
            )
            pk = np.concatenate([pk, k2], axis=3)
            pv = np.concatenate([pv, v2], axis=3)

            max_lens = [min(16 * (e - s) + 32, int(self.cfg["max_decode"])) for s, e in zip(ss, se)]
            active = list(range(N))
            outs: list[list[int]] = [[] for _ in range(N)]
            pos = 3
            t = 0
            while active:
                toks = logits.argmax(axis=-1)
                keep_j = []
                next_toks = []
                for j, n_idx in enumerate(active):
                    tk = EOS if t >= max_lens[n_idx] else int(toks[j])
                    if tk == EOS:
                        continue
                    outs[n_idx].append(tk)
                    keep_j.append(j)
                    next_toks.append(tk)
                if not keep_j:
                    break
                if len(keep_j) < len(active):
                    idx_arr = np.asarray(keep_j, dtype=np.int64)
                    pk = pk[:, idx_arr]
                    pv = pv[:, idx_arr]
                    cross_k = cross_k[:, idx_arr]
                    cross_v = cross_v[:, idx_arr]
                    mem_mask = mem_mask[idx_arr]
                    active = [active[j] for j in keep_j]
                cur_n = len(active)
                logits, kn, vn = self.dec.run(
                    None,
                    {
                        "tok_id": np.asarray(next_toks, dtype=np.int64),
                        "prefix_vec": np.zeros((cur_n, d_model), dtype=np.float32),
                        "use_prefix": np.asarray([False], dtype=bool),
                        "pos": np.asarray([pos], dtype=np.int64),
                        "past_k": pk,
                        "past_v": pv,
                        "past_valid": np.ones((pk.shape[3],), dtype=bool),
                        "cross_k": cross_k,
                        "cross_v": cross_v,
                        "mem_mask": mem_mask,
                    },
                )
                pk = np.concatenate([pk, kn], axis=3)
                pv = np.concatenate([pv, vn], axis=3)
                pos += 1
                t += 1

            cls_idx = cls_logits.argmax(axis=-1).tolist()
            attr_idx = [a.argmax(axis=-1).tolist() for a in attr_logits]
            for j, ((cs, ce), seq) in enumerate(zip(meta, outs)):
                found.append(
                    {
                        "start": cs,
                        "end": ce,
                        "raw": text[cs:ce],
                        "norm": self.vocab.decode(seq),
                        "semiotic_class": tx.SEMIOTIC_CLASSES[cls_idx[j]],
                        **{a: tx.ATTRS[a][attr_idx[k][j]] for k, a in enumerate(tx.ATTR_NAMES)},
                    }
                )

        sp = merge_spans([(s["start"], s["end"], s["norm"]) for s in found])
        by_pos = {}
        for s in found:
            by_pos.setdefault((s["start"], s["end"]), s)
        spans = [by_pos[(s, e)] for s, e, _ in sp]
        return {"output": splice(text, sp), "spans": spans}
