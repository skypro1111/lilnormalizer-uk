#!/usr/bin/env python3
"""Export a trained TextNormalizer checkpoint to browser-ready ONNX (KV-cached, opset 17).

Produces 4 files in --out-dir:
  config.json       vocab, CRF transition/start/end matrices, taxonomy labels, metadata
  encoder.onnx      Part 1 bidirectional char encoder: (ids, mask) -> (hidden, emissions)
  spans.onnx        Part 1 pooler+cls + Part 2 + Part 3 memory+cross_kv:
                    (hidden, mask, sb, ss, se, win_w) -> (cls, 5 attrs, prefix, mem_mask, cross_k, cross_v)
  decoder_step.onnx Part 3 unified single-step KV-cached decoder (zero weight duplication):
                    (tok_id, prefix_vec, use_prefix, pos, past_k, past_v, past_valid,
                     cross_k, cross_v, mem_mask) -> (logits, step_k, step_v)

Runs full numerical parity checks (onnxruntime vs PyTorch) AND end-to-end string parity
against Normalizer.from_checkpoint on a diverse 28-sentence battery, plus CPU timing.

Usage:
  python3 scripts/export_onnx.py \
      --ckpt runs/v6_ft/best.pt --out-dir web/model --version v6_ft
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from lilnormalizer import data as D  # noqa: E402
from lilnormalizer import taxonomy as tx  # noqa: E402
from lilnormalizer.infer import MAX_LEN, OVERLAP, Normalizer, plan_windows, splice  # noqa: E402
from lilnormalizer.model import ModelConfig, TextNormalizer  # noqa: E402
from lilnormalizer.vocab import BOS, BYTE0, EOS, FIRST_CHAR, MASK, PAD, Vocab, char_span_to_tokens, token_span_to_chars  # noqa: E402


# ------------------------------------------------------------------ ONNX wrappers
class EncExport(nn.Module):
    def __init__(self, m: TextNormalizer):
        super().__init__()
        self.m = m
        self.eval()

    def forward(self, ids: torch.Tensor, mask: torch.Tensor):
        return self.m.encode(ids, mask)


class SpansExport(nn.Module):
    def __init__(self, m: TextNormalizer):
        super().__init__()
        self.m = m
        self.eval()

    def forward(
        self,
        h: torch.Tensor,
        mask: torch.Tensor,
        sb: torch.Tensor,
        ss: torch.Tensor,
        se: torch.Tensor,
        win_w: torch.Tensor,
    ):
        cls, z, attrs = self.m.span_heads(h, mask, sb, ss, se)
        prefix = self.m.conditioning(cls.softmax(-1), z, [a.softmax(-1) for a in attrs])

        # Part 3 memory with dynamic window width win_w[0]
        p3 = self.m.part3
        lens = mask.sum(1)[sb]
        ws = (ss - p3.ctx).clamp(min=0)
        W = win_w[0]
        we = torch.minimum(torch.minimum(lens, se + p3.ctx), ws + W)
        idx = ws[:, None] + torch.arange(W, device=h.device, dtype=torch.long)[None]
        valid = idx < we[:, None]
        gidx = idx.clamp(max=h.shape[1] - 1)
        mem = h[sb[:, None], gidx]
        ins = (idx >= ss[:, None]) & (idx < se[:, None])
        pad = p3.rel_max + 1
        rs = torch.where(ins, (idx - ss[:, None]).clamp(0, p3.rel_max), torch.full_like(idx, pad))
        re_ = torch.where(ins, (se[:, None] - 1 - idx).clamp(0, p3.rel_max), torch.full_like(idx, pad))
        left = (ss[:, None] - idx).clamp(0, p3.ctx)
        right = (idx - se[:, None] + 1).clamp(0, p3.ctx)
        cd = torch.where(idx < ss[:, None], left,
                         torch.where(idx >= se[:, None], right + p3.ctx, torch.zeros_like(idx)))
        mem = mem + p3.in_span(ins.long()) + p3.rel_start(rs) + p3.rel_end(re_) + p3.ctx_dist(cd)
        mem = p3.mem_ln(mem) * valid[..., None].to(mem.dtype)

        kvs = p3.cross_kv(mem)
        cross_k = torch.stack([kv[0] for kv in kvs], dim=0)  # (L_dec, N, H, W, dh)
        cross_v = torch.stack([kv[1] for kv in kvs], dim=0)
        return (cls, *attrs, prefix, valid, cross_k, cross_v)


class DecStepExport(nn.Module):
    """Unified single-step KV-cached decoder (pos = 0, 1, 2, ...).

    Avoids 0-length past tensors by taking past_k/past_v of length P >= 1 + past_valid (P,).
    At pos = 0, caller passes dummy P=1 zeros with past_valid=[False]; softmax attends purely
    to the current step's key/value, matching causal self-attention at position 0 identically.
    """

    def __init__(self, m: TextNormalizer):
        super().__init__()
        self.p3 = m.part3
        self.rope = m.rope
        self.scale = 1.0 / math.sqrt(m.cfg.d // m.cfg.heads)
        self.eval()

    def _rope_one(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # x: (N, H, 1, dh), pos: (1,) int64
        cos = self.rope.cos.index_select(0, pos).view(1, 1, 1, -1).to(x.dtype)
        sin = self.rope.sin.index_select(0, pos).view(1, 1, 1, -1).to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.flatten(-2)

    def forward(
        self,
        tok_id: torch.Tensor,        # (N,) int64
        prefix_vec: torch.Tensor,    # (N, d) float32
        use_prefix: torch.Tensor,    # (1,) bool
        pos: torch.Tensor,           # (1,) int64
        past_k: torch.Tensor,        # (L_dec, N, H, P, dh)
        past_v: torch.Tensor,        # (L_dec, N, H, P, dh)
        past_valid: torch.Tensor,    # (P,) bool
        cross_k: torch.Tensor,       # (L_dec, N, H, W, dh)
        cross_v: torch.Tensor,       # (L_dec, N, H, W, dh)
        mem_mask: torch.Tensor,      # (N, W) bool
    ):
        tok_x = self.p3.tok(tok_id)
        x = torch.where(use_prefix.view(1, 1), prefix_vec, tok_x).unsqueeze(1)  # (N, 1, d)
        N = x.shape[0]
        cur_valid = torch.ones((1,), dtype=torch.bool, device=x.device)
        full_valid = torch.cat([past_valid, cur_valid], dim=0)                  # (P + 1,)
        self_bias = torch.where(
            full_valid.view(1, 1, 1, -1),
            torch.zeros((1, 1, 1, 1), dtype=x.dtype, device=x.device),
            torch.full((1, 1, 1, 1), -1e9, dtype=x.dtype, device=x.device),
        )
        cross_bias = torch.where(
            mem_mask[:, None, None, :],
            torch.zeros((1, 1, 1, 1), dtype=x.dtype, device=x.device),
            torch.full((1, 1, 1, 1), -1e9, dtype=x.dtype, device=x.device),
        )

        step_ks = []
        step_vs = []
        for i, layer in enumerate(self.p3.layers):
            # 1. Self-attention (single query step)
            h1 = layer.ln1(x)
            sa = layer.self_attn
            qkv = sa.qkv(h1).view(N, 1, 3, sa.h, sa.dh).permute(2, 0, 3, 1, 4)
            q, k_new, v_new = qkv[0], qkv[1], qkv[2]
            q = self._rope_one(q, pos)
            k_new = self._rope_one(k_new, pos)
            step_ks.append(k_new)
            step_vs.append(v_new)

            k_all = torch.cat([past_k[i], k_new], dim=2)  # (N, H, P+1, dh)
            v_all = torch.cat([past_v[i], v_new], dim=2)
            scores = torch.matmul(q, k_all.transpose(-2, -1)) * self.scale + self_bias
            w = torch.softmax(scores, dim=-1)
            y = torch.matmul(w, v_all).transpose(1, 2).reshape(N, 1, -1)
            x = x + sa.o(y)

            # 2. Cross-attention
            h2 = layer.ln2(x)
            ca = layer.cross
            qc = ca.q(h2).view(N, 1, ca.h, ca.dh).transpose(1, 2)
            c_scores = torch.matmul(qc, cross_k[i].transpose(-2, -1)) * self.scale + cross_bias
            cw = torch.softmax(c_scores, dim=-1)
            cy = torch.matmul(cw, cross_v[i]).transpose(1, 2).reshape(N, 1, -1)
            x = x + ca.o(cy)

            # 3. FFN
            x = x + layer.ff(layer.ln3(x))

        logits = self.p3.out(self.p3.ln(x[:, 0]))  # (N, V)
        return logits, torch.stack(step_ks, dim=0), torch.stack(step_vs, dim=0)


# ------------------------------------------------------------------ Pure-ONNX reference runner (mirrors JS worker)
class OnnxNormalizer:
    def __init__(self, model_dir: Path, threads: int = 1):
        self.cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.vocab = Vocab(list(self.cfg["vocab_chars"]))
        self.trans = np.asarray(self.cfg["crf"]["trans"], dtype=np.float32)
        self.start = np.asarray(self.cfg["crf"]["start"], dtype=np.float32)
        self.end = np.asarray(self.cfg["crf"]["end"], dtype=np.float32)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.enc = ort.InferenceSession(str(model_dir / "encoder.onnx"), opts, providers=["CPUExecutionProvider"])
        self.sp = ort.InferenceSession(str(model_dir / "spans.onnx"), opts, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(model_dir / "decoder_step.onnx"), opts, providers=["CPUExecutionProvider"])

    def viterbi(self, em: np.ndarray, length: int) -> list[int]:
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
        wins = plan_windows(text, MAX_LEN, OVERLAP, 0)
        found = []
        for w in wins:
            chunk = text[w.start:w.end]
            ids, offs = self.vocab.encode(chunk)
            if not ids:
                continue
            ids_arr = np.asarray([ids], dtype=np.int64)
            mask_arr = np.ones_like(ids_arr, dtype=bool)
            h, em = self.enc.run(None, {"ids": ids_arr, "mask": mask_arr})
            path = self.viterbi(em[0], len(ids))
            spans_tok = tx.spans_from_tags(path)
            sb, ss, se, meta = [], [], [], []
            for ts, te in spans_tok:
                cs, ce = token_span_to_chars(offs, len(chunk), ts, te)
                cs, ce = cs + w.start, ce + w.start
                if w.core_lo <= cs < w.core_hi:
                    sb.append(0); ss.append(ts); se.append(te); meta.append((cs, ce))
            if not sb:
                continue
            N = len(sb)
            ctx = self.cfg["ctx"]
            L_len = len(ids)
            win_w = max(min(L_len, e + ctx) - max(0, s - ctx) for s, e in zip(ss, se))
            sp_out = self.sp.run(None, {
                "hidden": h,
                "mask": mask_arr,
                "sb": np.asarray(sb, dtype=np.int64),
                "ss": np.asarray(ss, dtype=np.int64),
                "se": np.asarray(se, dtype=np.int64),
                "win_w": np.asarray([win_w], dtype=np.int64),
            })
            prefix, mem_mask, cross_k, cross_v = sp_out[6], sp_out[7], sp_out[8], sp_out[9]
            L_dec, H, dh = self.cfg["dec_layers"], self.cfg["heads"], self.cfg["dh"]
            zeros_vec = np.zeros((N, self.cfg["d"]), dtype=np.float32)
            zeros_tok = np.zeros((N,), dtype=np.int64)
            bos_tok = np.full((N,), BOS, dtype=np.int64)

            # pos=0: prefix[:, 0]
            _, k0, v0 = self.dec.run(None, {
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
            })
            # pos=1: prefix[:, 1]
            _, k1, v1 = self.dec.run(None, {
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
            })
            pk = np.concatenate([k0, k1], axis=3)
            pv = np.concatenate([v0, v1], axis=3)
            # pos=2: BOS
            logits, k2, v2 = self.dec.run(None, {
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
            })
            pk = np.concatenate([pk, k2], axis=3)
            pv = np.concatenate([pv, v2], axis=3)

            max_lens = [min(16 * (e - s) + 32, self.cfg["max_decode"]) for s, e in zip(ss, se)]
            active = list(range(N))
            outs = [[] for _ in range(N)]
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
                logits, kn, vn = self.dec.run(None, {
                    "tok_id": np.asarray(next_toks, dtype=np.int64),
                    "prefix_vec": np.zeros((cur_n, self.cfg["d"]), dtype=np.float32),
                    "use_prefix": np.asarray([False], dtype=bool),
                    "pos": np.asarray([pos], dtype=np.int64),
                    "past_k": pk,
                    "past_v": pv,
                    "past_valid": np.ones((pk.shape[3],), dtype=bool),
                    "cross_k": cross_k,
                    "cross_v": cross_v,
                    "mem_mask": mem_mask,
                })
                pk = np.concatenate([pk, kn], axis=3)
                pv = np.concatenate([pv, vn], axis=3)
                pos += 1
                t += 1
            for (cs, ce), seq in zip(meta, outs):
                found.append((cs, ce, self.vocab.decode(seq)))
        return splice(text, found)


PROBES = [
    "https://github.com/lang-uk/ukrainian-tts-preprocessing",
    "https://github.com/skypro1111/liltts",
    "http://localhost:8080/api/v2/health?timeout=30&retry=3",
    "docker.io/library/postgres:16.4-alpine",
    "192.168.0.1/24",
    "10.0.1.42:8095",
    "ivan.petrenko+work@mail.gov.ua",
    "У 2020–2025 рр. до 350-річчя міста збудували 3-поверховий корпус.",
    "Напруга 220 В / 50 Гц, опір 47 Ом.",
    "Купили 2 1/4 кг борошна та 1 3/4 л молока.",
    "Зйомка на 50 мм f/1.8 з витримкою 1/250 с.",
    "Гол забили на 90+3-й хв матчу.",
    "Двигун 2.0 TDI витрачає 5,4 л/100 км.",
    "Чекайте 10 - 15 хвилин, будь ласка.",
    "Повідомляють про рух 3 груп БпЛА біля Житомира.",
    "Чергують 2 бригади, а 3 бригада — у резерві.",
    "Опитування охопило 5 мешканців.",
    "Аналітики нагадали, що показник WACC для галузі лишається високим.",
    "Проєкт Suppose Dough Hannah стартує восени.",
    "У нас стоїть Unknown 14, а код написано на typescript.",
    "Документація лежить на adventure.net, а у коментарі написано lie.",
    "Замовляй на doing.io, сайт alright.net уже працює.",
    "Він купив 2 ножиць, 3 окулярів і 4 дверей.",
    "Тариф 6,85 грн/кВт·год, площа 86,4/52,1/14,8 м², ціна $1 678/м².",
    "Графік: пн–пт 08:30–19:00, тел. (044) 234-56-78, USSD *111#.",
    "АТ 135/85 мм рт. ст., ЧСС 68 уд/хв, розчин H₂SO₄ 10% і NaCl 0,9%.",
    "Модель 12,7M параметрів працює на 64 ГБ DDR5-6000 і 2 ТБ NVMe SSD.",
    "Ми використовуємо PyTorch, HuggingFace, kubectl, nginx, PostgreSQL та GraphQL.",
    "Чисте українське речення без цифр і латиниці має лишитися без змін.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--version", default="v6_ft")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**ck["config"])
    m = TextNormalizer(cfg)
    m.load_state_dict(ck["model"])
    m.eval()
    v = Vocab.from_dict(ck["vocab"])

    # 1. Write config.json
    with torch.no_grad():
        trans, start, end = m.part1.crf._params(torch.device("cpu"))
    cfg_json = {
        "version": args.version,
        "step": int(ck.get("step", 0)),
        "params": m.param_breakdown(),
        "vocab_size": len(v),
        "vocab_chars": "".join(v.chars),
        "specials": {"PAD": PAD, "BOS": BOS, "EOS": EOS, "MASK": MASK, "BYTE0": BYTE0, "FIRST_CHAR": FIRST_CHAR},
        "d": cfg.d,
        "heads": cfg.heads,
        "dh": cfg.d // cfg.heads,
        "enc_layers": cfg.enc_layers,
        "dec_layers": cfg.dec_layers,
        "ctx": cfg.ctx,
        "max_len": MAX_LEN,
        "overlap": OVERLAP,
        "max_decode": 256,
        "tags": list(tx.TAGS),
        "crf": {
            "trans": trans.tolist(),
            "start": start.tolist(),
            "end": end.tolist(),
        },
        "taxonomy": {
            "classes": list(tx.SEMIOTIC_CLASSES),
            "attr_names": list(tx.ATTR_NAMES),
            "attr_values": [list(tx.ATTRS[k]) for k in tx.ATTR_NAMES],
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_json, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # 2. Export 3 ONNX graphs (opset 17, external_data=False so each is 1 self-contained file)
    rows = [
        {"original": "Зустріч о 10:30, ціна 721,61 грн.", "spans": []},
        {"original": "Сайт tools.io працює.", "spans": []},
    ]
    enc = D.Encoder(v)
    b = D.collate([enc(r) for r in rows])
    ids, mask = b["ids"], b["mask"]
    sb = torch.tensor([0, 0, 1], dtype=torch.long)
    ss = torch.tensor([10, 22, 5], dtype=torch.long)
    se = torch.tensor([15, 32, 13], dtype=torch.long)
    win_w = torch.tensor([40], dtype=torch.long)

    with torch.no_grad():
        enc_mod = EncExport(m)
        sp_mod = SpansExport(m)
        dec_mod = DecStepExport(m)

        h, em = enc_mod(ids, mask)
        sp_out = sp_mod(h, mask, sb, ss, se, win_w)
        prefix, mem_mask, cross_k, cross_v = sp_out[6], sp_out[7], sp_out[8], sp_out[9]

        N = sb.shape[0]
        tok_id = torch.tensor([BOS, BOS, BOS], dtype=torch.long)
        prefix_vec = prefix[:, 0, :]
        use_prefix = torch.tensor([False], dtype=torch.bool)
        pos = torch.tensor([2], dtype=torch.long)
        past_k = torch.randn(cfg.dec_layers, N, cfg.heads, 2, cfg.d // cfg.heads)
        past_v = torch.randn(cfg.dec_layers, N, cfg.heads, 2, cfg.d // cfg.heads)
        past_valid = torch.tensor([True, True], dtype=torch.bool)
        dec_out = dec_mod(tok_id, prefix_vec, use_prefix, pos, past_k, past_v, past_valid, cross_k, cross_v, mem_mask)

    exports = [
        (
            "encoder.onnx",
            enc_mod,
            (ids, mask),
            ["ids", "mask"],
            ["hidden", "emissions"],
            {"ids": {0: "B", 1: "L"}, "mask": {0: "B", 1: "L"},
             "hidden": {0: "B", 1: "L"}, "emissions": {0: "B", 1: "L"}},
            (h, em),
        ),
        (
            "spans.onnx",
            sp_mod,
            (h, mask, sb, ss, se, win_w),
            ["hidden", "mask", "sb", "ss", "se", "win_w"],
            ["cls", "case", "gender", "number", "animacy", "mode", "prefix", "mem_mask", "cross_k", "cross_v"],
            {
                "hidden": {0: "B", 1: "L"}, "mask": {0: "B", 1: "L"},
                "sb": {0: "N"}, "ss": {0: "N"}, "se": {0: "N"},
                "cls": {0: "N"}, "case": {0: "N"}, "gender": {0: "N"},
                "number": {0: "N"}, "animacy": {0: "N"}, "mode": {0: "N"},
                "prefix": {0: "N"}, "mem_mask": {0: "N", 1: "W"},
                "cross_k": {1: "N", 3: "W"}, "cross_v": {1: "N", 3: "W"},
            },
            sp_out,
        ),
        (
            "decoder_step.onnx",
            dec_mod,
            (tok_id, prefix_vec, use_prefix, pos, past_k, past_v, past_valid, cross_k, cross_v, mem_mask),
            ["tok_id", "prefix_vec", "use_prefix", "pos", "past_k", "past_v", "past_valid",
             "cross_k", "cross_v", "mem_mask"],
            ["logits", "step_k", "step_v"],
            {
                "tok_id": {0: "N"}, "prefix_vec": {0: "N"},
                "past_k": {1: "N", 3: "P"}, "past_v": {1: "N", 3: "P"},
                "past_valid": {0: "P"},
                "cross_k": {1: "N", 3: "W"}, "cross_v": {1: "N", 3: "W"},
                "mem_mask": {0: "N", 1: "W"},
                "logits": {0: "N"}, "step_k": {1: "N"}, "step_v": {1: "N"},
            },
            dec_out,
        ),
    ]

    total_bytes = (out_dir / "config.json").stat().st_size
    for fname, mod, ex_args, inn, outn, dyn, ref in exports:
        path = out_dir / fname
        torch.onnx.export(
            mod, ex_args, str(path),
            input_names=inn, output_names=outn,
            dynamic_axes=dyn, opset_version=17, dynamo=False,
        )
        onnx.checker.check_model(str(path))
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        feeds = {k: t.numpy() for k, t in zip(inn, ex_args)}
        got = sess.run(None, feeds)
        diff = max(float((torch.from_numpy(g).float() - r.float()).abs().max()) for g, r in zip(got, ref))
        sz = path.stat().st_size
        total_bytes += sz
        print(f"  {fname:18s}  {sz / 1e6:6.2f} MB  max_diff={diff:.2e}  {'OK' if diff < 1e-4 else 'WARN'}")
        assert diff < 1e-3, f"{fname} mismatch: {diff}"

    # 3. Record exact byte sizes in config.json for browser progress bars
    cfg_json["files"] = {
        fn: (out_dir / fn).stat().st_size
        for fn in ("encoder.onnx", "spans.onnx", "decoder_step.onnx")
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_json, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Total ONNX bundle: {total_bytes / 1e6:.2f} MB")

    # 4. Full end-to-end string parity check vs PyTorch on all 29 probes
    pt_norm = Normalizer.from_checkpoint(args.ckpt, device="cpu")
    ox_norm = OnnxNormalizer(out_dir, threads=1)
    mismatches = 0
    t0 = time.perf_counter()
    for p in PROBES:
        a = pt_norm.normalize(p, beam_size=1)
        b_out = ox_norm.normalize(p)
        if a != b_out:
            mismatches += 1
            print(f"MISMATCH:\n  IN : {p}\n  PT : {a}\n  ORT: {b_out}")
    dt_ms = (time.perf_counter() - t0) * 1000
    print(f"End-to-end parity: {len(PROBES) - mismatches}/{len(PROBES)} exact match")
    assert mismatches == 0, f"{mismatches} mismatches!"

    # 5. Pure ONNX CPU timing (1 thread)
    t1 = time.perf_counter()
    for p in PROBES:
        ox_norm.normalize(p)
    ort_ms = (time.perf_counter() - t1) * 1000
    print(f"ONNX CPU (1 thread): {ort_ms:.0f} ms total / {ort_ms / len(PROBES):.1f} ms per sentence avg")
    print("EXPORT_WEB_ONNX: PASS")


if __name__ == "__main__":
    main()
