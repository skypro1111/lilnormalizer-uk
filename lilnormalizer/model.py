"""Three-part neural text normalizer (SPEC.md §2).

Part 1  context encoder + span detector: char embedding, multi-scale depthwise conv
        stem, 6-layer pre-LN bidirectional transformer with RoPE, BIOES emissions +
        linear-chain CRF, span pooler and a span-level semiotic class head.
Part 2  form & case head: case / gender / number / animacy / reading_mode
        distributions from the pooled span, and a soft conditioning vector built
        from those distributions (no hard bottleneck).
Part 3  span verbalizer: 4-layer autoregressive char transformer decoder (RoPE,
        KV cache) with prefix [class_emb, form_vec, BOS] that cross-attends to the
        encoder states of the window [s-48, e+48) carrying `in_span`, span-relative
        forward/reverse position and context-distance embeddings.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import taxonomy as tx
from .vocab import BOS, EOS, PAD


@dataclass
class ModelConfig:
    vocab_size: int
    d: int = 256
    heads: int = 8
    ff: int = 1024
    enc_layers: int = 6
    dec_layers: int = 4
    dropout: float = 0.1
    ctx: int = 48             # context chars on each side of a span (pooler, cross-attn window)
    rel_max: int = 63         # span-relative positions are clamped to 0..rel_max
    n_classes: int = len(tx.SEMIOTIC_CLASSES)
    attr_sizes: list[int] = field(default_factory=lambda: list(tx.ATTR_SIZES))
    part2_hidden: int = 384
    conv_kernels: list[int] = field(default_factory=lambda: [3, 5, 7])
    max_pos: int = 2048

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- RoPE
class Rope(nn.Module):
    def __init__(self, dh: int, max_pos: int):
        super().__init__()
        inv = 1.0 / (10000 ** (torch.arange(0, dh, 2).float() / dh))
        t = torch.arange(max_pos).float()
        f = torch.outer(t, inv)                       # (P, dh/2)
        self.register_buffer("cos", f.cos(), persistent=False)
        self.register_buffer("sin", f.sin(), persistent=False)

    def forward(self, x: torch.Tensor, pos0: int) -> torch.Tensor:
        """x (N, H, T, dh) at absolute positions pos0..pos0+T-1."""
        T = x.shape[-2]
        cos = self.cos[pos0:pos0 + T].to(x.dtype)
        sin = self.sin[pos0:pos0 + T].to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.flatten(-2)


# ---------------------------------------------------------------------- attention
class SelfAttention(nn.Module):
    def __init__(self, d: int, h: int, dropout: float, rope: Rope):
        super().__init__()
        self.h, self.dh = h, d // h
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.drop = dropout
        self.rope = rope

    def forward(self, x, attn_mask=None, pos0: int = 0, cache=None, causal=False):
        N, T, D = x.shape
        q, k, v = self.qkv(x).view(N, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q = self.rope(q, pos0)
        k = self.rope(k, pos0)
        if cache is not None and cache[0] is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        new_cache = (k, v)
        if causal and T > 1:
            P = k.shape[2]
            qp = torch.arange(pos0, pos0 + T, device=x.device)[:, None]
            kp = torch.arange(P, device=x.device)[None, :]
            attn_mask = kp <= qp                       # (T, P)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.drop if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(N, T, D)), new_cache


class CrossAttention(nn.Module):
    def __init__(self, d: int, h: int, dropout: float):
        super().__init__()
        self.h, self.dh = h, d // h
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        self.drop = dropout

    def memory_kv(self, mem):
        N, W, D = mem.shape
        k, v = self.kv(mem).view(N, W, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        return k, v

    def forward(self, x, kv, mem_mask):
        N, T, D = x.shape
        q = self.q(x).view(N, T, self.h, self.dh).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, kv[0], kv[1], attn_mask=mem_mask[:, None, None, :],
            dropout_p=self.drop if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(N, T, D))


def _ff(d, ff, dropout):
    return nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))


class EncoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, rope: Rope):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d)
        self.attn = SelfAttention(cfg.d, cfg.heads, cfg.dropout, rope)
        self.ln2 = nn.LayerNorm(cfg.d)
        self.ff = _ff(cfg.d, cfg.ff, cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, key_mask):
        y, _ = self.attn(self.ln1(x), attn_mask=key_mask[:, None, None, :])
        x = x + self.drop(y)
        return x + self.drop(self.ff(self.ln2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, rope: Rope):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d)
        self.self_attn = SelfAttention(cfg.d, cfg.heads, cfg.dropout, rope)
        self.ln2 = nn.LayerNorm(cfg.d)
        self.cross = CrossAttention(cfg.d, cfg.heads, cfg.dropout)
        self.ln3 = nn.LayerNorm(cfg.d)
        self.ff = _ff(cfg.d, cfg.ff, cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cross_kv, mem_mask, pos0=0, cache=None):
        y, new_cache = self.self_attn(self.ln1(x), pos0=pos0, cache=cache, causal=True)
        x = x + self.drop(y)
        x = x + self.drop(self.cross(self.ln2(x), cross_kv, mem_mask))
        x = x + self.drop(self.ff(self.ln3(x)))
        return x, new_cache


# ---------------------------------------------------------------------------- CRF
class CRF(nn.Module):
    """Linear-chain CRF over BIOES with illegal transitions masked out.

    Always run in float32 (callers pass float emissions, outside autocast).
    """
    NEG = -1e4

    def __init__(self, n_tags: int = 5):
        super().__init__()
        self.n = n_tags
        self.trans = nn.Parameter(torch.zeros(n_tags, n_tags))
        self.start = nn.Parameter(torch.zeros(n_tags))
        self.end = nn.Parameter(torch.zeros(n_tags))
        allowed = torch.zeros(n_tags, n_tags, dtype=torch.bool)
        for a, b in tx.allowed_transitions():
            allowed[a, b] = True
        st = torch.zeros(n_tags, dtype=torch.bool)
        st[list(tx.ALLOWED_START)] = True
        en = torch.zeros(n_tags, dtype=torch.bool)
        en[list(tx.ALLOWED_END)] = True
        self.register_buffer("allowed", allowed, persistent=False)
        self.register_buffer("start_ok", st, persistent=False)
        self.register_buffer("end_ok", en, persistent=False)

    def _params(self, device=None):
        """Masked parameters, on `device` (the CRF may run on CPU while the model is on MPS,
        where its many tiny sequential kernels are ~15x slower)."""
        dev = device or self.trans.device
        t = self.trans.float().to(dev).masked_fill(~self.allowed.to(dev), self.NEG)
        s = self.start.float().to(dev).masked_fill(~self.start_ok.to(dev), self.NEG)
        e = self.end.float().to(dev).masked_fill(~self.end_ok.to(dev), self.NEG)
        return t, s, e

    def nll(self, em: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Negative log-likelihood per sequence. em (B,L,n) float32, mask left-aligned."""
        em = em.float()
        trans, start, end = self._params(em.device)
        B, L, n = em.shape
        lengths = mask.sum(1)
        # gold path score
        ar = torch.arange(B, device=em.device)
        score = start[tags[:, 0]] + em[ar, 0, tags[:, 0]]
        if L > 1:
            emit = em[:, 1:].gather(2, tags[:, 1:, None]).squeeze(2)
            tr = trans[tags[:, :-1], tags[:, 1:]]
            score = score + ((emit + tr) * mask[:, 1:].float()).sum(1)
        last = tags.gather(1, (lengths - 1).clamp(min=0)[:, None]).squeeze(1)
        score = score + end[last]
        # partition function
        alpha = start[None] + em[:, 0]
        for t in range(1, L):
            nxt = torch.logsumexp(alpha[:, :, None] + trans[None], dim=1) + em[:, t]
            alpha = torch.where(mask[:, t, None], nxt, alpha)
        logz = torch.logsumexp(alpha + end[None], dim=1)
        return logz - score

    @torch.no_grad()
    def viterbi(self, em: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        em = em.float()
        trans, start, end = self._params(em.device)
        B, L, n = em.shape
        lengths = mask.sum(1).tolist()
        score = start[None] + em[:, 0]
        bps = []
        for t in range(1, L):
            cand = score[:, :, None] + trans[None]          # (B, from, to)
            best, bp = cand.max(dim=1)
            nxt = best + em[:, t]
            m = mask[:, t, None]
            score = torch.where(m, nxt, score)
            bps.append(torch.where(m, bp, torch.arange(n, device=em.device)[None].expand(B, n)))
        score = score + end[None]
        best_last = score.argmax(1).tolist()
        bps_cpu = torch.stack(bps, 1).cpu().tolist() if bps else [[] for _ in range(B)]
        out = []
        for b in range(B):
            n_b = lengths[b]
            tag = best_last[b]
            path = [tag]
            for t in range(n_b - 2, -1, -1):
                tag = bps_cpu[b][t][tag]
                path.append(tag)
            out.append(path[::-1])
        return out


# ------------------------------------------------------------------------- Part 1
class ConvStem(nn.Module):
    def __init__(self, d: int, kernels: list[int], dropout: float):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(d, d, k, padding=k // 2, groups=d) for k in kernels)
        self.proj = nn.Linear(d * len(kernels), d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        x0 = (x * mask[..., None]).transpose(1, 2)
        y = torch.cat([c(x0) for c in self.convs], dim=1).transpose(1, 2)
        return x + self.drop(self.proj(F.gelu(y)))


class SpanPooler(nn.Module):
    """[h_s, h_{e-1}, attn_pool(h[s:e]), mean(h[s-ctx:s]), mean(h[e:e+ctx])] -> (N, 5d)."""

    def __init__(self, d: int, ctx: int):
        super().__init__()
        self.ctx = ctx
        self.score = nn.Linear(d, 1)

    def forward(self, h, mask, sb, ss, se):
        hb = h[sb]                                       # (N, L, d)
        mb = mask[sb]
        L = h.shape[1]
        pos = torch.arange(L, device=h.device)[None]
        ins = (pos >= ss[:, None]) & (pos < se[:, None]) & mb
        left = (pos >= (ss - self.ctx)[:, None]) & (pos < ss[:, None]) & mb
        right = (pos >= se[:, None]) & (pos < (se + self.ctx)[:, None]) & mb
        ar = torch.arange(hb.shape[0], device=h.device)
        h_s = hb[ar, ss]
        h_e = hb[ar, se - 1]
        a = self.score(hb).squeeze(-1).float().masked_fill(~ins, float("-inf")).softmax(-1)
        att = torch.einsum("nl,nld->nd", a.to(hb.dtype), hb)

        def mean(m):
            mf = m.to(hb.dtype)
            return torch.einsum("nl,nld->nd", mf, hb) / mf.sum(1, keepdim=True).clamp(min=1)

        return torch.cat([h_s, h_e, att, mean(left), mean(right)], dim=-1)


class Part1(nn.Module):
    def __init__(self, cfg: ModelConfig, rope: Rope):
        super().__init__()
        d = cfg.d
        self.emb = nn.Embedding(cfg.vocab_size, d, padding_idx=PAD)
        self.stem = ConvStem(d, cfg.conv_kernels, cfg.dropout)
        self.layers = nn.ModuleList(EncoderLayer(cfg, rope) for _ in range(cfg.enc_layers))
        self.ln = nn.LayerNorm(d)
        self.tag_head = nn.Linear(d, len(tx.TAGS))
        self.crf = CRF(len(tx.TAGS))
        self.pooler = SpanPooler(d, cfg.ctx)
        self.cls_head = nn.Sequential(nn.Linear(5 * d, d), nn.GELU(), nn.Dropout(cfg.dropout),
                                      nn.Linear(d, cfg.n_classes))

    def encode(self, ids, mask):
        x = self.emb(ids)
        x = self.stem(x, mask)
        for layer in self.layers:
            x = layer(x, mask)
        return self.ln(x)


# ------------------------------------------------------------------------- Part 2
class Part2(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, hid = cfg.d, cfg.part2_hidden
        self.mlp = nn.Sequential(nn.Linear(5 * d, hid), nn.GELU(), nn.Dropout(cfg.dropout),
                                 nn.Linear(hid, d), nn.LayerNorm(d))
        self.heads = nn.ModuleList(nn.Linear(d, k) for k in cfg.attr_sizes)
        self.form_dist = nn.Linear(sum(cfg.attr_sizes), d)
        self.form_hid = nn.Linear(d, d)
        self.form_out = nn.Sequential(nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))

    def forward(self, feats):
        z = self.mlp(feats)
        return z, [hd(z) for hd in self.heads]

    def form_vec(self, z, dists: list[torch.Tensor]):
        return self.form_out(self.form_dist(torch.cat(dists, -1).to(z.dtype)) + self.form_hid(z))


# ------------------------------------------------------------------------- Part 3
class Part3(nn.Module):
    def __init__(self, cfg: ModelConfig, rope: Rope):
        super().__init__()
        d = cfg.d
        self.ctx, self.rel_max = cfg.ctx, cfg.rel_max
        self.tok = nn.Embedding(cfg.vocab_size, d, padding_idx=PAD)
        self.class_emb = nn.Linear(cfg.n_classes, d, bias=False)   # soft class probs @ table
        self.in_span = nn.Embedding(2, d)
        self.rel_start = nn.Embedding(cfg.rel_max + 2, d, padding_idx=cfg.rel_max + 1)
        self.rel_end = nn.Embedding(cfg.rel_max + 2, d, padding_idx=cfg.rel_max + 1)
        self.ctx_dist = nn.Embedding(2 * cfg.ctx + 1, d, padding_idx=0)
        self.mem_ln = nn.LayerNorm(d)
        self.layers = nn.ModuleList(DecoderLayer(cfg, rope) for _ in range(cfg.dec_layers))
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, cfg.vocab_size, bias=False)
        self.out.weight = self.tok.weight                            # tied

    # -- memory --------------------------------------------------------------------
    def memory(self, h, mask, sb, ss, se, fixed_w: int | None = None):
        """Encoder states of [max(0,s-ctx), min(len,e+ctx)) per span, with span embeddings.

        fixed_w: constant window width (for graph export); default is the batch maximum.
        """
        lens = mask.sum(1)[sb]
        ws = (ss - self.ctx).clamp(min=0)
        we = torch.minimum(lens, se + self.ctx)
        if fixed_w is not None:
            W = fixed_w
            we = torch.minimum(we, ws + W)
        else:
            W = int((we - ws).max().item()) if len(ss) else 1
        idx = ws[:, None] + torch.arange(W, device=h.device)[None]   # absolute positions
        valid = idx < we[:, None]
        gidx = idx.clamp(max=h.shape[1] - 1)
        mem = h[sb[:, None], gidx]                                  # (N, W, d)
        ins = (idx >= ss[:, None]) & (idx < se[:, None])
        pad = self.rel_max + 1
        rs = torch.where(ins, (idx - ss[:, None]).clamp(0, self.rel_max), torch.full_like(idx, pad))
        re = torch.where(ins, (se[:, None] - 1 - idx).clamp(0, self.rel_max), torch.full_like(idx, pad))
        left = (ss[:, None] - idx).clamp(0, self.ctx)                # 1..ctx left of span
        right = (idx - se[:, None] + 1).clamp(0, self.ctx)           # 1..ctx right of span
        cd = torch.where(idx < ss[:, None], left,
                         torch.where(idx >= se[:, None], right + self.ctx, torch.zeros_like(idx)))
        mem = mem + self.in_span(ins.long()) + self.rel_start(rs) + self.rel_end(re) + self.ctx_dist(cd)
        mem = self.mem_ln(mem) * valid[..., None].to(mem.dtype)
        return mem, valid

    def cross_kv(self, mem):
        return [layer.cross.memory_kv(mem) for layer in self.layers]

    def prefix(self, class_dist, form_vec):
        return torch.stack([self.class_emb(class_dist.to(form_vec.dtype)), form_vec], dim=1)

    # -- full (teacher-forced) pass ------------------------------------------------
    def forward(self, prefix, tgt_in, mem, mem_mask):
        """Logits for every target step; tgt_in starts with BOS. Returns (N, T, V)."""
        x = torch.cat([prefix, self.tok(tgt_in)], dim=1)
        kvs = self.cross_kv(mem)
        for layer, kv in zip(self.layers, kvs):
            x, _ = layer(x, kv, mem_mask, pos0=0, cache=None)
        x = self.ln(x[:, prefix.shape[1]:])
        return self.out(x)

    # -- incremental decoding with KV cache -----------------------------------------
    def start(self, prefix, mem, mem_mask):
        """Prefill [class, form, BOS]; returns (logits of the first char, cache)."""
        N = prefix.shape[0]
        bos = torch.full((N, 1), BOS, dtype=torch.long, device=prefix.device)
        x = torch.cat([prefix, self.tok(bos)], dim=1)
        kvs = self.cross_kv(mem)
        selfc = []
        for layer, kv in zip(self.layers, kvs):
            x, c = layer(x, kv, mem_mask, pos0=0, cache=None)
            selfc.append(c)
        cache = {"self": selfc, "cross": kvs, "mem_mask": mem_mask, "pos": x.shape[1]}
        return self.out(self.ln(x[:, -1])), cache

    def step(self, tokens, cache):
        """One decoding step for tokens (N,); updates cache in place, returns logits (N, V)."""
        x = self.tok(tokens)[:, None]
        pos = cache["pos"]
        new = []
        for layer, kv, c in zip(self.layers, cache["cross"], cache["self"]):
            x, c2 = layer(x, kv, cache["mem_mask"], pos0=pos, cache=c)
            new.append(c2)
        cache["self"] = new
        cache["pos"] = pos + 1
        return self.out(self.ln(x[:, -1]))

    @staticmethod
    def reorder(cache, idx):
        cache["self"] = [(k.index_select(0, idx), v.index_select(0, idx)) for k, v in cache["self"]]
        cache["cross"] = [(k.index_select(0, idx), v.index_select(0, idx)) for k, v in cache["cross"]]
        cache["mem_mask"] = cache["mem_mask"].index_select(0, idx)
        return cache


# ------------------------------------------------------------------------ the model
def marginal_nll(logits: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """-log sum_{y in S} p(y) per row; reduces to cross-entropy when |S| = 1."""
    logp = logits.float().log_softmax(-1)
    return -torch.logsumexp(logp.masked_fill(~allowed, float("-inf")), dim=-1)


class WordMorphHead(nn.Module):
    """v3 TRAIN-TIME-ONLY auxiliary head on Part 1's encoder states (V3_BRIEF.md pillar 1).

    Predicts upos / case / gender / number of every Cyrillic word at its last character token
    (where Ukrainian inflection lives), trained with marginal NLL over the word's pymorphy3
    parses. It is deliberately NOT a submodule of TextNormalizer: train.py builds it next to the
    model and passes it to `losses()`, so `model.state_dict()`, best.pt, `Normalizer.from_checkpoint`
    and `--init-weights` are exactly as in v2 (0 extra parameters, 0 ms at inference). last.pt keeps
    its weights under a separate key ("word_morph_head") for --resume only.
    """

    def __init__(self, d: int, hidden: int = 256, sizes: list[int] | None = None, dropout: float = 0.1):
        super().__init__()
        self.sizes = list(sizes or tx.WM_SIZES)
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, sum(self.sizes)))
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, hw: torch.Tensor) -> list[torch.Tensor]:
        return list(self.net(hw).split(self.sizes, dim=-1))

    def loss(self, h: torch.Tensor, batch: dict) -> tuple[torch.Tensor, dict]:
        """Mean over the 4 attributes of the mean marginal NLL over the batch's words."""
        wb, wp = batch["wm_b"], batch["wm_pos"]
        if len(wb) == 0:
            return h.sum() * 0.0, {}
        logits = self(h[wb, wp])
        terms, logs = [], {}
        for name, lg, allowed in zip(tx.WM_NAMES, logits, batch["wm_allowed"]):
            l = marginal_nll(lg, allowed).mean()
            logs[f"wm_{name}"] = l.detach()
            terms.append(l)
        return torch.stack(terms).mean(), logs


class TextNormalizer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        dh = cfg.d // cfg.heads
        self.rope = Rope(dh, cfg.max_pos)
        self.part1 = Part1(cfg, self.rope)
        self.part2 = Part2(cfg)
        self.part3 = Part3(cfg, self.rope)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
            if m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].zero_()

    def param_breakdown(self) -> dict[str, int]:
        def n(mod):
            return sum(p.numel() for p in mod.parameters())
        out = {"part1": n(self.part1), "part2": n(self.part2), "part3": n(self.part3)}
        out["total"] = sum(p.numel() for p in self.parameters())
        return out

    # -- pieces shared by training and inference ----------------------------------
    def encode(self, ids, mask):
        h = self.part1.encode(ids, mask)
        em = self.part1.tag_head(h)
        return h, em

    def span_heads(self, h, mask, sb, ss, se):
        feats = self.part1.pooler(h, mask, sb, ss, se)
        cls_logits = self.part1.cls_head(feats)
        z, attr_logits = self.part2(feats)
        return cls_logits, z, attr_logits

    def conditioning(self, cls_dist, z, attr_dists):
        form = self.part2.form_vec(z, attr_dists)
        return self.part3.prefix(cls_dist, form)

    # -- training -----------------------------------------------------------------
    def losses(self, batch: dict, tf_ratio: float = 0.0, weights: dict | None = None,
               word_morph_head: "WordMorphHead | None" = None) -> dict:
        """Training losses. word_morph_head (v3, train only) adds weights["word_morph"] * its loss."""
        w = {"crf": 1.0, "cls": 0.5, "morph": 0.3, "dec": 1.0, "word_morph": 0.0}
        if weights:
            w.update(weights)
        ids, mask = batch["ids"], batch["mask"]
        h, em = self.encode(ids, mask)
        with torch.autocast(device_type=ids.device.type, enabled=False):
            if em.device.type == "mps":
                nll = self.part1.crf.nll(em.float().cpu(), batch["tags"].cpu(), mask.cpu()).to(em.device)
            else:
                nll = self.part1.crf.nll(em.float(), batch["tags"], mask)
        out = {"crf": nll.sum() / mask.sum()}
        sb, ss, se = batch["span_b"], batch["span_s"], batch["span_e"]
        zero = h.sum() * 0.0
        if len(sb) == 0:
            out.update(cls=zero, morph=zero, dec=zero)
        else:
            cls_logits, z, attr_logits = self.span_heads(h, mask, sb, ss, se)
            out["cls"] = F.cross_entropy(cls_logits.float(), batch["span_cls"])
            morph_terms = []
            for a, (logits, allowed) in enumerate(zip(attr_logits, batch["attr_allowed"])):
                l = marginal_nll(logits, allowed)
                if tx.ATTR_NAMES[a] == "reading_mode":
                    m = batch["mode_mask"].float()
                    l = (l * m).sum() / m.sum().clamp(min=1)
                else:
                    l = l.mean()
                out[f"m_{tx.ATTR_NAMES[a]}"] = l.detach()
                morph_terms.append(l)
            out["morph"] = torch.stack(morph_terms).mean()

            # Part 3 conditioning: predicted soft distributions, mixed per span with the
            # teacher distribution (one-hot, or uniform over morph_alts) at tf_ratio.
            N = len(sb)
            tf = torch.rand(N, device=h.device) < tf_ratio
            cls_p = cls_logits.float().softmax(-1)
            cls_t = F.one_hot(batch["span_cls"], self.cfg.n_classes).float()
            cls_dist = torch.where(tf[:, None], cls_t, cls_p)
            dists = []
            for a, (logits, allowed) in enumerate(zip(attr_logits, batch["attr_allowed"])):
                p = logits.float().softmax(-1)
                t = allowed.float() / allowed.float().sum(-1, keepdim=True)
                use = tf if tx.ATTR_NAMES[a] != "reading_mode" else (tf & batch["mode_mask"])
                dists.append(torch.where(use[:, None], t, p))
            prefix = self.conditioning(cls_dist, z, dists)
            mem, mem_mask = self.part3.memory(h, mask, sb, ss, se)
            logits = self.part3(prefix, batch["tgt_in"], mem, mem_mask)
            out["dec"] = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                         batch["tgt_out"].reshape(-1), ignore_index=PAD)
        out["loss"] = sum(w[k] * out[k] for k in ("crf", "cls", "morph", "dec"))
        if word_morph_head is not None and "wm_b" in batch:
            l_wm, logs = word_morph_head.loss(h, batch)
            out["word_morph"] = l_wm
            out.update(logs)
            out["loss"] = out["loss"] + w["word_morph"] * l_wm
        return out
