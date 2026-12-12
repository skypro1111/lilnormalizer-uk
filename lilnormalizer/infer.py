"""Inference: raw text in, normalized text out. Pure PyTorch, no preprocessing.

Pipeline per batch of texts:
  1. texts longer than `max_len` chars are cut into windows at sentence boundaries;
     a sentence longer than `max_len` gets overlapping sliding windows, and a span is
     kept from the window whose core contains its start;
  2. Part 1 encodes all windows at once; CRF Viterbi gives the spans;
  3. Part 2 + Part 3 run on all spans of the batch together; the decoder is
     autoregressive with a KV cache (greedy, or beam search with beam_size 2..4);
  4. each text is rebuilt right to left: orig[:s] + norm + orig[e:].
"""
from __future__ import annotations

import torch

from . import taxonomy as tx
from .model import ModelConfig, TextNormalizer
from .vocab import EOS, PAD, Vocab, char_span_to_tokens, token_span_to_chars
from .windowing import MAX_LEN, OVERLAP, Window, merge_spans, plan_windows, splice


# ----------------------------------------------------------------------- decoding
@torch.no_grad()
def greedy_decode(part3, prefix, mem, mem_mask, max_lens: torch.Tensor) -> list[list[int]]:
    N = prefix.shape[0]
    logits, cache = part3.start(prefix, mem, mem_mask)
    outs: list[list[int]] = [[] for _ in range(N)]
    active = torch.arange(N, device=prefix.device)
    ml = max_lens.to(prefix.device)
    t = 0
    while len(active):
        tok = logits.argmax(-1)
        tok = torch.where(t >= ml[active], torch.full_like(tok, EOS), tok)
        tok_l = tok.tolist()
        keep = []
        for j, (n, tk) in enumerate(zip(active.tolist(), tok_l)):
            if tk == EOS:
                continue
            outs[n].append(tk)
            keep.append(j)
        if not keep:
            break
        if len(keep) < len(active):
            kidx = torch.tensor(keep, device=prefix.device)
            part3.reorder(cache, kidx)
            active, tok = active[kidx], tok[kidx]
        logits = part3.step(tok, cache)
        t += 1
    return outs


@torch.no_grad()
def beam_decode(part3, prefix, mem, mem_mask, max_lens: torch.Tensor, k: int) -> list[list[int]]:
    N = prefix.shape[0]
    dev = prefix.device
    logits, cache = part3.start(prefix, mem, mem_mask)
    V = logits.shape[-1]
    logp = logits.float().log_softmax(-1)
    ml = max_lens.to(dev)
    first_eos_forced = (ml <= 0)
    logp = torch.where(first_eos_forced[:, None], _only(logp, EOS), logp)
    scores, tok = logp.topk(k, dim=-1)                        # (N, k)
    part3.reorder(cache, torch.arange(N, device=dev).repeat_interleave(k))
    seqs = tok[..., None]                                     # (N, k, t)
    fin = tok == EOS
    t = 1
    while not bool(fin.all()):
        lp = part3.step(tok.reshape(-1), cache).float().log_softmax(-1).view(N, k, V)
        force = (t >= ml)[:, None, None].expand(N, k, 1)
        lp = torch.where(force, _only(lp, EOS), lp)
        lp = torch.where(fin[..., None], _only(lp, PAD), lp)
        cand = (scores[..., None] + lp).view(N, k * V)
        scores, flat = cand.topk(k, dim=-1)
        bi, tok = flat // V, flat % V
        src = (torch.arange(N, device=dev)[:, None] * k + bi).reshape(-1)
        part3.reorder(cache, src)
        seqs = torch.cat([seqs.gather(1, bi[..., None].expand(-1, -1, seqs.shape[2])), tok[..., None]], dim=2)
        fin = fin.gather(1, bi) | (tok == EOS)
        t += 1
    best = scores.argmax(-1)
    outs = []
    for n in range(N):
        seq = []
        for tk in seqs[n, best[n]].tolist():
            if tk in (EOS, PAD):
                break
            seq.append(tk)
        outs.append(seq)
    return outs


def _only(lp: torch.Tensor, idx: int) -> torch.Tensor:
    """A log-prob tensor that allows only token idx (log 1 = 0)."""
    out = torch.full_like(lp, float("-inf"))
    out[..., idx] = 0.0
    return out


# --------------------------------------------------------------------- normalizer
class Normalizer:
    def __init__(self, model: TextNormalizer, vocab: Vocab, device: str | torch.device = "cpu",
                 max_len: int = MAX_LEN, window_batch: int = 64, max_decode: int = 320):
        self.model = model.to(device).eval()
        self.vocab = vocab
        self.device = torch.device(device)
        self.max_len = max_len
        self.window_batch = window_batch
        self.max_decode = max_decode

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "cpu", **kw) -> "Normalizer":
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ModelConfig(**ck["config"])
        model = TextNormalizer(cfg)
        model.load_state_dict(ck["model"])
        return cls(model, Vocab.from_dict(ck["vocab"]), device, **kw)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "skypro1111/lilnormalizer-uk",
        filename: str = "pytorch/best.pt",
        device: str = "cpu",
        revision: str | None = None,
        cache_dir: str | None = None,
        **kw,
    ) -> "Normalizer":
        """Download PyTorch checkpoint from Hugging Face Hub (or load a local .pt file)."""
        from pathlib import Path

        local = Path(repo_id)
        if local.is_file():
            return cls.from_checkpoint(str(local), device=device, **kw)
        if local.is_dir() and (local / filename).is_file():
            return cls.from_checkpoint(str(local / filename), device=device, **kw)
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError(
                "huggingface_hub is required for from_pretrained(). "
                "Install it with `pip install huggingface_hub` or use Normalizer.from_checkpoint()."
            ) from exc
        try:
            hf_hub_download(repo_id=repo_id, filename="config.json", revision=revision, cache_dir=cache_dir)
        except Exception:
            pass
        ckpt = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, cache_dir=cache_dir)
        return cls.from_checkpoint(ckpt, device=device, **kw)

    def normalize(self, text: str, beam_size: int = 1) -> str:
        return self.normalize_batch([text], beam_size)[0]

    def normalize_batch(self, texts: list[str], beam_size: int = 1) -> list[str]:
        return [r["output"] for r in self.analyze_batch(texts, beam_size)]

    @torch.no_grad()
    def analyze_batch(self, texts: list[str], beam_size: int = 1,
                      gold_spans: list[list[tuple[int, int]]] | None = None) -> list[dict]:
        """Normalize and report every span (class, Part 2 attributes, norm).

        gold_spans (eval only) replaces the detected spans with given char spans, to
        score Part 2 / Part 3 on reference boundaries.
        """
        m, dev = self.model, self.device
        if gold_spans is not None:
            wins = [Window(i, 0, len(t), 0, len(t)) for i, t in enumerate(texts)]
        else:
            wins = [w for i, t in enumerate(texts) for w in plan_windows(t, self.max_len, OVERLAP, i)]
        found: list[list[dict]] = [[] for _ in texts]
        for b0 in range(0, len(wins), self.window_batch):
            chunk = wins[b0:b0 + self.window_batch]
            enc = [self.vocab.encode(texts[w.text_idx][w.start:w.end]) for w in chunk]
            L = max(1, max(len(ids) for ids, _ in enc))
            ids = torch.full((len(chunk), L), PAD, dtype=torch.long)
            mask = torch.zeros((len(chunk), L), dtype=torch.bool)
            for b, (ii, _) in enumerate(enc):
                ids[b, :len(ii)] = torch.tensor(ii, dtype=torch.long)
                mask[b, :len(ii)] = True
            ids, mask = ids.to(dev), mask.to(dev)
            h, em = m.encode(ids, mask)
            # token spans per window
            sb, ss, se, meta = [], [], [], []
            if gold_spans is not None:
                for b, w in enumerate(chunk):
                    offs = enc[b][1]
                    for cs, ce in gold_spans[w.text_idx]:
                        ts, te = char_span_to_tokens(offs, cs, ce)
                        sb.append(b), ss.append(ts), se.append(te), meta.append((w, cs, ce))
            else:
                paths = m.part1.crf.viterbi(em.float().cpu(), mask.cpu())   # sequential: CPU is fastest
                for b, (w, path) in enumerate(zip(chunk, paths)):
                    offs = enc[b][1]
                    for ts, te in tx.spans_from_tags(path):
                        cs, ce = token_span_to_chars(offs, w.end - w.start, ts, te)
                        cs, ce = cs + w.start, ce + w.start
                        if w.core_lo <= cs < w.core_hi:
                            sb.append(b), ss.append(ts), se.append(te), meta.append((w, cs, ce))
            if not sb:
                continue
            sb_t = torch.tensor(sb, device=dev)
            ss_t = torch.tensor(ss, device=dev)
            se_t = torch.tensor(se, device=dev)
            cls_logits, z, attr_logits = m.span_heads(h, mask, sb_t, ss_t, se_t)
            cls_p = cls_logits.float().softmax(-1)
            dists = [a.float().softmax(-1) for a in attr_logits]
            prefix = m.conditioning(cls_p, z, dists)
            mem, mem_mask = m.part3.memory(h, mask, sb_t, ss_t, se_t)
            max_lens = torch.clamp(16 * (se_t - ss_t) + 32, max=self.max_decode)
            if beam_size <= 1:
                seqs = greedy_decode(m.part3, prefix, mem, mem_mask, max_lens)
            else:
                seqs = beam_decode(m.part3, prefix, mem, mem_mask, max_lens, beam_size)
            cls_i = cls_p.argmax(-1).tolist()
            attr_i = [d.argmax(-1).tolist() for d in dists]
            for j, ((w, cs, ce), seq) in enumerate(zip(meta, seqs)):
                found[w.text_idx].append({
                    "start": cs, "end": ce, "raw": texts[w.text_idx][cs:ce],
                    "norm": self.vocab.decode(seq),
                    "semiotic_class": tx.SEMIOTIC_CLASSES[cls_i[j]],
                    **{a: tx.ATTRS[a][attr_i[k][j]] for k, a in enumerate(tx.ATTR_NAMES)},
                })
        results = []
        for i, t in enumerate(texts):
            sp = merge_spans([(s["start"], s["end"], s["norm"]) for s in found[i]])
            by_pos = {}
            for s in found[i]:
                by_pos.setdefault((s["start"], s["end"]), s)
            spans = [by_pos[(s, e)] for s, e, _ in sp]
            results.append({"output": splice(t, sp), "spans": spans})
        return results
