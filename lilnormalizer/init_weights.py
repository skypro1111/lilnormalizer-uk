"""Start a run from the full weights of an earlier TextNormalizer checkpoint (v2 fine-tuning).

Only three tensors depend on the vocabulary: the encoder embedding `part1.emb.weight` and the
decoder token table `part3.tok.weight`, which `part3.out.weight` is tied to. They are remapped
by token identity:
  * ids below FIRST_CHAR (<pad> <bos> <eos> <mask> and the 256 <BYTE_xx> tokens) by id,
  * character tokens by the character itself (old `chars[i]` -> new `char_to_id[ch]`),
  * characters the old vocabulary lacks keep the fresh initialisation of the new model.
Every other tensor must have the same shape and is copied as is.

Vocabulary policies (`--init-vocab`):
  extend  (default) old characters in their old order + new characters (count >= min_count in
          the new training texts) appended, so every old id is unchanged; equals the old
          vocabulary when nothing new reaches min_count
  reuse   the old vocabulary exactly (new characters go to the byte fallback)
  rebuild Vocab.build() on the new texts (code-point order), mapped by string
The optimizer, the step counter and the LR schedule are NOT taken from the checkpoint.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable

import torch

from .model import ModelConfig, TextNormalizer
from .vocab import FIRST_CHAR, Vocab

VOCAB_KEYS = ("part1.emb.weight", "part3.tok.weight", "part3.out.weight")


def new_vocab(old: Vocab, texts: Iterable[str], policy: str = "extend", min_count: int = 3) -> Vocab:
    if policy == "reuse":
        return Vocab(old.chars)
    if policy == "rebuild":
        return Vocab.build(texts, min_count)
    if policy != "extend":
        raise ValueError(f"unknown vocab policy {policy!r}")
    cnt: Counter[str] = Counter()
    for t in texts:
        cnt.update(t)
    have = set(old.chars)
    return Vocab(list(old.chars) + sorted(c for c, n in cnt.items() if n >= min_count and c not in have))


def remap_state_dict(old_sd: dict, old_vocab: Vocab, vocab: Vocab, fresh_sd: dict) -> tuple[dict, dict]:
    """old weights -> a state dict for a model built with `vocab` (fresh_sd = its initial weights)."""
    sd = {}
    stats = {"copied_tensors": 0, "remapped_tensors": 0, "shared_chars": 0, "new_chars": [], "dropped_chars": []}
    for k, w in fresh_sd.items():
        if k not in old_sd:
            raise KeyError(f"{k} missing in the init checkpoint")
        if k in VOCAB_KEYS:
            t = w.clone()
            o = old_sd[k]
            t[:FIRST_CHAR] = o[:FIRST_CHAR]
            for i, ch in enumerate(old_vocab.chars):
                j = vocab.char_to_id.get(ch)
                if j is not None:
                    t[j] = o[FIRST_CHAR + i]
            sd[k] = t
            stats["remapped_tensors"] += 1
            continue
        if old_sd[k].shape != w.shape:
            raise ValueError(f"{k}: shape {tuple(old_sd[k].shape)} in checkpoint, {tuple(w.shape)} in the new model")
        sd[k] = old_sd[k].clone()
        stats["copied_tensors"] += 1
    extra = set(old_sd) - set(fresh_sd)
    if extra:
        raise KeyError(f"unexpected tensors in the init checkpoint: {sorted(extra)[:5]}")
    old_set, new_set = set(old_vocab.chars), set(vocab.chars)
    stats["shared_chars"] = len(old_set & new_set)
    stats["new_chars"] = sorted(new_set - old_set)
    stats["dropped_chars"] = sorted(old_set - new_set)
    return sd, stats


def init_from_checkpoint(ck: dict, texts: Iterable[str], policy: str = "extend", min_count: int = 3,
                         dropout: float | None = None, seed: int = 0):
    """-> (model, vocab, cfg, stats): a TextNormalizer carrying the checkpoint's weights."""
    old_vocab = Vocab.from_dict(ck["vocab"])
    vocab = new_vocab(old_vocab, texts, policy, min_count)
    cfg_d = dict(ck["config"])
    cfg_d["vocab_size"] = len(vocab)
    if dropout is not None:
        cfg_d["dropout"] = dropout
    cfg = ModelConfig(**cfg_d)
    torch.manual_seed(seed)
    model = TextNormalizer(cfg)
    if vocab.chars == old_vocab.chars:
        model.load_state_dict(ck["model"])
        stats = {"identical_vocab": True, "shared_chars": len(vocab.chars), "new_chars": [], "dropped_chars": []}
    else:
        sd, stats = remap_state_dict(ck["model"], old_vocab, vocab, model.state_dict())
        model.load_state_dict(sd)
        stats["identical_vocab"] = False
    stats.update(policy=policy, old_vocab_size=len(old_vocab), vocab_size=len(vocab), init_step=ck.get("step"))
    return model, vocab, cfg, stats
