"""Training data: rows of data/normalizer/*.jsonl -> padded tensor batches.

Labels only; nothing here runs at inference.
"""
from __future__ import annotations

import json
import random
import re
from typing import Iterable

import torch

from . import taxonomy as tx
from .vocab import BOS, EOS, PAD, Vocab, char_span_to_tokens


def read_jsonl(path: str, limit: int | None = None) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def span_targets(span: dict) -> dict:
    """Class id, allowed-set per attribute (morph_alts when it lists >= 2), mode mask."""
    cls = tx.CLASS_INDEX[span["semiotic_class"]]
    allowed = []
    for a, vals in tx.ATTRS.items():
        alts = span.get("morph_alts", {}).get(a) or []
        cand = alts if len(alts) >= 2 else [span[a]]
        allowed.append([tx.ATTR_INDEX[a][v] for v in cand])
    return {"cls": cls, "allowed": allowed, "mode_on": cls not in tx.MODE_MASKED_IDX}


# ---------------------------------------------------------------- v3 word morphology (train only)
_CYR = "А-Яа-яІіЇїЄєҐґ"
WM_WORD = re.compile(rf"[{_CYR}]+(?:['’ʼ`][{_CYR}]+)*")
_WM_NEIGHBOUR = re.compile(r"[0-9A-Za-z]")


def wm_key(word: str) -> str:
    """Cache key of a word: lowercased, apostrophe variants folded to ASCII `'`."""
    return re.sub(r"[’ʼ`]", "'", word.lower())


class WordMorph:
    """Per-word pymorphy3 targets (scripts/build_v3_tables.py -> word_morph_v3.json).

    words: {key: [upos_mask, case_mask, gender_mask, number_mask]}, bit i = value i of
    taxonomy.WM_ATTRS[attr]. Context-free (pymorphy3 parses a word without context), so the
    labels follow the words after augmentation.
    """

    def __init__(self, words: dict[str, list[int]]):
        self.words = words

    @classmethod
    def load(cls, path: str) -> "WordMorph":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        assert d["attrs"] == {k: list(v) for k, v in tx.WM_ATTRS.items()}, "word_morph cache built for other tag lists"
        return cls(d["words"])

    def targets(self, text: str, offs: list[int]) -> list[tuple[int, list[int]]]:
        """(last token of each known Cyrillic word, its 4 masks). Words touching a digit or a
        Latin letter (`2х3`, `12й`, `iPhoneи`) are skipped."""
        if not self.words:
            return []
        last_tok = {}
        for t, c in enumerate(offs):
            last_tok[c] = t
        out = []
        n = len(text)
        for m in WM_WORD.finditer(text):
            a, b = m.span()
            if (a > 0 and _WM_NEIGHBOUR.match(text[a - 1])) or (b < n and _WM_NEIGHBOUR.match(text[b])):
                continue
            masks = self.words.get(wm_key(m.group()))
            if masks is None or (b - 1) not in last_tok:
                continue
            out.append((last_tok[b - 1], masks))
        return out


class Encoder:
    """Turns a row into token-level training items (picklable for DataLoader workers).

    v3 (train only): `augment` (src/augment.Augmenter) rewrites train rows online before
    encoding; `word_morph` (WordMorph) adds per-word targets for the train-time-only
    word_morph_head. Both default to off, so val/test and older callers are unchanged.
    """

    def __init__(self, vocab: Vocab, byte_dropout: float = 0.0, max_tgt: int = 320,
                 augment=None, word_morph: WordMorph | None = None):
        self.vocab = vocab
        self.byte_dropout = byte_dropout
        self.max_tgt = max_tgt
        self.augment = augment
        self.word_morph = word_morph

    def __call__(self, row: dict, rng: random.Random | None = None) -> dict:
        if self.augment is not None:
            row = self.augment(row, rng)        # a new row; split != train is returned as is
        ids, offs = self.vocab.encode(row["original"], self.byte_dropout, rng)
        spans = []
        for sp in sorted(row["spans"], key=lambda s: s["start"]):
            ts, te = char_span_to_tokens(offs, sp["start"], sp["end"])
            tgt = self.vocab.encode_target(sp["norm"])[: self.max_tgt - 1]
            spans.append({"ts": ts, "te": te, "tgt": tgt, **span_targets(sp)})
        item = {"ids": ids, "spans": spans}
        if self.word_morph is not None:
            item["words"] = self.word_morph.targets(row["original"], offs)
        return item


def collate(items: list[dict]) -> dict:
    B = len(items)
    L = max(len(it["ids"]) for it in items)
    ids = torch.full((B, L), PAD, dtype=torch.long)
    mask = torch.zeros((B, L), dtype=torch.bool)
    tags = torch.zeros((B, L), dtype=torch.long)
    sb, ss, se, cls, mode_on, tgts = [], [], [], [], [], []
    allowed = [[] for _ in tx.ATTR_SIZES]
    for b, it in enumerate(items):
        n = len(it["ids"])
        ids[b, :n] = torch.tensor(it["ids"])
        mask[b, :n] = True
        tags[b, :n] = torch.tensor(tx.tags_from_spans(n, [(s["ts"], s["te"]) for s in it["spans"]]))
        for s in it["spans"]:
            sb.append(b), ss.append(s["ts"]), se.append(s["te"])
            cls.append(s["cls"]), mode_on.append(s["mode_on"]), tgts.append(s["tgt"])
            for a, al in enumerate(s["allowed"]):
                allowed[a].append(al)
    N = len(sb)
    T = max((len(t) for t in tgts), default=0) + 1
    tgt_in = torch.full((N, T), PAD, dtype=torch.long)
    tgt_out = torch.full((N, T), PAD, dtype=torch.long)
    for n, t in enumerate(tgts):
        tgt_in[n, : len(t) + 1] = torch.tensor([BOS] + t)
        tgt_out[n, : len(t) + 1] = torch.tensor(t + [EOS])
    attr_allowed = []
    for a, k in enumerate(tx.ATTR_SIZES):
        m = torch.zeros((N, k), dtype=torch.bool)
        for n, al in enumerate(allowed[a]):
            m[n, al] = True
        attr_allowed.append(m)
    out = {
        "ids": ids, "mask": mask, "tags": tags,
        "span_b": torch.tensor(sb, dtype=torch.long), "span_s": torch.tensor(ss, dtype=torch.long),
        "span_e": torch.tensor(se, dtype=torch.long), "span_cls": torch.tensor(cls, dtype=torch.long),
        "mode_mask": torch.tensor(mode_on, dtype=torch.bool), "attr_allowed": attr_allowed,
        "tgt_in": tgt_in, "tgt_out": tgt_out,
    }
    if any("words" in it for it in items):
        wb, wp, wmasks = [], [], []
        for b, it in enumerate(items):
            for pos, masks in it.get("words", []):
                wb.append(b), wp.append(pos), wmasks.append(masks)
        out["wm_b"] = torch.tensor(wb, dtype=torch.long)
        out["wm_pos"] = torch.tensor(wp, dtype=torch.long)
        allowed = []
        for a, k in enumerate(tx.WM_SIZES):
            bits = torch.tensor([m[a] for m in wmasks], dtype=torch.long).reshape(-1, 1)
            allowed.append((bits >> torch.arange(k)[None]) & 1 == 1)
        out["wm_allowed"] = allowed
    return out


def to_device(batch: dict, device) -> dict:
    """Copy a batch to the device; non_blocking only on CUDA (on MPS it reads freed memory)."""
    nb = torch.device(device).type == "cuda"
    out = {}
    for k, v in batch.items():
        if isinstance(v, list):
            out[k] = [t.to(device, non_blocking=nb) for t in v]
        else:
            out[k] = v.to(device, non_blocking=nb)
    return out


class RowDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict], enc: Encoder):
        self.rows, self.enc = rows, enc

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.enc(self.rows[i])


class BucketBatchSampler(torch.utils.data.Sampler):
    """Infinite random batches of rows with similar length (less padding)."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 0, bucket_mult: int = 50):
        self.lengths = lengths
        self.bs = batch_size
        self.seed = seed
        self.mult = bucket_mult

    def __iter__(self) -> Iterable[list[int]]:
        rng = random.Random(self.seed)
        n = len(self.lengths)
        while True:
            order = list(range(n))
            rng.shuffle(order)
            chunk = self.bs * self.mult
            batches = []
            for i in range(0, n, chunk):
                part = sorted(order[i:i + chunk], key=lambda j: self.lengths[j])
                batches += [part[k:k + self.bs] for k in range(0, len(part), self.bs)]
            rng.shuffle(batches)
            yield from batches
