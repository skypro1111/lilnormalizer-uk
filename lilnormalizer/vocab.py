"""Raw Unicode character vocabulary with a UTF-8 byte fallback.

No preprocessing of any kind: no lowercasing, no Unicode normalisation, no
homoglyph folding. Each code point the vocabulary knows is one token (Latin `B`
U+0042 and Cyrillic `В` U+0412 are different tokens); any other code point
becomes its UTF-8 bytes, one `<BYTE_xx>` token each. `encode` returns, for every
token, the index of the character it came from, so spans given in character
offsets map to tokens and back exactly.
"""
from __future__ import annotations

import random
import unicodedata
from collections import Counter
from typing import Iterable

PAD, BOS, EOS, MASK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<bos>", "<eos>", "<mask>"]
N_BYTES = 256
BYTE0 = len(SPECIALS)            # id of <BYTE_00>
FIRST_CHAR = BYTE0 + N_BYTES     # id of the first character token


def _is_symbol(ch: str) -> bool:
    """Characters whose unseen variants are most likely at inference (emoji, symbols)."""
    return unicodedata.category(ch) in ("So", "Sk", "Sm", "Sc", "Co", "Cn", "Cf", "Mn")


class Vocab:
    def __init__(self, chars: Iterable[str]):
        self.chars = list(chars)
        assert len(set(self.chars)) == len(self.chars)
        assert all(len(c) == 1 for c in self.chars)
        self.char_to_id = {c: FIRST_CHAR + i for i, c in enumerate(self.chars)}

    # --- construction / persistence -------------------------------------------------
    @classmethod
    def build(cls, texts: Iterable[str], min_count: int = 3) -> "Vocab":
        """Characters seen at least `min_count` times, sorted by code point.

        Rarer characters are left to the byte fallback on purpose, so the byte
        embeddings are trained and an unseen emoji at inference is not noise.
        """
        cnt: Counter[str] = Counter()
        for t in texts:
            cnt.update(t)
        return cls(sorted(c for c, n in cnt.items() if n >= min_count))

    def to_dict(self) -> dict:
        return {"chars": "".join(self.chars)}

    @classmethod
    def from_dict(cls, d: dict) -> "Vocab":
        return cls(list(d["chars"]))

    def __len__(self) -> int:
        return FIRST_CHAR + len(self.chars)

    # --- encoding -------------------------------------------------------------------
    def encode(self, text: str, byte_dropout: float = 0.0,
               rng: random.Random | None = None) -> tuple[list[int], list[int]]:
        """Token ids and, per token, the index of its source character.

        `byte_dropout` (training only) sends known symbol/emoji characters to the
        byte fallback with that probability, so byte sequences get training signal.
        """
        ids: list[int] = []
        offs: list[int] = []
        for k, ch in enumerate(text):
            tid = self.char_to_id.get(ch)
            if tid is not None and byte_dropout > 0.0 and _is_symbol(ch):
                if (rng or random).random() < byte_dropout:
                    tid = None
            if tid is None:
                for b in ch.encode("utf-8"):
                    ids.append(BYTE0 + b)
                    offs.append(k)
            else:
                ids.append(tid)
                offs.append(k)
        return ids, offs

    def encode_target(self, text: str) -> list[int]:
        return self.encode(text)[0]

    def decode(self, ids: Iterable[int]) -> str:
        out: list[str] = []
        buf = bytearray()
        for i in ids:
            i = int(i)
            if i == EOS:
                break
            if BYTE0 <= i < FIRST_CHAR:
                buf.append(i - BYTE0)
                continue
            if buf:
                out.append(buf.decode("utf-8", errors="replace"))
                buf = bytearray()
            if i >= FIRST_CHAR:
                out.append(self.chars[i - FIRST_CHAR])
            # PAD / BOS / MASK produce nothing
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)


def char_span_to_tokens(offs: list[int], start: int, end: int) -> tuple[int, int]:
    """[start, end) in characters -> [ts, te) in tokens (offs from Vocab.encode)."""
    ts = te = None
    for t, c in enumerate(offs):
        if ts is None and c >= start:
            ts = t
        if c < end:
            te = t + 1
    assert ts is not None and te is not None and te > ts, (start, end)
    return ts, te


def token_span_to_chars(offs: list[int], n_chars: int, ts: int, te: int) -> tuple[int, int]:
    """[ts, te) in tokens -> [start, end) in characters, widened to whole characters."""
    s = offs[ts]
    e = offs[te - 1] + 1
    return s, min(e, n_chars)
