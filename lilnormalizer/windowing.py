"""Pure-Python sliding-window planning and right-to-left span splicing (zero ML dependencies)."""
from __future__ import annotations

import re
from dataclasses import dataclass

MAX_LEN = 320
OVERLAP = 64
_SENT_END = re.compile(r"[.!?…]+[\"»)\]]*\s+")


def splice(text: str, spans: list[tuple[int, int, str]]) -> str:
    """Replace non-overlapping [s, e) by norm, right to left."""
    for s, e, norm in sorted(spans, key=lambda x: x[0], reverse=True):
        text = text[:s] + norm + text[e:]
    return text


@dataclass
class Window:
    text_idx: int
    start: int       # window = text[start:end]
    end: int
    core_lo: int     # a span is kept from this window if core_lo <= span.start < core_hi
    core_hi: int


def plan_windows(text: str, max_len: int = MAX_LEN, overlap: int = OVERLAP, text_idx: int = 0) -> list[Window]:
    """Cover text with windows of <= max_len chars whose cores partition [0, len)."""
    n = len(text)
    if n <= max_len:
        return [Window(text_idx, 0, n, 0, n)]
    cuts = sorted({0, n, *(m.end() for m in _SENT_END.finditer(text))})
    wins: list[Window] = []
    a = 0
    half = overlap // 2
    while a < n:
        # Pack whole sentences into the core, leaving half the overlap of context on each
        # side: a cut at an abbreviation dot (`буд. 12`, `XIX ст.`) then still shows the
        # model the whole span, and the span is kept from the window holding its start.
        fits = [c for c in cuts if a < c <= a + max_len - overlap]
        if fits:
            b = max(fits)
            wins.append(Window(text_idx, max(0, a - half), min(n, b + half), a, b))
            a = b
            continue
        b = min(c for c in cuts if c > a)  # one sentence longer than max_len
        pos, lo = a, a
        while True:
            end = min(pos + max_len, b)
            hi = b if end == b else end - overlap // 2
            wins.append(Window(text_idx, pos, end, lo, hi))
            if end == b:
                break
            nxt = end - overlap
            # Start the next window after a space if one is near, never past `hi`
            for k in range(nxt, min(nxt + overlap // 2, hi)):
                if text[k].isspace():
                    nxt = k + 1
                    break
            pos, lo = nxt, hi
        a = b
    return wins


def merge_spans(spans: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Sort by start and drop any span overlapping an earlier kept one."""
    out: list[tuple[int, int, str]] = []
    for s in sorted(spans, key=lambda x: (x[0], x[1])):
        if out and s[0] < out[-1][1]:
            continue
        out.append(s)
    return out
