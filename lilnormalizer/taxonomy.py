"""Tag spaces of the normalizer: semiotic classes, Part 2 form attributes, BIOES tags.

The lists are the Phase 1 lists (`scripts/taxonomy_map.py`) in the same
order; `tests/test_vocab.py` checks that they stay identical.
"""
from __future__ import annotations

SEMIOTIC_CLASSES = [
    "PLAIN", "CARDINAL", "ORDINAL", "DECIMAL", "FRACTION", "MONEY", "MEASURE",
    "PERCENT", "DATE", "TIME", "RANGE", "SCORE", "TELEPHONE", "DIGITS", "ROMAN",
    "MATH", "CODE", "LATIN", "LETTER", "ABBR", "URL", "EMAIL", "HASHTAG",
    "MENTION", "SYMBOL", "EMOJI", "ELONGATION", "PUNCT",
]

CASES = ["NA", "NOM", "GEN", "DAT", "ACC", "INS", "LOC", "VOC"]
GENDERS = ["NA", "MASC", "FEM", "NEUT", "PLURAL_ONLY"]
NUMBERS = ["NA", "SG", "PL"]
ANIMACY = ["NA", "ANIM", "INAN"]
READING_MODES = [
    "DEFAULT", "CARDINAL", "ORDINAL", "COLLECTIVE", "TIME_24H", "TIME_12H_COLLOQ",
    "SCORE_RATIO", "DIGIT_BY_DIGIT", "LETTER_BY_LETTER", "AS_WORD",
    "TRANSLIT_EN", "TRANSLIT_UK", "SYMBOL_VERBAL", "DROP_DELETE",
]

# Part 2 attributes, in the order the model's heads and form vector use them.
ATTRS = {
    "case": CASES,
    "gender": GENDERS,
    "number": NUMBERS,
    "animacy": ANIMACY,
    "reading_mode": READING_MODES,
}
ATTR_NAMES = list(ATTRS)
ATTR_SIZES = [len(v) for v in ATTRS.values()]
ATTR_INDEX = {a: {v: i for i, v in enumerate(vals)} for a, vals in ATTRS.items()}

CLASS_INDEX = {c: i for i, c in enumerate(SEMIOTIC_CLASSES)}

# reading_mode is undefined for these 5 web/code classes in the labelling guide (Phase 1 §3,
# §7.7): the mode loss is masked on them and eval reports the mode without them.
# v4: SYMBOL is unmasked so Part 2 / Part 3 distinguish DIGIT_BY_DIGIT (long tracking numbers
# like №20450987654321) from SYMBOL_VERBAL (short №42).
MODE_MASKED_CLASSES = frozenset({"URL", "EMAIL", "HASHTAG", "MENTION", "CODE"})
MODE_MASKED_IDX = frozenset(CLASS_INDEX[c] for c in MODE_MASKED_CLASSES)

# BIOES span tags over tokens.
TAGS = ["O", "B", "I", "E", "S"]
O, B, I, E, S = range(5)


def allowed_transitions() -> list[tuple[int, int]]:
    """Legal (from, to) pairs of a BIOES chain."""
    nxt = {O: (O, B, S), B: (I, E), I: (I, E), E: (O, B, S), S: (O, B, S)}
    return [(a, b) for a, bs in nxt.items() for b in bs]


ALLOWED_START = (O, B, S)
ALLOWED_END = (O, E, S)


def tags_from_spans(n: int, spans: list[tuple[int, int]]) -> list[int]:
    """BIOES tags for n tokens; spans are [start, end) token ranges, non-overlapping."""
    tags = [O] * n
    for s, e in spans:
        if e - s == 1:
            tags[s] = S
        else:
            tags[s] = B
            for k in range(s + 1, e - 1):
                tags[k] = I
            tags[e - 1] = E
    return tags


def spans_from_tags(tags: list[int]) -> list[tuple[int, int]]:
    """Spans of a (legal) BIOES tag list; an illegal run is cut at the break."""
    spans, start = [], None
    for k, t in enumerate(tags):
        if t == S:
            spans.append((k, k + 1))
            start = None
        elif t == B:
            start = k
        elif t == E and start is not None:
            spans.append((start, k + 1))
            start = None
        elif t == O:
            start = None
    return spans


# v3 train-time-only word-morphology auxiliary targets (Part 1, never used at inference).
# Every Cyrillic word of `original` is supervised at its last character token with the
# union of its pymorphy3 parses (marginal NLL), from data/normalizer/word_morph_v3.json.
WM_UPOS = ["NOUN", "ADJ", "VERB", "PREP", "OTHER"]
WM_ATTRS = {"upos": WM_UPOS, "case": CASES, "gender": GENDERS, "number": NUMBERS}
WM_NAMES = list(WM_ATTRS)
WM_SIZES = [len(v) for v in WM_ATTRS.values()]
