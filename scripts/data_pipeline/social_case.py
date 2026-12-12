"""v2: Part 2 case of HASHTAG / MENTION spans, read off the inflected head word of `norm`.

v1 labelled every HASHTAG/MENTION span case=NA, although the norm starts with an inflected
noun chosen by the context (`під #X` -> `хештегом X`, `напиши @x` -> `користувачу x`).
Ambiguous forms carry the candidates in morph_alts (marginal loss in train.py); `case` holds
the first candidate in label_spans.py's order (NOM ACC GEN LOC DAT INS).
Norms without such a head word (`#ЄдинаКраїна` -> `ЄдинаКраїна`) stay NA.
"""
from __future__ import annotations

HEAD_CASES = {
    "хештег": ["NOM", "ACC"],
    "хештега": ["ACC", "GEN"],
    "хештегу": ["GEN", "LOC", "DAT"],
    "хештегові": ["DAT"],
    "хештегом": ["INS"],
    "хештезі": ["LOC"],
    "користувач": ["NOM"],
    "користувача": ["ACC", "GEN"],
    "користувачу": ["DAT"],
    "користувачеві": ["DAT"],
    "користувачем": ["INS"],
    "користувачі": ["NOM"],
    "користувачів": ["ACC", "GEN"],
    "користувачам": ["DAT"],
    "користувачами": ["INS"],
}


def social_case(cls: str, norm: str) -> tuple[str, list[str]] | None:
    """-> (case, alts) for HASHTAG/MENTION spans with an inflected head word, else None."""
    if cls not in ("HASHTAG", "MENTION"):
        return None
    w = norm.split()
    if not w:
        return None
    cands = HEAD_CASES.get(w[0].lower())
    if not cands:
        return None
    return cands[0], (cands if len(cands) > 1 else [])


def apply_social_case(span: dict) -> bool:
    """Set case/morph_alts in place; True if the span is a HASHTAG/MENTION with a head word."""
    r = social_case(span.get("semiotic_class", ""), span.get("norm", ""))
    if r is None:
        return False
    span["case"] = r[0]
    alts = {k: v for k, v in (span.get("morph_alts") or {}).items() if k != "case"}
    if r[1]:
        alts["case"] = r[1]
    span["morph_alts"] = alts
    return True
