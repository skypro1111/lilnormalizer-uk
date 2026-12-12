#!/usr/bin/env python3
"""Phase 1.3 — clean negative (O-class, spans = []) corpus.

Sources
  focus      data/text_focus_uk.jsonl (32k book sentences; '*' focus marks stripped,
             U+2019 apostrophe -> "'" the way v57 writes it)
  v57_id     dataset_v57 rows whose original == verbalized (Pass-through, Важкі негативи, ...)
             — these stay in the main v57 rows, not duplicated here
  v57_verb   verbalized side of v57 rows: already-normal text must pass through unchanged
             (idempotence).  Each carries `src_id` so the split keeps it with its source row.

The filter is empirical: a sentence is kept only if everything in it is something
dataset_v57 leaves untouched outside spans.
  * characters: Cyrillic letters, space and . , — : ' - ; ! ( ) ? « » "
    (no digits, Latin, ’ “ „ …, en dash, symbols, emoji — v57 rewrites all of them)
  * no ALL-CAPS word of 2+ letters (v57 lowercases/spells acronyms: НАТО -> Нато)
  * no tripled letters (elongations: Дякуююю -> Дякую)
  * no initials or dotted abbreviations (І. Франко, т. д., вул., ст.)
Hard negatives = sentences with hyphenated words, apostrophes, dashes, quotes,
colons, or ordinal/cardinal number words spelled out.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

ALLOWED = re.compile(r"^[А-ЩЬЮЯЄІЇҐа-щьюяєіїґ' .,—:;!?()«»\"\-]+$")
CAPS = re.compile(r"\b[А-ЩЬЮЯЄІЇҐ]{2,}\b|\b[А-ЩЬЮЯЄІЇҐ][а-щьюяєіїґ]*[А-ЩЬЮЯЄІЇҐ]")
TRIPLE = re.compile(r"([А-ЩЬЮЯЄІЇҐа-щьюяєіїґ])\1\1", re.I)
INITIAL = re.compile(r"(?:^|[\s(«])[А-ЩЬЮЯЄІЇҐ]\.")
ABBR_DOT = re.compile(r"(?:^|[\s(«])[а-щьюяєіїґ]{1,4}\.\s*[а-щьюяєіїґ,]|(?:^|\s)(?:т|р|ст|вул|буд|кв|обл|м|с|ім|св|див|грн|тис|млн|млрд)\.")
HYPH = re.compile(r"[А-ЩЬЮЯЄІЇҐа-щьюяєіїґ]-[А-ЩЬЮЯЄІЇҐа-щьюяєіїґ]")
NUMWORD = re.compile(r"\b(один|одна|два|дві|три|чотири|п'ять|шість|сім|вісім|дев'ять|десять|сто|тисяч\w*|"
                     r"перш\w+|друг\w+|трет\w+|четверт\w+|п'ят\w+|сьом\w+|двоє|троє|четверо|п'ятеро)\b", re.I)


def clean_ok(t: str) -> str | None:
    if not t or len(t) > 320 or not ALLOWED.match(t):
        return "chars"
    if CAPS.search(t):
        return "caps"
    if TRIPLE.search(t):
        return "elongation"
    if INITIAL.search(t[1:]) or ABBR_DOT.search(t):
        return "abbr"
    if "  " in t or t != t.strip():
        return "space"
    return None


def is_hard(t: str) -> bool:
    return bool(HYPH.search(t) or "'" in t or "—" in t or " - " in t or "«" in t or ":" in t
                or NUMWORD.search(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--focus", default="data/text_focus_uk.jsonl")
    ap.add_argument("--v57", default="data/normalizer/labeled_v57.jsonl")
    ap.add_argument("--out", default="data/normalizer/negatives.jsonl")
    ap.add_argument("--v57-verb", type=int, default=12000, help="idempotence negatives to sample")
    ap.add_argument("--seed", type=int, default=57)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rej = {}
    seen = set()
    out = []
    v57_orig = set()
    v57_rows = []
    for line in open(args.v57):
        r = json.loads(line)
        v57_orig.add(r["original"])
        v57_rows.append(r)
    for i, line in enumerate(open(args.focus)):
        t = json.loads(line)["text"].replace("*", "").replace("’", "'").replace("ʼ", "'")
        t = re.sub(r"\s+", " ", t).strip()
        why = clean_ok(t)
        if why:
            rej[why] = rej.get(why, 0) + 1
            continue
        if t in seen or t in v57_orig:
            rej["dup"] = rej.get("dup", 0) + 1
            continue
        seen.add(t)
        out.append({"id": f"focus-{i}", "source": "focus", "original": t, "verbalized": t, "spans": [],
                    "hard": is_hard(t), "combo_names": ["NEG:focus"]})
    n_focus = len(out)
    # idempotence negatives from the verbalized side of v57 (only non-trivial rows)
    cand = [r for r in v57_rows if r["spans"] and not r.get("anomaly")]
    rng.shuffle(cand)
    k = 0
    for r in cand:
        if k >= args.v57_verb:
            break
        t = r["verbalized"]
        why = clean_ok(t)
        if why or t in seen or t in v57_orig:
            continue
        seen.add(t)
        out.append({"id": f"v57verb-{r['id']}", "source": "v57_verb", "src_id": r["id"], "original": t,
                    "verbalized": t, "spans": [], "hard": True, "combo_names": ["NEG:v57_verb"]})
        k += 1
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fo:
        for r in out:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    hard = sum(r["hard"] for r in out)
    print(f"focus kept {n_focus} / 32000, rejected {rej}")
    print(f"v57_verb {k}; total {len(out)}; hard {hard}")


if __name__ == "__main__":
    main()
