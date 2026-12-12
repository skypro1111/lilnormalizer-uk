"""v3 online, stochastic, TRAIN-ONLY augmentation of rows (V3_BRIEF.md pillars 1 and 2).

Nothing here runs at inference: the model still sees raw text with zero preprocessing.
`Augmenter(row, rng)` returns a NEW row (the input row is never mutated) in which

  * noun disagreement (pillar 1): a correctly agreeing noun right after a cardinal span
    (`стоять 4 книги`) is swapped for a disagreeing form (`4 книг`) from the offline table
    data/normalizer/disagree_v3.json (scripts/build_v3_tables.py); the span grows to cover
    the wrong noun and its norm gets ` + sep + right noun`, so `verbalized` is unchanged;
  * typography (pillar 2) inside spans: `№` -> `N°`/`No.`/`No `, `×` -> `x`/`х`/`*`,
    `м²` -> `м2`/`м^2`, `°C` -> ` C`/` oC`/`℃`, decimal `,` -> `.`, range `–`/`…` ->
    `...`/`..`/`--`/`-`, ISO currency codes (`грн`/`₴` -> `UAH`, `$` -> `USD`, `€` -> `EUR`,
    prefix moved to suffix: `$500` -> `500 USD`); the span's `norm` and the row's `verbalized`
    stay identical;
  * parentheses (addendum A1): a span, or a span plus one neighbouring word, is wrapped in
    `(` `)` that stay OUTSIDE every span and pass through to `verbalized`, so the span tagger
    learns never to swallow or bridge a bracket;
  * apostrophes outside spans: `'` -> `ʼ` (passed through, as v57 does with `ʼ`: original and
    verbalized change together) or `’`/`` ` `` (a new PUNCT span normalizing the word back to
    `'`, as v57 does with `’` and `` ` ``).

Invariant (checked on every call, and over 5,000 train rows in tests/test_augment.py):
splice(aug_original, aug_spans) == aug_verbalized, with spans sorted, disjoint and
aug_original[start:end] == raw. A row that would break it is returned unchanged.
Rows whose `split` is not "train" are always returned unchanged.
"""
from __future__ import annotations

import collections
import json
import random
import re

CYR = "А-Яа-яІіЇїЄєҐґ"
APOS_WORD = re.compile(rf"(?<![{CYR}A-Za-z0-9'’ʼ`])[{CYR}]+(?:'[{CYR}]+)+(?![{CYR}A-Za-z0-9'’ʼ`])")

# probabilities from V3_BRIEF.md
P_DEFAULT = {"noun": 0.25, "numero": 0.35, "times": 0.40, "super": 0.40, "temp": 0.35,
             "decimal": 0.30, "range": 0.30, "apostrophe": 0.10, "paren": 0.12, "currency": 0.20}
PAREN_SKIP = {"EMOJI", "PUNCT", "ELONGATION"}
_PAREN_BEFORE = re.compile(r"\s")
_PAREN_AFTER = re.compile(r"[\s.,;:!?]")
_WORD_LEFT = re.compile(rf"([{CYR}A-Za-z0-9'’ʼ.-]+) $")
_WORD_RIGHT = re.compile(rf"^ ([{CYR}A-Za-z0-9'’ʼ-]+)")
_CUR_SUFFIX = [(re.compile(r"(\s?)(грн\.?|₴)$"), "грив", "UAH"), (re.compile(r"(\s?)\$$"), "долар", "USD"),
               (re.compile(r"(\s?)€$"), "євро", "EUR")]
_CUR_PREFIX = [(re.compile(r"^\$\s?(\d[\d\s\u00a0\u202f.,]*\d|\d)$"), "долар", "USD"),
               (re.compile(r"^€\s?(\d[\d\s\u00a0\u202f.,]*\d|\d)$"), "євро", "EUR"),
               (re.compile(r"^₴\s?(\d[\d\s\u00a0\u202f.,]*\d|\d)$"), "грив", "UAH")]

NUMERO_CLASSES = {"SYMBOL", "CODE", "ABBR", "DATE", "URL"}
TIMES_CLASSES = {"MEASURE", "MATH"}
SUPER_CLASSES = {"MEASURE", "MONEY", "ABBR", "SYMBOL"}
DECIMAL_CLASSES = {"DECIMAL", "MEASURE", "PERCENT", "MONEY"}
RANGE_CLASSES = {"RANGE", "DATE", "TIME", "MONEY", "MEASURE", "PERCENT"}

_DECIMAL_NORM = re.compile(r"(?<![а-яіїєґ'])(ціл[а-яіїєґ]*|копій[а-яіїєґ]*|цент[а-яіїєґ]*)")
_RANGE_NORM = re.compile(r"^(від|з|із) | (до|по) ")
_RANGE_SEP = re.compile(r"(?<=[\d%°])(\s?)(…|–|—|-{1,2}|\.{2,3})(\s?)(?=[-−+]?[$€₴£]?\d)")
_TEMP = re.compile(r"(\s?)°\s?([CС])(?![A-Za-zА-Яа-яІіЇїЄєҐґ])")
_SUPER = re.compile(rf"(?<=[{CYR}A-Za-z])([²³])")
_TIMES = re.compile(r"(?<=[\d)])(\s*)×(\s*)(?=\d)")
_NUMERO = re.compile(r"№(\s*)(?=\S)")


def splice(orig: str, spans: list[dict]) -> str:
    out = orig
    for s in sorted(spans, key=lambda x: -x["start"]):
        out = out[:s["start"]] + s["norm"] + out[s["end"]:]
    return out


def check_row(row: dict) -> bool:
    """Sorted, disjoint spans whose raw matches the text, and splice(original) == verbalized."""
    sp = row["spans"]
    o = row["original"]
    if any(a["end"] > b["start"] for a, b in zip(sp, sp[1:])):
        return False
    if any(o[s["start"]:s["end"]] != s["raw"] or s["end"] <= s["start"] for s in sp):
        return False
    return splice(o, sp) == row["verbalized"]


class _State:
    """Mutable working copy: original text, verbalized text, spans sorted by start."""

    def __init__(self, row: dict):
        self.orig = row["original"]
        self.verb = row["verbalized"]
        self.spans = [dict(s) for s in sorted(row["spans"], key=lambda s: s["start"])]

    def set_raw(self, i: int, new_raw: str, new_norm: str | None = None, new_end_in_orig: int | None = None):
        """Replace text [start_i, end) of the original (end defaults to span i's end) by new_raw,
        which becomes span i's raw; later spans are shifted."""
        s = self.spans[i]
        end = s["end"] if new_end_in_orig is None else new_end_in_orig
        delta = len(new_raw) - (end - s["start"])
        self.orig = self.orig[:s["start"]] + new_raw + self.orig[end:]
        s["raw"], s["end"] = new_raw, s["start"] + len(new_raw)
        if new_norm is not None:
            s["norm"] = new_norm
        for t in self.spans[i + 1:]:
            t["start"] += delta
            t["end"] += delta


class Augmenter:
    """Callable row -> augmented row. `disagree`: {row_id: [entry, ...]} (build_v3_tables.py)."""

    def __init__(self, disagree: dict | None = None, p: dict | None = None, typography: bool = True,
                 punct_attrs: dict | None = None):
        self.disagree = disagree or {}
        self.p = dict(P_DEFAULT)
        if p:
            self.p.update(p)
        self.typography = typography
        # v57 labels of the 20 spans that turn `’`/`` ` `` back into `'` (majority: PUNCT DEFAULT NA)
        self.punct_attrs = punct_attrs or {"semiotic_class": "PUNCT", "reading_mode": "DEFAULT", "case": "NA",
                                           "gender": "NA", "number": "NA", "animacy": "NA", "morph_alts": {}}
        self.stats: collections.Counter = collections.Counter()

    @classmethod
    def from_files(cls, disagree_path: str | None, **kw) -> "Augmenter":
        dis = None
        if disagree_path:
            with open(disagree_path, encoding="utf-8") as f:
                dis = json.load(f)["rows"]
        return cls(dis, **kw)

    # ------------------------------------------------------------------ entry point
    def __call__(self, row: dict, rng: random.Random | None = None) -> dict:
        rng = rng or random
        if row.get("split") != "train":
            self.stats["skip_not_train"] += 1
            return row
        st = _State(row)
        changed = []
        ents = self.disagree.get(row["id"])
        if ents and self._nouns(st, ents, rng):
            changed.append("noun")
        if self.typography:
            if rng.random() < self.p["apostrophe"] and self._apostrophe(st, rng):
                changed.append("apostrophe")
            changed += self._typography(st, rng)
            if st.spans and rng.random() < self.p["paren"] and self._paren(st, rng):
                changed.append("paren")
        if not changed:
            return row
        out = dict(row, original=st.orig, verbalized=st.verb, spans=st.spans, augmented=changed)
        if not check_row(out):
            self.stats["invariant_fail"] += 1
            return row
        for c in changed:
            self.stats[c] += 1
        self.stats["rows_changed"] += 1
        return out

    # ------------------------------------------------------------------ pillar 1
    def _nouns(self, st: _State, ents: list[dict], rng) -> bool:
        done = False
        # right to left, so the offsets of the entries still to come stay valid
        for e in sorted(ents, key=lambda x: -x["s"]):
            if rng.random() >= self.p["noun"]:
                continue
            i = next((k for k, s in enumerate(st.spans) if s["start"] == e["s"] and s["end"] == e["e"]), None)
            if i is None or st.orig[e["e"]:e["ns"]] != e["sep"] or st.orig[e["ns"]:e["ne"]] != e["right"]:
                self.stats["noun_stale"] += 1
                continue
            if i + 1 < len(st.spans) and st.spans[i + 1]["start"] < e["ne"]:
                continue
            s = st.spans[i]
            wrong = rng.choice(e["wrong"])
            st.set_raw(i, s["raw"] + e["sep"] + wrong, s["norm"] + e["sep"] + e["right"], new_end_in_orig=e["ne"])
            done = True
        return done

    # ------------------------------------------------------------------ pillar 2
    def _apostrophe(self, st: _State, rng) -> bool:
        """Words with ASCII `'` outside every span: `ʼ` passes through, `’`/`` ` `` gets a PUNCT span."""
        spans = st.spans
        cands = []
        for m in APOS_WORD.finditer(st.orig):
            a, b = m.span()
            if any(s["start"] < b and a < s["end"] for s in spans):
                continue
            cands.append((a, b))
        if not cands:
            return False
        kind = rng.choices(["ʼ", "’", "`"], [0.5, 0.35, 0.15])[0]
        if kind == "ʼ":
            for a, b in cands:   # same length: offsets unchanged
                st.orig = st.orig[:a] + st.orig[a:b].replace("'", "ʼ") + st.orig[b:]
            st.verb = splice(st.orig, spans)
            return True
        a, b = rng.choice(cands)
        word = st.orig[a:b]
        new = dict(self.punct_attrs, start=a, end=b, raw=word.replace("'", kind), norm=word,
                   provenance={"class": "augment_v3", "morph": "augment_v3"})
        new["morph_alts"] = dict(new["morph_alts"])
        st.orig = st.orig[:a] + new["raw"] + st.orig[b:]
        st.spans = sorted(spans + [new], key=lambda s: s["start"])
        return True

    def _paren(self, st: _State, rng) -> bool:
        """Wrap span i (optionally with the word just left or right of it) in brackets outside the span."""
        spans, o = st.spans, st.orig
        cands = [i for i, s in enumerate(spans) if s["semiotic_class"] not in PAREN_SKIP
                 and s["raw"].strip() == s["raw"] and not re.search(r"[()]", s["raw"])]
        if not cands:
            return False
        i = rng.choice(cands)
        a, b = spans[i]["start"], spans[i]["end"]
        r = rng.random()
        # a neighbouring word goes inside only for a clause-final aside: `(орієнтовно 11 хв).`
        if not re.match(r"^\s*([.,;:!?—–-]|$)", o[b:]) and not (r >= 0.2 and re.match(r"^ [^\s]+\s*([.,;:!?—–-]|$)", o[b:])):
            r = 1.0
        if r < 0.2 and (m := _WORD_LEFT.search(o[:a])) and not any(s["end"] > m.start() and s["start"] < a for s in spans):
            a = m.start(1)
        elif r < 0.4 and (m := _WORD_RIGHT.search(o[b:])) and not any(s["start"] < b + m.end() and s["end"] > b for s in spans):
            b = b + m.end(1)
        if (a > 0 and not _PAREN_BEFORE.match(o[a - 1])) or (b < len(o) and not _PAREN_AFTER.match(o[b])):
            return False
        if any(s["start"] < a < s["end"] or s["start"] < b < s["end"] for s in spans):
            return False
        st.orig = o[:a] + "(" + o[a:b] + ")" + o[b:]
        for s in spans:
            if s["start"] >= b:
                s["start"] += 2
                s["end"] += 2
            elif s["start"] >= a:
                s["start"] += 1
                s["end"] += 1
        st.verb = splice(st.orig, spans)
        return True

    def _typography(self, st: _State, rng) -> list[str]:
        done = []
        p = self.p
        for i in range(len(st.spans)):
            s = st.spans[i]
            cls, raw, norm = s["semiotic_class"], s["raw"], s["norm"]
            dotted = False
            if cls in NUMERO_CLASSES and "№" in raw and "номер" in norm and rng.random() < p["numero"]:
                raw = _NUMERO.sub(lambda m: rng.choice(["N°", "N° ", "No. ", "No ", "No."]), raw)
                done.append("numero")
            if cls in TIMES_CLASSES and _TIMES.search(raw) and rng.random() < p["times"]:
                sym = rng.choice(["x", "X", "х", "Х"] + (["*"] if cls == "MATH" else []))
                toggle = rng.random() < 0.3      # one decision per span: 2×3 <-> 2 x 3, 40×40×40 stays uniform

                def times(m):
                    l, r = m.group(1), m.group(2)
                    if toggle:
                        l = r = "" if (l or r) else " "
                    return l + sym + r
                raw = _TIMES.sub(times, raw)
                done.append("times")
            if cls in SUPER_CLASSES and _SUPER.search(raw) and rng.random() < p["super"]:
                caret = rng.random() < 0.25
                raw = _SUPER.sub(lambda m: ("^" if caret else "") + ("2" if m.group(1) == "²" else "3"), raw)
                done.append("super")
            if cls == "MEASURE" and "градус" in norm and _TEMP.search(raw) and rng.random() < p["temp"]:
                def temp(m):
                    sp0, c = m.group(1), m.group(2)
                    return rng.choice([sp0 + "°" + ("С" if c == "C" else "C"), " C", " С", " oC", sp0 + "℃", "C"])
                raw = _TEMP.sub(temp, raw, count=1)
                done.append("temp")
            if (cls in DECIMAL_CLASSES and re.search(r"\d,\d", raw) and not re.search(r"\d\.\d", raw)
                    and _DECIMAL_NORM.search(norm) and rng.random() < p["decimal"]):
                raw = re.sub(r"(?<=\d),(?=\d)", ".", raw)
                dotted = True
                done.append("decimal")
            if (cls in RANGE_CLASSES and not dotted and "–" not in norm and "—" not in norm
                    and _RANGE_NORM.search(norm) and not (cls == "DATE" and re.search(r"\d\.\d", raw))):
                ms = list(_RANGE_SEP.finditer(raw))
                if len(ms) == 1 and rng.random() < p["range"]:
                    m = ms[0]
                    neg = raw[m.end():m.end() + 1] in "-−"
                    opts = ["...", "..", "…"] if neg else ["...", "..", "--", "-", "…", "–"]
                    opts = [o for o in opts if o != m.group(2)]
                    raw = raw[:m.start(2)] + rng.choice(opts) + raw[m.end(2):]
                    done.append("range")
            if cls == "MONEY" and rng.random() < p["currency"]:
                new = None
                for rx, stem, code in _CUR_SUFFIX:
                    if (m := rx.search(raw)) and stem in norm and not re.search(r"[$€₴]|грн", raw[:m.start()]):
                        new = raw[:m.start()] + " " + code
                        break
                else:
                    for rx, stem, code in _CUR_PREFIX:
                        if (m := rx.match(raw)) and stem in norm:
                            new = m.group(1) + " " + code
                            break
                if new:
                    raw = new
                    done.append("currency")
            if raw != s["raw"]:
                st.set_raw(i, raw)
        return done
