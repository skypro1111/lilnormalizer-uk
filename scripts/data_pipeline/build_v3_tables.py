#!/usr/bin/env python3
"""v3 offline tables for training (pymorphy3; run with normalizer/.venv/bin/python, no torch).

Outputs (gitignored data, uploaded next to train.jsonl; train_gpu.sh checks their sha256):
  data/normalizer/word_morph_v3.json  {"attrs": taxonomy.WM_ATTRS, "words": {key: [upos, case, gender, number]}}
      every Cyrillic word type of train `original` (+ every wrong noun form of the table below),
      keyed lowercased with ’ ʼ ` folded to ', value = 4 bitmasks: the UNION over all pymorphy3
      parses (the head is trained with marginal NLL, so ambiguity adds no label noise).
      Words pymorphy3 does not know (suffix guesses) are left out = IGNORE.
  data/normalizer/disagree_v3.json    {"rows": {row_id: [{s, e, ns, ne, sep, right, wrong: [...]}]}}
      train spans `<cardinal digits><sep><agreeing noun>` with the noun outside every span, and
      the noun forms that DISAGREE with that numeral in that case (V3_BRIEF.md pillar 1).

Disagreement table rules (a pair is kept only when all hold):
  * span class CARDINAL, raw is an integer (digits, optionally grouped by spaces), sep is one space,
    the next token is a lowercase Cyrillic word outside every span, not followed by `-`;
  * the span norm equals uk_numerals.cardinal(n, case, gender, anim) for one of the span's cases
    (label + morph_alts) and the noun's gender/animacy, so years, times, ordinals and noisy
    labels drop out;
  * the noun has exactly one noun lexeme among the pymorphy3 parses that fits the numeral
    (…1 -> case SG; …2-4 NOM/ACC -> NOM PL; …0,5-9,11-14 NOM/ACC -> GEN PL; oblique -> case
    SG/PL; round thousands -> GEN PL), it is known, not plural-only, not indeclinable, not a name;
  * animate nouns in ACC are skipped (два/двох ambiguity), as in v2's b3;
  * wrong forms (V7: plural only): …1 NOM/ACC -> GEN PL, NOM PL; …2-4 NOM/ACC -> GEN PL; 5+ NOM/ACC -> NOM PL;
    oblique -> GEN PL, NOM PL; minus every surface that is valid for any of the span's cases (and, after 2-4,
    the GEN SG `два користувача` variant) and minus every NOM/ACC singular surface of the lexeme
    (`3 день` is a bare ordinal, V7_BRIEF §2);
  * the augmented sentence must pass StressGuard and ProbeGuard (no stress/probe copies);
  * V8: a parse whose lemma is a feminine (or surname) homonym of a measurement unit (BAD_HOMONYM_LEMMAS: вата for
    ват, біта for біт, вольта, герца/герць) is ignored whenever the word also parses as the unit, so `ват` / `біт`
    never get a feminine paradigm (table) or a FEM gender bit (word_morph);
  * V8: the masculine measurement units in ZERO_GEN_PL_UNITS also have the zero-ending GEN PL (= NOM SG surface:
    `десять мегабіт`, `сто ват`, v57 `на шістдесят п'ять ват`), which pymorphy3 does not list (it has only -ів);
    the table treats that surface as GEN PL and word_morph adds the GEN / PL bits to it;
  * V8: `градусу` is never a table noun or a wrong form (the GEN SG of the unit градус is градуса);
  * template consistency: entries are grouped by carrier (sentence with number + noun masked, digits
    masked); in a group of >= 5 entries a case family (NOM/ACC together, every other case alone) seen in
    < 30% of the group is dropped as v57 label noise (e.g. GEN labels in `Усе тримається на <N>.`).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pymorphy3  # noqa: E402

from lilnormalizer import taxonomy as tx  # noqa: E402
from uk_numerals import cardinal  # noqa: E402
from v3_checks import ProbeGuard  # noqa: E402

D = ROOT / "data" / "normalizer"
CYR = "А-Яа-яІіЇїЄєҐґ"
WORD = re.compile(rf"[{CYR}]+(?:['’ʼ`][{CYR}]+)*")
NOUN_AFTER = re.compile(rf"([а-яіїєґ]+(?:'[а-яіїєґ]+)*)(?![{CYR}A-Za-z0-9'’ʼ`-])")
INT_RAW = re.compile(r"\d{1,3}(?:[   ]\d{3})+|\d+")

UPOS = {"NOUN": "NOUN", "ADJF": "ADJ", "ADJS": "ADJ", "PRTF": "ADJ", "PRTS": "ADJ", "VERB": "VERB",
        "INFN": "VERB", "GRND": "VERB", "PREP": "PREP"}
CASE = {"nomn": "NOM", "gent": "GEN", "gen2": "GEN", "datv": "DAT", "accs": "ACC", "ablt": "INS",
        "loct": "LOC", "loc2": "LOC", "voct": "VOC"}
GEN = {"masc": "MASC", "femn": "FEM", "neut": "NEUT"}
NUM = {"sing": "SG", "plur": "PL"}
PM_CASE = {v: k for k, v in CASE.items() if k not in ("gen2", "loc2")}

MORPH = pymorphy3.MorphAnalyzer(lang="uk")
_lexeme_gender: dict = {}

# V8_BRIEF §2: feminine / surname homonyms of masculine measurement units (pymorphy3: `ват` = GEN PL of вата
# "cotton wool", `біт` = GEN PL of біта "bat", `вольта` = a dance / surname Вольта, `герца` / `герці`)
BAD_HOMONYM_LEMMAS = {"вата", "біта", "вольта", "герца", "герць"}
# V8_BRIEF §1: masculine units whose GEN PL is also the zero-ending surface (= NOM SG)
ZERO_GEN_PL_UNITS = {
    "біт", "байт", "кілобіт", "мегабіт", "гігабіт", "терабіт", "кілобайт", "мегабайт", "гігабайт", "терабайт",
    "петабайт", "ват", "кіловат", "мегават", "гігават", "вольт", "кіловольт", "мілівольт", "мегавольт", "ампер",
    "міліампер", "кілоампер", "ом", "кілоом", "мегаом", "герц", "кілогерц", "мегагерц", "гігагерц", "децибел",
    "люмен", "люкс", "бар", "мілібар", "ньютон", "кельвін", "карат", "рентген", "грам", "кілограм", "міліграм",
    "мікрограм"}
BAD_RIGHT_OR_WRONG = {"градусу"}


def parses(word: str) -> list:
    """pymorphy3 parses minus the BAD_HOMONYM_LEMMAS / Abbr readings when the word also parses as a unit lemma."""
    ps = MORPH.parse(word)
    if any(p.normal_form in ZERO_GEN_PL_UNITS and p.tag.POS == "NOUN" and not {"Abbr", "Fixd"} & set(p.tag.grammemes) for p in ps):
        # also the indeclinable abbreviation homonyms (`ват` = ВАТ, NEUT)
        ps = [p for p in ps if p.normal_form not in BAD_HOMONYM_LEMMAS and not {"Abbr", "Fixd"} & set(p.tag.grammemes)]
    return ps


def zero_gen_pl(p, word: str) -> bool:
    """True when `word` is the zero-ending GEN PL of the unit lexeme of parse p (surface = the lemma)."""
    return p.tag.POS == "NOUN" and p.normal_form in ZERO_GEN_PL_UNITS and word == p.normal_form


def num_of(t) -> str | None:
    """pymorphy3 (uk) marks only plural forms; an inflected form without `plur` is singular."""
    if t.number:
        return t.number
    if (t.case or t.gender) and "Pltm" not in t.grammemes:
        return "sing"
    return None


def wm_key(w: str) -> str:
    return re.sub(r"[’ʼ`]", "'", w.lower())


def noun_gender(p) -> set[str]:
    """Lexeme gender of a noun parse (pymorphy3 gives plural forms no gender)."""
    t = p.tag
    if "Pltm" in t.grammemes:
        return {"PLURAL_ONLY"}
    if "ms-f" in t.grammemes:
        return {"MASC", "FEM"}
    if t.gender in GEN:
        return {GEN[t.gender]}
    k = (p.normal_form, str(t.POS))
    if k not in _lexeme_gender:
        g = set()
        for f in p.lexeme:
            if f.tag.gender in GEN:
                g.add(GEN[f.tag.gender])
        _lexeme_gender[k] = g
    return _lexeme_gender[k] or {"NA"}


def word_masks(word: str) -> list[int] | None:
    ps = parses(word)
    if not ps or not any(p.is_known for p in ps):
        return None
    u, c, g, n = set(), set(), set(), set()
    for p in ps:
        if not p.is_known:
            continue
        t = p.tag
        if zero_gen_pl(p, word):  # V8: `мегабіт` is NOM/ACC SG and GEN PL (`вольт` comes without a case tag)
            c |= {"NOM", "ACC", "GEN"}
            n |= {"SG", "PL"}
            u.add("NOUN")
            g.add("MASC")
            continue
        pos = str(t.POS) if t.POS else ""
        u.add(UPOS.get(pos, "OTHER"))
        c.add(CASE.get(t.case, "NA") if t.case else "NA")
        if pos == "NOUN":
            g |= noun_gender(p)
        else:
            g.add(GEN.get(t.gender, "NA") if t.gender else "NA")
        n.add(NUM.get(num_of(t), "NA"))
    out = []
    for name, vals in zip(tx.WM_NAMES, (u, c, g, n)):
        idx = tx.WM_ATTRS[name]
        out.append(sum(1 << idx.index(v) for v in vals))
    return out


# ------------------------------------------------------------------ disagreement table
def k_class(n: int) -> str:
    l1, l2 = n % 10, n % 100
    if l1 == 1 and l2 != 11:
        return "1"
    if l1 in (2, 3, 4) and l2 not in (12, 13, 14):
        return "24"
    return "5"


def expected(n: int, case: str) -> list[tuple[str, str]]:
    """(pymorphy case, number) of the agreeing noun after the cardinal n in a phrase of `case`."""
    k = k_class(n)
    if case in ("NOM", "ACC"):
        return {"1": [(PM_CASE[case], "sing")], "24": [("nomn", "plur")], "5": [("gent", "plur")]}[k]
    if n >= 1000 and n % 1000 == 0:
        return [("gent", "plur")]
    return [(PM_CASE[case], "sing" if k == "1" else "plur")]


def wrong_slots(n: int, case: str) -> list[tuple[str, str]]:
    """V7_BRIEF §2: only PLURAL forms are disagreement typos. `<n> + NOM/ACC SG noun` after n >= 2 is a bare
    ordinal (`3 день` = третій день), never a cardinal to be absorbed, so singular slots are never injected."""
    k = k_class(n)
    if case in ("NOM", "ACC"):
        return {"1": [("gent", "plur"), ("nomn", "plur")],
                "24": [("gent", "plur")],
                "5": [("nomn", "plur")]}[k]
    return [("gent", "plur"), ("nomn", "plur")]


def lexeme_forms(p) -> dict[tuple[str, str], set[str]]:
    out = collections.defaultdict(set)
    for f in p.lexeme:
        t = f.tag
        if t.case and num_of(t):
            c = {"gen2": "gent", "loc2": "loct"}.get(t.case, t.case)
            out[(c, num_of(t))].add(f.word.replace("’", "'"))
    if p.tag.POS == "NOUN" and p.normal_form in ZERO_GEN_PL_UNITS:  # V8: zero-ending GEN PL
        for slot in (("gent", "plur"), ("nomn", "sing"), ("accs", "sing")):  # `вольт` NOM SG has no case tag
            out[slot].add(p.normal_form)
    for k in out:
        out[k] -= BAD_RIGHT_OR_WRONG
    return out


BAD_TAGS = {"Name", "Surn", "Patr", "Geox", "Orgn", "Abbr", "Fixd", "Pltm", "Trad"}
# v5: pluralia tantum whose plural forms pymorphy3 also parses as a singular-having homonym
# (`окулярів` -> lemma `окуляр` "eyepiece", `дверима` -> ...), so the Pltm tag alone misses them.
# Their surface forms are never table nouns (V5_BRIEF.md §1 v5_morph_edge: `двоє окулярів`, not a disagreement).
PLTM_LEMMAS = {"ножиці", "окуляри", "двері", "ворота", "штани", "джинси", "сани", "граблі", "терези", "щипці",
               "шорти", "труси", "макарони", "лещата", "обценьки", "плоскогубці", "кліщі", "легінси", "пасатижі",
               "окуляр", "ножиця", "сані", "граблина", "щипець", "шорта", "джинса", "штан"}
PLTM_FORMS = None


def is_pltm_form(word: str) -> bool:
    global PLTM_FORMS
    if PLTM_FORMS is None:
        PLTM_FORMS = set()
        for lem in PLTM_LEMMAS:
            for p in MORPH.parse(lem):
                if p.tag.POS == "NOUN" and p.normal_form == lem:
                    PLTM_FORMS |= {f.word for f in p.lexeme if "plur" in f.tag.grammemes or "Pltm" in f.tag.grammemes}
    return word in PLTM_FORMS


def table_entry(row: dict, span: dict, others: list[dict]) -> dict | None:
    if span["semiotic_class"] != "CARDINAL" or not INT_RAW.fullmatch(span["raw"]):
        return None
    o, e = row["original"], span["end"]
    if o[e:e + 1] != " ":
        return None
    m = NOUN_AFTER.match(o, e + 1)
    if not m:
        return None
    ns, ne = m.span(1)
    if any(s["start"] < ne and ns < s["end"] for s in others):
        return None
    noun = m.group(1)
    if is_pltm_form(noun) or noun in BAD_RIGHT_OR_WRONG:
        return None
    n = int(re.sub(r"\D", "", span["raw"]))
    if n == 0:
        return None
    cases = list(dict.fromkeys([span["case"]] + list(span.get("morph_alts", {}).get("case") or [])))
    cases = [c for c in cases if c in ("NOM", "GEN", "DAT", "ACC", "INS", "LOC")]
    if not cases:
        return None
    norm = span["norm"].lower()
    # the noun lexeme: a known noun parse that fits the numeral for some case of the span
    fits = {}
    for p in parses(noun):  # V8: without the BAD_HOMONYM_LEMMAS readings of unit surfaces
        t = p.tag
        if t.POS != "NOUN" or not p.is_known or (BAD_TAGS & set(t.grammemes)):
            continue
        g = GEN.get(t.gender) or next(iter(noun_gender(p) - {"NA", "PLURAL_ONLY"}), None)
        if g is None:
            continue
        anim = t.animacy == "anim"
        c_tag = {"gen2": "gent", "loc2": "loct"}.get(t.case, t.case)
        if c_tag is None and zero_gen_pl(p, noun):  # pymorphy3 lists `вольт` NOM SG without a case tag
            c_tag = "nomn"
        slots = {(c_tag, num_of(t))}
        if zero_gen_pl(p, noun):  # V8: `десять мегабіт` = GEN PL
            slots.add(("gent", "plur"))
        for c in cases:
            if slots & set(expected(n, c)) and norm == cardinal(n, c, g, anim):
                fits.setdefault((p.normal_form, g, anim), []).append(p)
    if len(fits) != 1:
        return None
    (lemma, g, anim), ps = next(iter(fits.items()))
    if anim and "ACC" in cases:
        return None
    ok_cases = [c for c in cases if norm == cardinal(n, c, g, anim)]
    # V8: two pymorphy3 lexemes with the same lemma / gender / animacy (`біт`, `бар`) are one noun: union their forms
    forms = collections.defaultdict(set)
    for q in ps:
        for k, v in lexeme_forms(q).items():
            forms[k] |= v
    valid = set()
    for c in cases:
        for slot in expected(n, c):
            valid |= forms.get(slot, set())
    if noun not in valid:
        return None
    if k_class(n) == "24":
        valid |= forms.get(("gent", "sing"), set())
    wrong = set()
    for c in ok_cases:
        for slot in wrong_slots(n, c):
            # V7 (QA r2): after a bare 2-4 an animate GEN PL is the valid collective reading (`троє студентів`),
            # not a typo, so it is never a wrong form there
            if anim and 2 <= n <= 4 and slot == ("gent", "plur"):
                continue
            wrong |= forms.get(slot, set())
    # V7: a plural slot whose surface equals a NOM/ACC singular form (GEN PL `чоловік`, `солдат`) would still put
    # a singular-looking noun after the number; such surfaces are never wrong forms.
    sg_surface = forms.get(("nomn", "sing"), set()) | forms.get(("accs", "sing"), set())
    wrong = sorted(w for w in wrong - valid - sg_surface if w != noun and re.fullmatch(r"[а-яіїєґ']+", w))
    if not wrong:
        return None
    return {"s": span["start"], "e": e, "ns": ns, "ne": ne, "sep": " ", "right": noun, "wrong": wrong,
            "n": n, "case": ok_cases[0], "lemma": lemma}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(D / "train.jsonl"))
    ap.add_argument("--morph-out", default=str(D / "word_morph_v3.json"))
    ap.add_argument("--disagree-out", default=str(D / "disagree_v3.json"))
    ap.add_argument("--stats-out", default=str(D / "v3_tables_stats.json"))
    a = ap.parse_args()
    guard = ProbeGuard()
    words = collections.Counter()
    table = {}
    srcs = {}
    st = collections.Counter()
    by_case = collections.Counter()
    by_k = collections.Counter()
    lemmas = collections.Counter()
    digits = collections.Counter()
    with open(a.train, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            assert r["split"] == "train"
            st["rows"] += 1
            for w in WORD.findall(r["original"]):
                words[wm_key(w)] += 1
            spans = sorted(r["spans"], key=lambda s: s["start"])
            ents = []
            # V5_ADDENDUM §2: v5_case_contrast rows show the LAWFUL case after a governor (`рух 3 груп`,
            # `по 3 об'єктах`, `33 рятувальників`); swapping their noun would erase exactly that signal.
            # V6_BRIEF §4: the v6 case_and_ord_hard rows (ids syn6-edge-case_*) carry the same kind of signal
            # (`близько 5 бригад`, `через 3 хвилини`, `бачив 2 хлопців`) and stay out of the table as well.
            no_table = r.get("bucket") == "v5_case_contrast" or r["id"].startswith("syn6-edge-case_")
            if no_table and r["id"].startswith("syn6-"):
                st["rows_skipped_v6_case_and_ord_hard"] += 1
            for i, s in enumerate(spans):
                if s["semiotic_class"] != "CARDINAL" or no_table:
                    continue
                st["cardinal_spans"] += 1
                ent = table_entry(r, s, spans[:i] + spans[i + 1:])
                if not ent:
                    continue
                o = r["original"]
                keep = []
                for w in ent["wrong"]:
                    t = o[:ent["ns"]] + w + o[ent["ne"]:]
                    if guard.ok({"original": t}):
                        keep.append(w)
                    else:
                        st["wrong_dropped_probe_or_stress"] += 1
                if not keep:
                    continue
                ent["wrong"] = keep
                ent["carrier"] = re.sub(r"\d", "0", (o[:ent["s"]] + "<N>" + o[ent["ne"]:]).lower())
                ents.append(ent)
                by_case[ent["case"]] += 1
                by_k[k_class(ent["n"])] += 1
                lemmas[ent["lemma"]] += 1
                digits[len(str(ent["n"]))] += 1
            if ents:
                table[r["id"]] = ents
                st["rows_with_pairs"] += 1
                st["pairs"] += len(ents)
                srcs[r["id"]] = r["source"]
    # template consistency (label noise of v57 carriers)
    fam = lambda c: "NA" if c in ("NOM", "ACC") else c  # noqa: E731
    groups = collections.defaultdict(list)
    for rid, ents in table.items():
        for e in ents:
            groups[e.pop("carrier")].append((rid, e))
    drop = set()
    for key, items in groups.items():
        if len(items) < 5:
            continue
        cnt = collections.Counter(fam(e["case"]) for _, e in items)
        for rid, e in items:
            if cnt[fam(e["case"])] / len(items) < 0.3:
                drop.add((rid, e["s"]))
    st["pairs_dropped_template_minority_case"] = len(drop)
    for rid in list(table):
        table[rid] = [e for e in table[rid] if (rid, e["s"]) not in drop]
        if not table[rid]:
            del table[rid]
    st["rows_with_pairs"] = len(table)
    st["pairs"] = sum(len(v) for v in table.values())
    for rid, ents in table.items():
        st[f"pairs_source_{srcs[rid]}"] += len(ents)
    by_case, by_k, lemmas, digits = (collections.Counter() for _ in range(4))
    for ents in table.values():
        for e in ents:
            by_case[e["case"]] += 1
            by_k[k_class(e["n"])] += 1
            lemmas[e["lemma"]] += 1
            digits[len(str(e["n"]))] += 1
    for ents in table.values():
        for e in ents:
            for w in e["wrong"] + [e["right"]]:
                words.setdefault(wm_key(w), 0)
    cache = {}
    for w in words:
        m = word_masks(w)
        if m is None:
            st["words_unknown"] += 1
            continue
        cache[w] = m
    st["word_types"] = len(words)
    st["word_types_cached"] = len(cache)
    tok_total = sum(words.values())
    tok_known = sum(c for w, c in words.items() if w in cache)
    st["word_tokens"] = tok_total
    st["word_tokens_cached"] = tok_known
    json.dump({"attrs": tx.WM_ATTRS, "words": cache}, open(a.morph_out, "w"), ensure_ascii=False,
              separators=(",", ":"))
    json.dump({"rows": table}, open(a.disagree_out, "w"), ensure_ascii=False, separators=(",", ":"))
    stats = dict(st, by_case=dict(by_case), by_k=dict(by_k), distinct_nouns=len(lemmas),
                 top_nouns=lemmas.most_common(30), by_digits=dict(sorted(digits.items())))
    json.dump(stats, open(a.stats_out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
