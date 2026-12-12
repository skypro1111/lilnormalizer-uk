#!/usr/bin/env python3
"""Phase 1.1 — exact span alignment of dataset_v57.jsonl.

For every row (original -> verbalized) find spans [{start, end, raw, norm}] over
`original` such that splicing norm into original (right to left) reproduces
`verbalized` exactly.  Round-trip is exact by construction (every alignment is a
partition of both strings) and is re-verified row by row; what the rules below
decide is WHERE the boundaries go.

1. Tokens: whitespace runs, emoji runs, words; edge punctuation (`«„"“‘([{` in
   front, `,;:.!?…»"”’)]}` behind) is peeled into one-char tokens so lists,
   quotes and sentence ends can anchor the alignment.
2. difflib.SequenceMatcher (autojunk off) aligns the token lists.
3. Change regions separated only by whitespace and/or bare dots are merged
   ("721,61 грн." and "буд. 12." are one span each) — except a dot that ends a
   sentence on both sides (". " + capital), which stays an anchor.
4. Emoji at the edge of a change region become their own deletion span.
5. Common non-alphanumeric edges are trimmed out of a span ("5." -> "п'яти."
   keeps the dot outside); letters/digits are never trimmed.
6. Spans grow over glued word characters (initial "І" + deleted "." -> "І.").
7. Merges like "i.e. Netflix" / "ДСНС А. М." are split when the edge token has a
   known stand-alone reading (collected from single-token spans in pass 1) that
   matches the edge of norm exactly.
8. A digit-only span whose norm is not purely numeral ("3" -> "секунду на три",
   caused by a gap word matching inside the previous verbalization) is re-cut so
   the digits keep the numeral reading.
9. Deletions (norm == "") take the whitespace on their right, else on their left.

Usage: python scripts/extract_spans.py [--src dataset_v57.jsonl]
       [--out data/normalizer/spans_v57.jsonl]
"""
from __future__ import annotations

import argparse
import collections
import difflib
import json
import re
import sys
from pathlib import Path

TOK_RE = re.compile(r"\s+|\S+")
# punctuation peeled off the edges of a word into one-char tokens, so that a
# list "17, 41, 47" or a quote can anchor the alignment between entities
LEAD = set("«„\"“‘([{")
TRAIL = set(",;:.!?…»\"”’)]}")
EMOJI_RUN = re.compile(r"([\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]+)")
EMOJI_RE = re.compile(r"^(?:[:;]-?[)(DPpOo]+|[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D\U0001F3FB-\U0001F3FF]+)$")


def tokens(s: str) -> list[str]:
    out = []
    words = []
    for w in TOK_RE.findall(s):
        words.extend(x for x in EMOJI_RUN.split(w) if x)
    for w in words:
        if w.isspace() or EMOJI_RUN.fullmatch(w):
            out.append(w)
            continue
        i, j = 0, len(w)
        while i < j - 1 and w[i] in LEAD:
            i += 1
        while j > i + 1 and w[j - 1] in TRAIL:
            j -= 1
        out.extend(w[:i])
        out.append(w[i:j])
        out.extend(w[j:])
    return out


def splice(orig: str, spans: list[dict]) -> str:
    out = orig
    for sp in sorted(spans, key=lambda x: x["start"], reverse=True):
        out = out[: sp["start"]] + sp["norm"] + out[sp["end"]:]
    return out


def _is_trim_char(c: str) -> bool:
    return not c.isalnum()


KNOWN: dict = {}
_NUMLEX: set = set()


def _numlex() -> set:
    """Every word the numeral verbalizer can produce (closed class), for _fix_weak_anchor."""
    if not _NUMLEX:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from uk_numerals import CASES, cardinal, ordinal
        ns = list(range(0, 1001)) + [k * 10 ** e for e in (3, 6, 9, 12) for k in (1, 2, 5, 21)]
        for n in ns:
            for c in CASES:
                for g in ("MASC", "FEM", "NEUT"):
                    for an in (False, True):
                        _NUMLEX.update(cardinal(n, c, g, an).split())
                        try:
                            _NUMLEX.update(ordinal(n, c, g, an).split())
                        except ValueError:
                            pass
                try:
                    _NUMLEX.update(ordinal(n, c, "PL").split())
                except ValueError:
                    pass
    return _NUMLEX


def _is_numeric_norm(norm: str) -> bool:
    lex = _numlex()
    return all(w in lex or re.search(r"(ьом|ьома|ома|ом|еро|ьох|ох|ма)$", w)
               for w in re.findall(r"[а-щьюяєіїґ']+", norm.lower()))


def _fix_weak_anchor(orig, verb, spans):
    """'500 Мбіт/с на 3' -> SequenceMatcher may tie the gap word 'на' to the 'на' of
    'на секунду', leaving '3' -> 'секунду на три'.  Re-cut prev+gap+cur so the digit
    span keeps a purely numeral reading."""
    for i in range(1, len(spans)):
        prev, cur = spans[i - 1], spans[i]
        raw = orig[cur["start"]:cur["end"]]
        norm = verb[cur["vs"]:cur["ve"]]
        if not re.fullmatch(r"[\d \u00a0]+", raw) or not norm or _is_numeric_norm(norm):
            continue
        gap = orig[prev["end"]:cur["start"]]
        if not gap.strip() or verb[prev["ve"]:cur["vs"]] != gap:
            continue
        whole = verb[prev["vs"]:cur["ve"]]
        k = whole.rfind(gap)
        tail = whole[k + len(gap):] if k > 0 else ""
        if k > 0 and tail and _is_numeric_norm(tail):
            prev["ve"] = prev["vs"] + k
            cur["vs"] = prev["ve"] + len(gap)
    return spans


def align(orig: str, verb: str) -> list[dict]:
    if orig == verb:
        return []
    a, b = tokens(orig), tokens(verb)
    # char offsets of token starts
    ao = [0]
    for t in a:
        ao.append(ao[-1] + len(t))
    bo = [0]
    for t in b:
        bo.append(bo[-1] + len(t))
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    ops = sm.get_opcodes()
    # regions in token index space: list of [i1,i2,j1,j2]
    regions: list[list[int]] = []
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        regions.append([i1, i2, j1, j2])
    # merge regions separated only by whitespace-only equal blocks
    merged: list[list[int]] = []
    for r in regions:
        if merged:
            p = merged[-1]
            gap = a[p[1]: r[0]]
            gapb = b[p[3]: r[2]]
            # whitespace and bare dots are not anchors: "буд. 12." must not
            # tie the abbreviation dot to the sentence-final dot
            # ... but a dot that ends a sentence on both sides ("ua. Таак", "#3. ЄС") is one
            if all(t.isspace() or t == "." for t in gap) and all(t.isspace() or t == "." for t in gapb) \
                    and not (_sent_break(a, p[1], r[0]) and _sent_break(b, p[3], r[2])):
                p[1], p[3] = r[1], r[3]
                continue
        merged.append(r)
    merged = _peel_emoji(a, b, merged)
    spans = []
    for i1, i2, j1, j2 in merged:
        s, e = ao[i1], ao[i2]
        vs, ve = bo[j1], bo[j2]
        # trim common non-alnum prefix
        while s < e and vs < ve and orig[s] == verb[vs] and _is_trim_char(orig[s]):
            s += 1
            vs += 1
        while s < e and vs < ve and orig[e - 1] == verb[ve - 1] and _is_trim_char(orig[e - 1]):
            e -= 1
            ve -= 1
        if s == e and vs == ve:
            continue
        spans.append({"start": s, "end": e, "vs": vs, "ve": ve})
    spans = _fix_insertions(orig, verb, spans)
    spans = _word_align(orig, spans)
    if KNOWN:
        spans = _peel_known(orig, verb, spans, KNOWN)
    spans = _fix_weak_anchor(orig, verb, spans)
    out = [
        {"start": sp["start"], "end": sp["end"], "raw": orig[sp["start"]: sp["end"]],
         "norm": verb[sp["vs"]: sp["ve"]]}
        for sp in spans
    ]
    out = _canon_deletions(orig, verb, out)
    return out


def _sent_break(toks, i, j):
    """gap toks[i:j] is '.' + space and the next token starts with an upper-case letter."""
    gap = "".join(toks[i:j])
    return gap.startswith(".") and gap[1:].isspace() and j < len(toks) and toks[j][:1].isupper()


LAT_ABBR = re.compile(r"^(i\.e\.|e\.g\.|etc\.?|vs\.?|et|al\.?|cf\.|viz\.|a\.k\.a\.)$", re.I)


def _peel_known(orig, verb, spans, known):
    """Split 'i.e. Netflix' / 'ДСНС А. М.' style merges when the edge token has a known
    stand-alone reading that matches the edge of norm exactly."""
    out = []
    for sp in spans:
        stack = [sp]
        while stack:
            cur = stack.pop()
            raw, norm = orig[cur["start"]:cur["end"]], verb[cur["vs"]:cur["ve"]]
            toks = list(re.finditer(r"\S+", raw))
            done = True
            if len(toks) >= 2 and norm:
                for side in ("first", "last"):
                    t = toks[0] if side == "first" else toks[-1]
                    tok = t.group(0)
                    if not (LAT_ABBR.match(tok) or tok[0] in "#@" or re.fullmatch(r"[А-ЩЬЮЯЄІЇҐ]{2,}", tok)
                            or "@" in tok or re.fullmatch(r"[a-z0-9.-]+\.(com|ua|org|net|io)", tok)):
                        continue
                    nb = (toks[1] if side == "first" else toks[-2]).group(0)
                    if re.fullmatch(r"[А-ЩЬЮЯЄІЇҐ]{1,2}", tok) and re.search(r"\d", nb):
                        continue  # car plate "ВС 5678 КА" / "4501 КК": one entity
                    if re.fullmatch(r"[ІХСМVXLCI]+", tok) and nb.lower().startswith("ст"):
                        continue  # Roman numeral in Cyrillic letters: "ХІХ ст." is one entity
                    rest = raw[t.end():].strip() if side == "first" else raw[:t.start()].strip()
                    if re.fullmatch(r"[а-щьюяєіїґ']+", rest):
                        continue  # a rewritten plain word belongs to the entity ("тегом #розпродаж")
                    for n in sorted(known.get(tok, ()), key=len, reverse=True):  # longest reading first
                        if side == "first" and norm.startswith(n + " ") and raw[t.end():t.end() + 1] == " ":
                            a = dict(start=cur["start"], end=cur["start"] + t.end(), vs=cur["vs"], ve=cur["vs"] + len(n))
                            b = dict(start=a["end"] + 1, end=cur["end"], vs=a["ve"] + 1, ve=cur["ve"])
                        elif side == "last" and norm.endswith(" " + n) and raw[t.start() - 1:t.start()] == " ":
                            b = dict(start=cur["start"] + t.start(), end=cur["end"], vs=cur["ve"] - len(n), ve=cur["ve"])
                            a = dict(start=cur["start"], end=b["start"] - 1, vs=cur["vs"], ve=b["vs"] - 1)
                        else:
                            continue
                        if any(not re.search(r"\w", orig[x["start"]:x["end"]]) and re.search(r"\w", verb[x["vs"]:x["ve"]])
                               for x in (a, b)):
                            continue  # "НБУ 😔" -> "Ен бе" + "у": a letterless remainder can't carry words
                        stack += [b, a]
                        done = False
                        break
                    if not done:
                        break
            if done:
                out.append(cur)
    out.sort(key=lambda x: x["start"])
    return out


def _peel_emoji(a, b, regions):
    """An emoji next to an entity is its own deletion, not part of the entity."""
    out = []
    for i1, i2, j1, j2 in regions:
        if j1 == j2:
            out.append([i1, i2, j1, j2])
            continue
        normtxt = "".join(b[j1:j2])
        pre = []
        while i1 < i2 and (EMOJI_RE.match(a[i1]) and a[i1] not in normtxt or (pre and a[i1].isspace())):
            pre.append(i1)
            i1 += 1
        post_end = i2
        while i2 > i1 and (EMOJI_RE.match(a[i2 - 1]) and a[i2 - 1] not in normtxt or (post_end != i2 and a[i2 - 1].isspace())):
            i2 -= 1
        while i2 < post_end and a[i2].isspace():
            i2 += 1
        if pre:
            out.append([pre[0], pre[-1] + 1, j1, j1])
        out.append([i1, i2, j1, j2])
        if i2 < post_end:
            out.append([i2, post_end, j2, j2])
    return out


def _fix_insertions(orig, verb, spans):
    """Spans with empty raw cannot be tagged: grow them over a neighbouring word."""
    res = []
    for sp in spans:
        if sp["start"] < sp["end"]:
            res.append(sp)
            continue
        s, vs = sp["start"], sp["vs"]
        e, ve = sp["end"], sp["ve"]
        # prefer absorbing the previous word (orig[:s] ends with it, verb[:vs] too)
        m = re.search(r"\S+\s*$", orig[:s])
        if m and verb[:vs].endswith(m.group(0)):
            k = len(m.group(0))
            res.append({"start": s - k, "end": e, "vs": vs - k, "ve": ve})
            continue
        m = re.match(r"\s*\S+", orig[e:])
        if m and verb[ve:].startswith(m.group(0)):
            k = len(m.group(0))
            res.append({"start": s, "end": e + k, "vs": vs, "ve": ve + k})
            continue
        res.append(sp)
    # merge overlaps / touching created by growth
    res.sort(key=lambda x: x["start"])
    out = []
    for sp in res:
        if out and sp["start"] <= out[-1]["end"] and sp["vs"] <= out[-1]["ve"]:
            p = out[-1]
            p["end"] = max(p["end"], sp["end"])
            p["ve"] = max(p["ve"], sp["ve"])
        else:
            out.append(dict(sp))
    return out


def _word_align(orig, spans):
    """Grow a span over word characters glued to it ("І" + deleted "." -> "І." -> "І")."""
    out = []
    for sp in spans:
        sp = dict(sp)
        raw = orig[sp["start"]: sp["end"]]
        if raw and all(c in (LEAD | TRAIL) - {"."} for c in raw):
            out.append(sp)  # a deleted quote/bracket stays its own span
            continue
        while raw and not raw[0].isspace() and sp["start"] > 0 and not orig[sp["start"] - 1].isspace() and orig[sp["start"] - 1] not in LEAD \
                and not (out and out[-1]["end"] == sp["start"]):
            sp["start"] -= 1
            sp["vs"] -= 1
        while raw and not raw[-1].isspace() and sp["end"] < len(orig) and not orig[sp["end"]].isspace() and orig[sp["end"]] not in TRAIL:
            sp["end"] += 1
            sp["ve"] += 1
        if out and sp["start"] < out[-1]["end"]:
            p = out[-1]
            p["end"], p["ve"] = max(p["end"], sp["end"]), max(p["ve"], sp["ve"])
        else:
            out.append(sp)
    return out


def _canon_deletions(orig, verb, spans):
    """Deletion spans: core + right whitespace, else left whitespace + core."""
    changed = False
    new = []
    for sp in spans:
        if sp["norm"] != "" or not sp["raw"].strip():
            new.append(sp)
            continue
        s, e = sp["start"], sp["end"]
        # core
        while s < e and orig[s].isspace():
            s += 1
        while e > s and orig[e - 1].isspace():
            e -= 1
        cands = []
        r = e
        while r < len(orig) and orig[r].isspace():
            r += 1
        if r > e:
            cands.append((s, r))
        l = s
        while l > 0 and orig[l - 1].isspace():
            l -= 1
        if l < s:
            cands.append((l, e))
        cands.append((sp["start"], sp["end"]))
        new.append({"_cands": cands, **sp})
        changed = True
    if not changed:
        return spans
    # try candidates greedily, keep the first that keeps the row exact
    final = [dict(sp) for sp in new]
    for idx, sp in enumerate(new):
        if "_cands" not in sp:
            continue
        for s, e in sp["_cands"]:
            trial = [dict(x) for x in final]
            trial[idx] = {"start": s, "end": e, "raw": orig[s:e], "norm": ""}
            clean = [{k: v for k, v in x.items() if k != "_cands"} for x in trial]
            if _non_overlapping(clean) and splice(orig, clean) == verb:
                final = trial
                break
    return [{k: v for k, v in x.items() if k != "_cands"} for x in final]


def _non_overlapping(spans):
    ss = sorted(spans, key=lambda x: x["start"])
    return all(ss[i]["end"] <= ss[i + 1]["start"] for i in range(len(ss) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset_v57.jsonl")
    ap.add_argument("--out", default="data/normalizer/spans_v57.jsonl")
    ap.add_argument("--bad", default="data/normalizer/spans_v57_failed.jsonl")
    args = ap.parse_args()
    # pass 1: stand-alone readings of single-token spans (for _peel_known)
    cnt = collections.defaultdict(collections.Counter)
    with open(args.src) as f:
        for line in f:
            r = json.loads(line)
            for sp in align(r["original"], r["verbalized"]):
                if sp["norm"] and " " not in sp["raw"].strip():
                    cnt[sp["raw"].strip()][sp["norm"]] += 1
    KNOWN.update({k: [n for n, c in v.most_common(5) if c >= 2] for k, v in cnt.items()})
    n = ok = 0
    nspans = collections.Counter()
    bad = []
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.src) as f, open(args.out, "w") as fo:
        for line_no, line in enumerate(f):
            r = json.loads(line)
            n += 1
            spans = align(r["original"], r["verbalized"])
            exact = splice(r["original"], spans) == r["verbalized"] and _non_overlapping(spans)
            if not exact or any(sp["start"] >= sp["end"] for sp in spans):
                bad.append({"line": line_no, **r, "spans": spans})
                continue
            ok += 1
            nspans[min(len(spans), 6)] += 1
            fo.write(json.dumps({"id": f"v57-{line_no}", "task_id": r["task_id"],
                                 "combo_names": r["combo_names"], "original": r["original"],
                                 "verbalized": r["verbalized"], "spans": spans},
                                ensure_ascii=False) + "\n")
    with open(args.bad, "w") as fb:
        for b in bad:
            fb.write(json.dumps(b, ensure_ascii=False) + "\n")
    print(f"rows {n}  exact {ok} ({100*ok/n:.3f}%)  failed {len(bad)}")
    print("spans/row:", dict(sorted(nspans.items())))


if __name__ == "__main__":
    sys.exit(main())
