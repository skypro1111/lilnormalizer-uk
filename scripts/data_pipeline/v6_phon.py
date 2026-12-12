"""v6 phonetic validator / normalizer for English -> Ukrainian transliterations (V6_BRIEF.md, Step A1).

A transliteration `uk` of a CMUdict word is accepted only if it can be ALIGNED, phoneme by phoneme, to
the word's ARPAbet string: every phoneme must be realised by one of the Ukrainian strings allowed for it
(`options()`), and nothing else may appear. That catches, on 100% of the lexicon:

  * a dropped syllable (`preprocessing` -> `препросінг`: the phonemes `S EH` have no realisation),
  * a spelled silent letter (`knight` -> `кнайт`, `wrong` -> `вронг`, `climb` -> `клаймб`, `typescript`
    -> `тайпескрипт`: there is no phoneme for the extra letters),
  * a wrong vowel class (`lie` -> `лі`: AY is only `ай`),
  * Latin letters, digits, any character outside the Ukrainian lowercase alphabet + ASCII apostrophe.

The brief's two checks are also implemented (`brief_syllable_flag`, `silent_letter_flags`) and reported,
but they are weaker: |uk vowels - ARPAbet vowels| > 1 does not flag `препросінг` (3 vs 4) and does flag
the correct `інтернешнл` (2 vs 5), so acceptance is decided by the alignment.

`normalize()` then rewrites an aligned transliteration into ONE deterministic orthography (the v57
majority, measured on 9,409 v57 single-word LATIN spans that are in CMUdict; see v6_style_guide.json):

  G -> ґ, HH -> г, TH -> с, DH -> з, W -> в, Z -> з, ZH -> ж, JH -> дж, NG -> нг (н before K/G),
  IH / IY -> і (ї after a vowel: `ґоуїнг`, `плеїнг`), no doubled consonant for one phoneme,
  й + vowel is written я/ю/є/ї after a vowel or word-initially, `'ю` after б п в м ф к ґ г х ж ч ш,
  `ью` after д т н с з ц, `лю` after л, `рю` after р.

Vowel quality that depends on the spelling (AE а/е, OW оу/о, the vowel of an unstressed AH/ER) is the
transliterator's choice inside the allowed set and is kept as written.
"""
from __future__ import annotations

import functools
import re

VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
UK_VOWELS = "аеєиіїоуюя"
UK_OK = re.compile(r"[а-щьюяєіїґ']+")
_IOT = {"я": "йа", "ю": "йу", "є": "йе", "ї": "йі"}
LABIAL_VELAR = set("бпвмфкґгхжчш")
DENTAL = set("дтнсзц")


def parse(arpabet: str) -> list[tuple[str, str]]:
    """'P R IY0' -> [('P',''), ('R',''), ('IY','0')]"""
    out = []
    for p in arpabet.split():
        m = re.fullmatch(r"([A-Z]+)(\d?)", p)
        assert m, arpabet
        out.append((m.group(1), m.group(2)))
    return out


def canon(uk: str) -> str:
    """lowercase, iotated vowels decomposed (ю -> йу), apostrophe and soft sign removed."""
    s = uk.lower()
    s = "".join(_IOT.get(ch, ch) for ch in s)
    return s.replace("'", "").replace("ь", "")


def _cons(*xs: str) -> tuple[str, ...]:
    out = []
    for x in xs:
        out.append(x)
        if len(x) == 1:
            out.append(x + x)  # a doubled letter for one phoneme is accepted (and collapsed by normalize)
    return tuple(out)


_C = {
    "B": _cons("б"), "CH": _cons("ч") + ("тч",), "D": _cons("д"), "DH": _cons("з", "д"), "F": _cons("ф"),
    "G": _cons("ґ", "г"), "HH": _cons("г", "х"), "JH": ("дж",), "K": _cons("к"), "L": _cons("л"),
    "M": _cons("м"), "N": _cons("н"), "P": _cons("п"), "R": _cons("р"), "S": _cons("с", "ц"),
    "SH": _cons("ш"), "T": _cons("т"), "TH": _cons("с", "т"), "V": _cons("в"), "W": ("в", "у"),
    "Y": ("й", "і"), "Z": _cons("з", "с"), "ZH": ("ж", "ш"),
}


def options(ph: list[tuple[str, str]], i: int) -> tuple[str, ...]:
    """Canonical Ukrainian strings allowed for phoneme i in its context."""
    p, st = ph[i]
    prev = ph[i - 1][0] if i > 0 else ""
    nxt = ph[i + 1][0] if i + 1 < len(ph) else ""
    if p in _C:
        o = _C[p]
        if p == "G" and nxt == "Z":
            o += ("к",)                       # exam -> екзам
        return o
    if p == "NG":
        return ("н",) if nxt in ("K", "G") else ("нг", "нґ", "н") if nxt == "" or nxt not in VOWELS else ("нг", "нґ")
    if p == "AA":
        return ("а", "о")
    if p == "AE":
        return ("е", "а")
    if p == "AH":
        if st == "0":
            o = ("а", "е", "о", "у", "і", "и")
            if prev and prev not in VOWELS and nxt in ("L", "N", "M"):
                o += ("",)                    # syllabic: кондишн, тейбл, ризм
            return o
        return ("а", "о", "у")
    if p == "AO":
        return ("о", "а", "ау")
    if p == "AW":
        return ("ау", "ав")
    if p == "AY":
        return ("ай", "айе") if nxt == "R" else ("ай",)   # hiring -> гаєрінг
    if p == "EH":
        if nxt == "R":
            return ("е", "еа", "ей", "а")
        return ("е", "і") if st == "0" and i == 0 else ("е",)   # en- -> ін-
    if p == "ER":
        o = ("ер", "ор", "ар", "ур", "ір", "ир", "йор")
        return o + ("р",) if st == "0" else o
    if p == "EY":
        return ("ей",)
    if p == "IH":
        o = ("і", "и", "іе", "е") if nxt == "R" else ("і", "и", "е", "а") if st == "0" else ("і", "и")
        return o + ("йі",) if prev in VOWELS else o        # doing -> дуїнг, going -> ґоуїнг
    if p == "IY":
        o = ("і", "и", "ій", "ий") if nxt in VOWELS else ("і", "и")
        if st == "0" and prev not in VOWELS and nxt != "":
            o += ("е",)                                    # pre-/re-/de- -> пре/ре/де
        return o + ("йі",) if prev in VOWELS else o
    if p == "OW":
        return ("оу", "о")
    if p == "OY":
        return ("ой",)
    if p == "UH":
        return ("у", "йу")
    if p == "UW":
        return ("у", "йу")
    raise ValueError(p)


def align(arpabet: str, uk: str) -> list[str] | None:
    """Realisation of every phoneme (canonical strings), or None when `uk` cannot be derived."""
    ph = parse(arpabet)
    s = canon(uk)
    n = len(ph)

    @functools.lru_cache(maxsize=None)
    def go(i: int, j: int):
        if i == n:
            return () if j == len(s) else None
        if ph[i][0] == "T" and i + 1 < n and ph[i + 1][0] == "S" and s.startswith("ц", j):
            r = go(i + 2, j + 1)              # T S -> ц (pizza)
            if r is not None:
                return ("ц", "") + r
        for o in options(ph, i):
            if s.startswith(o, j):
                r = go(i + 1, j + len(o))
                if r is not None:
                    return (o,) + r
        return None

    r = go(0, 0)
    return list(r) if r is not None else None


def expected_vowels(arpabet: str) -> tuple[int, int]:
    """(min, max) number of Ukrainian vowel letters a faithful transliteration can have."""
    ph = parse(arpabet)
    lo = hi = 0
    for i, (p, _) in enumerate(ph):
        if p not in VOWELS:
            continue
        opts = [sum(ch in UK_VOWELS for ch in o) for o in options(ph, i)]
        lo += min(opts)
        hi += max(opts)
    return lo, hi


def brief_syllable_flag(arpabet: str, uk: str) -> bool:
    """V6_BRIEF §A1 rule: |uk vowels - ARPAbet vowel phonemes| > 1."""
    a = sum(p in VOWELS for p, _ in parse(arpabet))
    u = sum(ch in UK_VOWELS for ch in uk.lower())
    return abs(u - a) > 1


def silent_letter_flags(word: str, arpabet: str, uk: str) -> list[str]:
    """V6_BRIEF §A1 regex checks (each is implied by a failed alignment; kept for the report)."""
    ph = [p for p, _ in parse(arpabet)]
    u = uk.lower()
    out = []
    if word.startswith("kn") and ph[:1] == ["N"] and u.startswith("кн"):
        out.append("kn->кн")
    if word.startswith("wr") and ph[:1] == ["R"] and u.startswith("вр"):
        out.append("wr->вр")
    if word.startswith("gn") and ph[:1] == ["N"] and u.startswith(("гн", "ґн")):
        out.append("gn->гн")
    if word.startswith("ps") and ph[:1] == ["S"] and u.startswith("пс"):
        out.append("ps->пс")
    if word.endswith("mb") and ph[-1:] == ["M"] and u.endswith("мб"):
        out.append("mb->мб")
    if word.endswith("mn") and ph[-1:] == ["M"] and u.endswith("мн"):
        out.append("mn->мн")
    if "gh" in word and "гх" in u:
        out.append("gh->гх")
    if word.endswith("ture") and ph[-2:] == ["CH", "ER"] and u.endswith(("чур", "тур", "тюр")):
        out.append("ture->чур/тур")
    if "tion" in word and "SH" in ph and re.search(r"ц[іи]о?н|тіон", u):
        out.append("tion->ціон")
    return out


def check(word: str, arpabet: str, uk: str) -> list[str]:
    """All reasons to reject (empty list = accepted)."""
    if not uk or not UK_OK.fullmatch(uk):
        return ["charset"]
    if uk != uk.strip("'") or "''" in uk:
        return ["apostrophe"]
    out = []
    if align(arpabet, uk) is None:
        out.append("align")
    out += silent_letter_flags(word, arpabet, uk)
    return out


def _compose(seq: list[str]) -> str:
    """Canonical string -> orthography (iotated vowels, apostrophe / soft sign)."""
    s = "".join(seq)
    out = []
    i = 0
    while i < len(s):
        ch = s[i]
        prev = out[-1][-1] if out else ""
        if ch == "й" and i + 1 < len(s) and s[i + 1] in "ауеі":
            v = {"а": "я", "у": "ю", "е": "є", "і": "ї"}[s[i + 1]]
            if prev == "" or prev in UK_VOWELS:
                out.append(v)
            elif prev in LABIAL_VELAR:
                out.append("'" + v)
            elif prev in DENTAL:
                out.append("ь" + v if v != "ї" else "ї")
            else:                              # л, р, й
                out.append(v)
            i += 2
            continue
        if ch == "й" and i + 1 < len(s) and s[i + 1] == "о" and prev in DENTAL | {"л"}:
            out.append("ьйо")
            i += 2
            continue
        if ch == "і" and prev and prev in UK_VOWELS:
            out.append("ї")                    # ґоуїнг, плеїнг, дуїнг
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


_FIX = {"G": "ґ", "HH": "г", "DH": "з", "TH": "с", "W": "в", "Z": "з", "ZH": "ж", "JH": "дж", "CH": "ч"}


# Spelling-dependent v57 majorities for unstressed vowels in suffixes (counts over the v57 Latin lexicon):
# -ity іті 92:4, -ities ітіз 25:0, -ible ібл 18:2, -ify іфай 11:0, -ous ес 30:10, -ness нес 18:0, -less лес 21:0,
# -ted/-ded ед 230:24, -ses/-ces/-xes/-ches/-shes/-ges/-zes із 116:45, consonant + -ling without a vowel 8:0.
# (word regex, phoneme tail, index of the vowel in the tail, the letter it gets)
_SUFFIX = [
    (r"ity$", "AH T IY", 0, "і"), (r"ities$", "AH T IY Z", 0, "і"),
    (r"ible$", "AH B AH L", 0, "і"), (r"ibles$", "AH B AH L Z", 0, "і"), (r"ibly$", "AH B L IY", 0, "і"),
    (r"i[zs]ation$", "AH Z EY SH AH N", 0, "і"), (r"i[zs]ations$", "AH Z EY SH AH N Z", 0, "і"),
    (r"ify$", "AH F AY", 0, "і"), (r"ified$", "AH F AY D", 0, "і"), (r"ifies$", "AH F AY Z", 0, "і"),
    (r"ifying$", "AH F AY IH NG", 0, "і"),
    (r"ous$", "AH S", 0, "е"), (r"ously$", "AH S L IY", 0, "е"),
    (r"ness$", "N AH S", 1, "е"), (r"less$", "L AH S", 1, "е"),
    (r"[td]ed$", "T AH D", 1, "е"), (r"[td]ed$", "D AH D", 1, "е"),
    (r"[td]ed$", "T IH D", 1, "е"), (r"[td]ed$", "D IH D", 1, "е"),
    (r"(s|c|x|ch|sh|g|z)es$", "AH Z", 0, "і"), (r"(s|c|x|ch|sh|g|z)es$", "IH Z", 0, "і"),
    (r"[bdgkptfz]ling$", "AH L IH NG", 0, ""),
]


def _suffix_fix(word: str, ph: list[tuple[str, str]], al: list[str]) -> dict[int, str]:
    out = {}
    names = [p for p, _ in ph]
    for pat, tail, k, new in _SUFFIX:
        t = tail.split()
        if len(t) > len(names) or names[-len(t):] != t or not re.search(pat, word):
            continue
        i = len(names) - len(t) + k
        if ph[i][1] == "0" and al[i] in ("а", "е", "и", "і", "о", "у", "ю"):
            if new == "" and not (i > 0 and names[i - 1] not in VOWELS):
                continue
            out[i] = new
    # un- (AH + N spelled un-) is `ан` (v57 67:0 against `ун`); super- is `супер` (v57 8:0)
    if re.match(r"un[^i]", word) and names[:2] == ["AH", "N"] and al[0] == "у":
        out[0] = "а"
    # sub- (S + AH + B spelled sub-) is `саб` (v57 25:0)
    if word.startswith("sub") and names[:3] == ["S", "AH", "B"] and al[1] == "у":
        out[1] = "а"
    return out


def normalize(arpabet: str, uk: str, word: str = "") -> str | None:
    """Deterministic v6 orthography of an aligned transliteration (None when it does not align).

    With `word` (the English spelling) three spelling-dependent v57 majorities are also fixed:
    word-initial unstressed IH spelled e- is `е` (exist -> еґзіст; v57 92:58), SH/ZH + AH0 + N has no vowel
    (-tion/-sion/-cian -> шн/жн; v57 214:5), and a final unstressed ER spelled -or / -ar is `ор` / `ар`."""
    al = align(arpabet, uk)
    if al is None:
        return None
    ph = parse(arpabet)
    seq = []
    tail = re.sub(r"(s|ed|es)$", "", word)
    sfx = _suffix_fix(word, ph, al) if word else {}
    for i, ((p, st), r) in enumerate(zip(ph, al)):
        if i in sfx:
            seq.append(sfx[i])
            continue
        nxt = ph[i + 1][0] if i + 1 < len(ph) else ""
        prev = ph[i - 1][0] if i > 0 else ""
        if p == "IH" and st == "0" and i == 0 and word[:1] == "e" and r in ("і", "и"):
            seq.append("е")
            continue
        if p == "AH" and st == "0" and prev in ("SH", "ZH") and nxt == "N" and r != "":
            seq.append("")
            continue
        if p == "ER" and st == "0" and word and all(q[0] in ("Z", "D", "S") for q in ph[i + 1:]) \
                and r in ("ер", "ор", "ар"):
            seq.append("ор" if tail.endswith("or") else "ар" if tail.endswith("ar") else r)
            continue
        if p in _FIX and r != "":
            if p == "G" and r == "к":
                pass                            # екзам keeps к
            elif p == "W" and r == "у":
                r = "в"
            else:
                r = _FIX[p]
        elif p == "NG":
            r = "н" if nxt in ("K", "G") else "нг"
        elif p in ("IH", "IY"):
            r = r.replace("и", "і")
        elif p == "ER":
            r = r.replace("ир", "ір")
        elif p == "AH" and r == "и":
            r = "і"
        elif p not in VOWELS and len(r) == 2 and r[0] == r[1]:
            r = r[0]
        seq.append(r)
    out = _compose(seq)
    if word.startswith("super") and out.startswith("сьюпер"):
        out = "супер" + out[6:]
    return out


if __name__ == "__main__":
    for w, a, u in [("preprocessing", "P R IY0 P R AA1 S EH0 S IH0 NG", "препросінг"),
                    ("preprocessing", "P R IY0 P R AA1 S EH0 S IH0 NG", "препроцесінг"),
                    ("typescript", "T AY1 P S K R IH2 P T", "тайпескрипт"),
                    ("typescript", "T AY1 P S K R IH2 P T", "тайпскрипт"),
                    ("lie", "L AY1", "лі"), ("doing", "D UW1 IH0 NG", "доїнг"), ("doing", "D UW1 IH0 NG", "дуїнг"),
                    ("knight", "N AY1 T", "кнайт"), ("going", "G OW1 IH0 NG", "гоуінг"),
                    ("human", "HH Y UW1 M AH0 N", "хьюман"), ("value", "V AE1 L Y UW0", "вел'ю"),
                    ("hire", "HH AY1 ER0", "хаєр"), ("international", "IH2 N T ER0 N AE1 SH AH0 N AH0 L", "інтернешнл")]:
        print(w, u, check(w, a, u), normalize(a, u), expected_vowels(a), brief_syllable_flag(a, u))
