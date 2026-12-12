#!/usr/bin/env python3
"""Phase 1.2 — per-span semiotic class, reading_mode and Part 2 morphology.

Run with the normalizer venv (pymorphy3 + Ukrainian dicts):
    normalizer/.venv/bin/python scripts/label_spans.py

Input : data/normalizer/spans_v57.jsonl (extract_spans.py)
Output: data/normalizer/labeled_v57.jsonl — every span gets
    semiotic_class, reading_mode, case, gender, number, animacy,
    morph_alts   : {attr: [candidates]} where the rules could not pick one
    provenance   : {"class": "rule|combo|llm|gold", "morph": "morph|context|na|ambiguous|llm|gold"}
    class_conf   : "high" | "low"  (low = sent to the LLM residue)

Offline only: none of this runs at inference.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from social_case import apply_social_case  # noqa: E402
from taxonomy_map import combo_prior  # noqa: E402

import pymorphy3  # noqa: E402

M = pymorphy3.MorphAnalyzer(lang="uk")

LAT = re.compile(r"[A-Za-z]")
DIG = re.compile(r"\d")
CYR = re.compile(r"[А-ЩЬЮЯЄІЇҐа-щьюяєіїґ]")
EMOJI = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF]|[:;]-?[)(DPp]")
ROMAN = re.compile(r"^[IVXLCDMІХ]+$")
MONTHS = ("січ", "лют", "берез", "квіт", "трав", "черв", "лип", "серп", "верес", "жовт", "листопад", "груд")
CURRENCY = re.compile(r"[$€£₴¥₽]|грн|коп\b|USD|EUR|UAH|GBP|PLN|zł|злот|долар|євро|фунт|центів|\bct\b")
UNITS = re.compile(
    r"(?<![A-Za-zА-Яа-яіїєґ])(кг|г|мг|т|м|см|мм|км|л|мл|га|Вт|кВт|МВт|В|А|мА|Гц|кГц|МГц|ГГц|Па|кПа|Дж|ккал|"
    r"Б|КБ|МБ|ГБ|ТБ|Кб|Мб|Гб|біт|байт|Mbps|GB|MB|TB|kB|°|℃|ºC|°C|°F|K|км/год|м/с|об/хв|сек|хв|год|"
    r"мкм|нм|дюйм|фут|ft|in|mAh|мАг|W|V|Hz|px|dpi|fps)(?![A-Za-zА-Яа-яіїєґ])|[²³°′″]")
LETTER_NAMES = {"а", "бе", "ве", "ге", "ґе", "де", "е", "є", "же", "зе", "и", "і", "ї", "йот", "ка", "ел",
                "ем", "ен", "о", "пе", "ер", "ес", "те", "у", "еф", "ха", "це", "че", "ша", "ща", "ю", "я",
                "ей", "бі", "сі", "ді", "і", "еф", "джі", "ейч", "ай", "джей", "кей", "пі", "к'ю", "кью",
                "ар", "ті", "ю", "ві", "дабл", "ю", "екс", "ікс", "вай", "ігрек", "зед", "зет", "ен", "ем",
                "кю", "ейч", "ес", "еф", "ель", "ер", "дабл-ю", "ве", "і", "й", "ь", "ґе", "пі", "кей"}
COLLECTIVE = re.compile(r"\b(двоє|троє|четверо|п'ятеро|шестеро|семеро|восьмеро|дев'ятеро|десятеро|"
                        r"обоє|обидва|обидві|двох|трьох)\b")
COLLECTIVE_STRICT = re.compile(r"\b(двоє|троє|четверо|п'ятеро|шестеро|семеро|восьмеро|дев'ятеро|десятеро|"
                               r"одинадцятеро|дванадцятеро|п'ятнадцятеро|двадцятеро|тридцятеро|обоє)\b")
COLLOQ_TIME = re.compile(r"\b(ранку|вечора|ночі|дня|пополудні|опівночі|опівдні|за \S+ |пів(?:на)?|"
                         r"половина|чверть|без)\b")
SPELL_PUNCT = re.compile(r"\b(крапка|слеш|ет|дефіс|нижнє підкреслення|двокрапка|хештег|хештегом)\b")

PYM_CASE = {"nomn": "NOM", "gent": "GEN", "datv": "DAT", "accs": "ACC", "ablt": "INS", "loct": "LOC",
            "voct": "VOC"}
PYM_GENDER = {"masc": "MASC", "femn": "FEM", "neut": "NEUT"}


# ----------------------------------------------------------------- class
def has_d_early(r):
    return bool(DIG.search(r))


def classify(raw: str, norm: str, orig: str, s: int, e: int, priors: list[tuple[str, str]]):
    """Return (class, reading_mode, confidence)."""
    r = raw.strip()
    after = orig[e:e + 24].lstrip().lower()
    before = orig[max(0, s - 24):s].rstrip().lower()
    nl = norm.lower()
    prior_cls = {p[0] for p in priors}
    if norm == "" or norm.strip(" ,.;:!?—-") == "":
        if EMOJI.search(r):
            return "EMOJI", "DROP_DELETE", "high"
        return "PUNCT", "DROP_DELETE", "high"
    if EMOJI.search(r) and not DIG.search(r) and not LAT.search(r) and not CYR.search(r):
        return "EMOJI", "DROP_DELETE", "high"
    if re.search(r"\S+@\S+\.\w", r):
        return "EMAIL", "TRANSLIT_EN", "high"
    if r.startswith("@") and LAT.search(r):
        return "MENTION", "TRANSLIT_EN", "high"
    if r.startswith("#") and len(r) > 1 and not DIG.match(r[1:].lstrip()):
        return "HASHTAG", "TRANSLIT_EN" if LAT.search(r) else "DEFAULT", "high"
    if re.search(r"https?://|www\.|^[\w.-]+\.(com|ua|org|net|io|info|gov|edu|dev|me|app|ai|co|biz|tv|eu|uk|de|pl)(/|\b)", r, re.I) \
            or re.search(r"[/\\]\w+[/\\.]\w|^[A-Z]:\\|^~/|\.\w{2,4}$", r) and re.search(r"[/\\]", r):
        return "URL", "TRANSLIT_EN", "high"
    has_d, has_l, has_c = bool(DIG.search(r)), bool(LAT.search(r)), bool(CYR.search(r))
    letters_only = re.sub(r"[^A-Za-zА-ЩЬЮЯЄІЇҐа-щьюяєіїґ]", "", r)
    # telephone / digit strings
    digits = re.sub(r"\D", "", r)
    if re.match(r"^\+?\d[\d\s()\-]{7,}\d$", r) and not re.search(r"[,.]\d", r):
        if r.startswith("+") or r.startswith("0") and len(digits) in (10, 11, 12) or "телефон" in " ".join(
                p for p in prior_cls).lower() or "TELEPHONE" in prior_cls:
            if len(digits) != 16:
                return "TELEPHONE", "DIGIT_BY_DIGIT", "high"
        if len(digits) >= 12 and re.search(r"\d{4}\s\d{4}", r):
            return "DIGITS", "DIGIT_BY_DIGIT", "high"
    if re.match(r"^(IBAN\s*)?UA\d{2}[\d\s]+$", r):
        return "DIGITS", "DIGIT_BY_DIGIT", "high"
    # time
    if re.search(r"\b\d{1,2}:\d{2}\b", r) and not re.search(r"\d:\d{2}:\d", r):
        hh = [int(x) for x in re.findall(r"\b(\d{1,2}):\d{2}\b", r)]
        mins = re.findall(r"\b\d{1,2}:(\d{2})\b", r)
        score_ctx = re.search(r"рахун|рахунком|масштаб|пропорц|співвіднош|перемог|програ|матч|рахунок", before + " " + after)
        if not score_ctx and all(h <= 24 for h in hh) and all(int(m) < 60 for m in mins) and "SCORE" not in prior_cls \
                or (not score_ctx and re.search(r"годин|хвилин|ранку|вечора|ночі|о |об |до |з ", nl)):
            mode = "TIME_12H_COLLOQ" if COLLOQ_TIME.search(nl) else "TIME_24H"
            return "TIME", mode, "high" if "TIME" in prior_cls or not prior_cls - {"PLAIN"} else "low"
        return "SCORE", "SCORE_RATIO", "high"
    if re.match(r"^\d{1,2}[./]\d{1,2}[./]\d{2,4}( р\.?)?$", r) or re.match(r"^\d{4}-\d{2}-\d{2}$", r):
        return "DATE", "ORDINAL", "high"
    if re.match(r"^(\d{2}|\d{4})[-–]?(х|ті|тих|ых|ії)$", r):
        return "DATE", "ORDINAL", "high"  # 90-х, 1990-х
    if re.match(r"^\d{1,2}\.\d{2}$", r) and re.search(r"(ого|ому|е|ий|ім)\b", nl) and _is_ordinal_norm(norm.split()[0] if norm.split() else norm):
        return "DATE", "ORDINAL", "high"  # 31.12
    if re.match(r"^\d+[-–][а-яіїєґ’']+$", r):
        return ("DATE" if re.match(r"^(рік|року|році|роком|роках|роки|рр)", after) else "ORDINAL"), "ORDINAL", "high"
    if has_d_early(r) and re.search(r"°|º|℃|℉", r):
        return "MEASURE", _num_mode(norm), "high"
    # roman
    rr = re.sub(r"\s*(ст\.?|століття|стор\.?)$", "", r).strip(".")
    if ROMAN.match(rr) and len(rr) >= 1 and (len(rr) > 1 or "ROMAN" in prior_cls or re.match(r"(ст|століт|з'їзд|том|розділ)", after)):
        if (re.search(r"[A-Z]", rr) or "ROMAN" in prior_cls) and not _is_letter_spell(norm):
            return "ROMAN", "ORDINAL" if _is_ordinal_norm(norm) else "CARDINAL", "high"
    if re.match(r"^[IVXLCDM]+\s*[-–—]\s*[IVXLCDM]+", r):
        return "ROMAN", "ORDINAL", "high"
    if "%" in r or "‰" in r:
        return "PERCENT", _num_mode(norm), "high"
    if has_d and CURRENCY.search(r) or re.search(r"^[$€£₴]", r):
        return "MONEY", _num_mode(norm), "high"
    if has_d and re.search(r"[=+×*÷√∑∫²³]|\d\s*[-−–]\s*\d.*=|^[-−]\d|\d\s/\s\d|[a-z]\s*[=+]", r) \
            and not UNITS.search(r.replace("²", "").replace("³", "")) or re.search(r"^[√∑]|=", r):
        return "MATH", "SYMBOL_VERBAL", "high"
    if re.search(r"×|\d\s*x\s*\d", r):
        return "MEASURE", "CARDINAL", "high"
    if has_d and re.search(r"°|º|′|″|\d\s*[NSEWПнСЗСд]\b|пн\.\s*ш|сх\.\s*д", r):
        return "MEASURE", _num_mode(norm), "high"
    if has_d and (has_l or re.search(r"[A-ZА-ЯІЇЄҐ]{1,3}[-\s]?\d|\d[-\s]?[A-ZА-ЯІЇЄҐ]{1,3}\b", r)) and not UNITS.search(r):
        if re.match(r"^[A-ZА-ЯІЇЄҐ]{2}\s?\d{4}\s?[A-ZА-ЯІЇЄҐ]{2}$", r):
            return "DIGITS", "LETTER_BY_LETTER", "high"
        if has_l and re.match(r"^[A-Za-z][a-z]+\s+\d+$", r):
            return "LATIN", "TRANSLIT_EN", "high"
        return "CODE", "DEFAULT", "high"
    if has_d and re.match(r"^(№|#|п\.|ст\.|ч\.|розд\.|стор\.|с\.|рис\.|табл\.|буд\.|кв\.|вул\.)", r):
        return "SYMBOL" if r[0] in "№#" else "ABBR", _num_mode(norm), "high"
    if has_d and re.match(r"^v?\d+(\.\d+){2,}$|^v\d", r):
        return "CODE", "DEFAULT", "high"
    if has_d and re.match(r"^\d+\.\d+$", r) and re.search(r"крапка", nl):
        return ("CODE" if "CODE" in prior_cls or not prior_cls - {"PLAIN"} else "DECIMAL"), "DEFAULT", "high"
    if re.match(r"^[-−+]?\d[\d\s,.\u00a0]*\s?[А-Яа-яіїєґІЇЄҐA-Za-zΩµ°/²³]{1,6}(/[А-Яа-яA-Za-z]{1,4})?[²³]?$", r) \
            and not re.search(r"\b(тис|млн|млрд|трлн)\b", r) and not LAT.search(r[:1]):
        return "MEASURE", _num_mode(norm), "high"
    if has_d and UNITS.search(r):
        if re.search(r"\d\s*[-–—]\s*\d", r) and re.search(r"\bвід\b|\bдо\b", nl):
            return "MEASURE", "CARDINAL", "high"
        return "MEASURE", _num_mode(norm), "high"
    if has_d and re.search(r"\b(тис|млн|млрд|трлн)\b", r):
        return "CARDINAL", _num_mode(norm), "high"
    if re.match(r"^\d+\s?[-–—]\s?\d+$", r) or re.match(r"^\d+\s?[-–—]\s?\d+[-\w]*$", r) and re.search(r"\bвід\b|\bдо\b|-", nl):
        if re.match(r"^(19|20)\d\d\s?[-–—]\s?((19|20)?\d\d)$", r) and re.search(r"(ого|ий|их|ому|ім|і)\b", nl):
            return "DATE", "ORDINAL", "high"
        return "RANGE", _num_mode(norm), "high"
    if re.match(r"^\d+\s?\d*/\d+$", r) or re.match(r"^\d+\s\d+/\d+$", r) or r in "½¼¾⅓⅔⅛":
        return "FRACTION", "CARDINAL", "high"
    if re.match(r"^\d+,\d+$", r) or re.match(r"^\d+\.\d+$", r):
        return "DECIMAL", "CARDINAL", "high"
    if re.match(r"^\d+[-–]?[а-яіїєґ’']+$", r):
        return "ORDINAL", "ORDINAL", "high"
    if re.match(r"^[\d\s\u00a0,]+$", r) and has_d:
        if "," in r and re.search(r"\d,\s", r):
            return "CARDINAL", _num_mode(norm), "high"  # list of numbers
        if (after.startswith(MONTHS) or re.match(r"^(р\.|рік|року|році|роках|роки|років|роком)\b", after)) and _is_ordinal_norm(norm) or re.match(r"^\d{4}$", digits) and re.search(r"тисяч\S* \S+(ого|ому|ий|им|ім|ій)\b|двохтисячн", nl) and _is_ordinal_norm(norm):
            return "DATE", "ORDINAL" if _is_ordinal_norm(norm) else "CARDINAL", "high"
        if len(digits) >= 4 and not _numeral_reading(int(digits), norm) and \
                len(norm.split()) >= len(digits) / 2 - 0.5:
            return "DIGITS", "DIGIT_BY_DIGIT", "high"  # pairs / groups: 8899 -> вісімдесят вісім дев'яносто дев'ять
        if _digitwise(norm) and len(digits) >= 4:
            return "DIGITS", "DIGIT_BY_DIGIT", "high"
        if re.match(r"^\d{1,2}$", r) and re.match(r"^(ранку|вечора|ночі|дня|пополудні|години|годині|год\b)", after):
            return "TIME", "TIME_12H_COLLOQ" if not after.startswith("год") else "TIME_24H", "high"
        if re.match(r"^\d{1,2}$", r) and re.search(r"(?:^|\s)(о|об)$", before) and _is_ordinal_norm(norm):
            return "TIME", "TIME_24H", "high"
        if re.match(r"^(1[0-9]|20)\d\d$", digits) and _is_ordinal_norm(norm):
            return "DATE", "ORDINAL", "high"
        if _is_ordinal_norm(norm):
            return "ORDINAL", "ORDINAL", "high"
        return "CARDINAL", _num_mode(norm), "high"
    if re.match(r"^\d+:\d+$", r):
        return "SCORE", "SCORE_RATIO", "high"
    if has_d and re.match(r"^[§©®№]", r) or re.match(r"^(Див\.|див\.)\s*§", r):
        return "SYMBOL", _num_mode(norm), "high"
    if has_d and re.match(r"^\d{4}\s?[-–—]\s?\d{2,4}\s+(р|рок|рік|роц|рр)", r):
        return "DATE", "ORDINAL", "high"
    if has_d and re.match(r"^\d+\s?[-–—]\s?\d+", r):
        return "RANGE", _num_mode(norm), "high"
    if has_d and re.match(r"^[~≈±]?\d[\d\s\u00a0]*\s+[а-щьюяєіїґ']+$", r):
        return "CARDINAL", _num_mode(norm), "high"  # number + agreeing noun rewritten
    if has_d and re.match(r"^[~≈]\s?\d", r):
        return "CARDINAL", _num_mode(norm), "high"
    if has_d and _is_elongation(r, norm):
        return "ELONGATION", "AS_WORD", "low"
    if has_d:
        return "CARDINAL", _num_mode(norm), "low"
    # no digits -----------------------------------------------------------
    if re.fullmatch(r"[&§©®™±~№/*#<>|\\^+=%]+", r) or r in ("&", "/"):
        return "SYMBOL", "SYMBOL_VERBAL", "high"
    if "/" in r and has_c and not has_l:
        return "SYMBOL", "SYMBOL_VERBAL", "high"
    if re.fullmatch(r"[«»„“”\"'’()\[\]—–\-]+", r) or set(r) <= set("'’ʼ`«»„“”\"") or re.fullmatch(r"\W+", r):
        return "PUNCT", "DROP_DELETE" if not norm.strip() else "SYMBOL_VERBAL", "high"
    if has_l and not has_c:
        toks = r.split()
        lw = re.sub(r"[^A-Za-z]", "", r)
        if len(lw) == 1:
            return "LETTER", "LETTER_BY_LETTER", "high"
        if re.fullmatch(r"([A-Za-z]\.){1,3}([A-Za-z]\.?)?|[a-z]\.[a-z]\.?|etc\.?|vs\.?|al\.?|et al\.?", r):
            return "ABBR", "AS_WORD" if not _is_letter_spell(norm) else "LETTER_BY_LETTER", "high"
        if re.fullmatch(r"[A-Z]{2,6}s?", r) and _is_letter_spell(norm):
            return "ABBR", "LETTER_BY_LETTER", "high"
        if any(p[1] == "TRANSLIT_UK" for p in priors):
            return "LATIN", "TRANSLIT_UK", "high"
        return "LATIN", "TRANSLIT_EN", "high"
    if has_l and has_c:
        return "LATIN", "TRANSLIT_EN", "low"
    if has_c:
        core = letters_only
        if re.fullmatch(r"([А-ЩЬЮЯЄІЇҐ]\.\s?){1,3}", r + ("" if r.endswith(".") else ".")) and len(core) <= 3 and "." in r:
            return "ABBR", "DEFAULT", "high"  # initials
        if _is_elongation(r, norm):
            return "ELONGATION", "AS_WORD", "high"
        if re.fullmatch(r"[А-ЩЬЮЯЄІЇҐ]", core):
            return "LETTER", "LETTER_BY_LETTER", "high"
        if re.fullmatch(r"[А-ЩЬЮЯЄІЇҐ]{2,}[а-яіїєґ]{0,3}", core):
            if _is_letter_spell(norm):
                return "ABBR", "LETTER_BY_LETTER", "high"
            return "ABBR", "AS_WORD", "high"
        if "." in r or len(core) <= 4:
            return "ABBR", "DEFAULT", "high"
        if r.lower() == norm.lower():
            return "PUNCT", "DEFAULT", "high"  # case change only
        if re.sub(r"[’ʼ`]", "'", r) == norm or r.replace("—", "-").replace("–", "-") == norm:
            return "PUNCT", "DEFAULT", "high"
        if "-" in r or "—" in r or "–" in r:
            return "PUNCT", "SYMBOL_VERBAL", "low"
        return "ABBR", "DEFAULT", "low"
    if re.search(r"[−–—-]", r):
        return "MATH", "SYMBOL_VERBAL", "low"
    return "SYMBOL", "SYMBOL_VERBAL", "low"


from uk_numerals import CASES as _UC, cardinal as _card, ordinal as _ord  # noqa: E402


def _numeral_reading(n: int, norm: str) -> bool:
    if n >= 10 ** 15:
        return False
    nl = norm.lower()
    for c in _UC:
        for g in ("MASC", "FEM", "NEUT"):
            for a in (False, True):
                if _card(n, c, g, a) == nl:
                    return True
                try:
                    if _ord(n, c, g, a) == nl:
                        return True
                except ValueError:
                    pass
    return bool(re.search(r"тисячн|мільйонн|ьом|ома|еро|ьох|ох\b", nl))


DIGIT_NAMES = {"нуль", "один", "одна", "два", "дві", "три", "чотири", "п'ять", "шість", "сім", "вісім", "дев'ять"}


def _digitwise(norm: str) -> bool:
    ws = re.split(r"[\s,]+", norm.lower().strip())
    ws = [w for w in ws if w]
    return len(ws) >= 4 and sum(w in DIGIT_NAMES for w in ws) / len(ws) >= 0.9


def _is_letter_spell(norm: str) -> bool:
    ws = re.split(r"[\s-]+", norm.lower().strip())
    return len(ws) >= 1 and sum(w in LETTER_NAMES for w in ws) >= max(1, len(ws) - 0) and len(ws) >= 1 and len(ws) <= 8 \
        and all(len(w) <= 5 for w in ws)


def _is_elongation(raw: str, norm: str) -> bool:
    return bool(re.search(r"([А-ЩЬЮЯЄІЇҐа-щьюяєіїґ])\1\1", raw, re.I) or re.search(r"(\w)-\1-\1", raw)) \
        and len(norm) < len(raw)


ORD_STEM = re.compile(r"(перш|друг|трет|четверт|п'ят|шост|сьом|восьм|дев'ят|десят|надцят|дцят|сороков|"
                      r"дев'яност|сот|тисячн|мільйонн|мільярдн|трильйонн|нульов|півтор)")


def _is_ordinal_norm(norm: str) -> bool:
    ws = norm.lower().replace("-", " ").split()
    if not ws:
        return False
    last = ws[-1].strip(".,")
    if not ORD_STEM.search(last):
        return False
    ps = M.parse(last)
    if any(p.tag.POS == "NUMR" for p in ps):
        return False
    return any(p.tag.POS == "ADJF" for p in ps)


def _num_mode(norm: str) -> str:
    nl = norm.lower()
    if COLLECTIVE_STRICT.search(nl):
        return "COLLECTIVE"
    if _is_ordinal_norm(norm):
        return "ORDINAL"
    return "CARDINAL"


# ----------------------------------------------------------------- morph
NUM_WORD = re.compile(
    r"^(нуль|нуля|нулю|нулем|один|одна|одне|одного|одної|одному|одній|одним|однією|одною|одну|одні|одних|одними|"
    r"дв|три|трь|чотир|п'ят|шіст|шест|сім|сем|сьом|вісім|вісьм|восьм|дев'ят|десят|\w+надцят|\w+дцят|сорок|"
    r"дев'яност|сто|ста|сот|двісті|двохсот|триста|чотириста|\w+сот|\w+стам|тисяч|мільйон|мільярд|трильйон|"
    r"перш|друг|трет|четверт|обидв|обох|обом|обома|двоє|троє|четверо|\w+еро|півтор|\w+ох|\w+ьох)")
ORD_RE = re.compile(r"(перш|друг|трет|четверт|п'ят|шост|сьом|восьм|дев'ят|десят|надцят|дцят|сороков|"
                    r"дев'яност|сот|тисячн|мільйонн|мільярдн)\w*(ий|ого|ому|им|ім|ій|ою|ої|ої|е|а|у|і|их|ими)$")
MORPH_CLASSES = {"CARDINAL", "ORDINAL", "DECIMAL", "FRACTION", "MONEY", "MEASURE", "PERCENT", "DATE",
                 "TIME", "RANGE", "ROMAN", "ABBR"}


def _cases(word: str, pos_ok=("NUMR", "ADJF", "NOUN")):
    cs = set()
    gs = set()
    ns = set()
    for p in M.parse(word):
        t = p.tag
        if t.POS not in pos_ok:
            continue
        if t.case in PYM_CASE and t.case != "voct":
            cs.add(PYM_CASE[t.case])
        if t.gender in PYM_GENDER:
            gs.add(PYM_GENDER[t.gender])
        if t.number == "plur":
            ns.add("PL")
        elif t.number == "sing":
            ns.add("SG")
    return cs, gs, ns


def _head_noun(orig: str, e: int, verb_after: str):
    """First Cyrillic word right after the span (in the shared tail) parsed as a noun."""
    m = re.match(r"\s*([А-ЩЬЮЯЄІЇҐа-щьюяєіїґ'’]+)", verb_after)
    if not m:
        return None
    w = m.group(1).lower()
    for p in M.parse(w):
        if p.tag.POS == "NOUN" and not ({"Surn", "Name", "Patr", "Geox"} & set(str(p.tag).replace(" ", ",").split(","))):
            g = PYM_GENDER.get(p.tag.gender)
            if g is None and p.tag.number == "plur":
                lem = M.parse(p.normal_form)
                for q in lem:
                    if q.tag.POS == "NOUN" and q.tag.gender in PYM_GENDER:
                        g = PYM_GENDER[q.tag.gender]
                        break
            if g is None and "Pltm" in str(p.tag):
                g = "PLURAL_ONLY"
            anim = "ANIM" if p.tag.animacy == "anim" else "INAN" if p.tag.animacy == "inan" else "NA"
            return {"word": w, "gender": g or "NA", "animacy": anim,
                    "case": PYM_CASE.get(p.tag.case), "number": "PL" if p.tag.number == "plur" else "SG"}
    return None


def _inner_head(norm: str):
    for w in reversed(re.findall(r"[а-щьюяєіїґ']+", norm.lower())):
        if (NUM_WORD.match(w) and not w.startswith("відсот")) or w in ("цілих", "ціла", "цілої", "десятих", "сотих", "тисячних", "мінус", "плюс",
                                      "від", "до", "на", "приблизно", "і", "та"):
            continue
        for p in M.parse(w):
            if p.tag.POS == "NOUN" and not ({"Surn", "Name", "Patr", "Geox"} & set(str(p.tag).replace(" ", ",").split(","))):
                g = PYM_GENDER.get(p.tag.gender)
                if g is None:
                    for q in M.parse(p.normal_form):
                        if q.tag.POS == "NOUN" and q.tag.gender in PYM_GENDER:
                            g = PYM_GENDER[q.tag.gender]
                            break
                return {"word": w, "gender": g or "NA", "animacy": "ANIM" if p.tag.animacy == "anim" else "INAN",
                        "case": PYM_CASE.get(p.tag.case), "number": "PL" if p.tag.number == "plur" else "SG"}
        continue  # e.g. "Цельсія" (only a surname parse): look further left
    return None


def morph(cls: str, mode: str, norm: str, verb_after: str, before: str, orig: str, e: int):
    lab = {"case": "NA", "gender": "NA", "number": "NA", "animacy": "NA"}
    alts = {}
    if cls not in MORPH_CLASSES or not norm.strip() or mode in ("DIGIT_BY_DIGIT", "LETTER_BY_LETTER") \
            or " крапка " in f" {norm} ":
        return lab, alts, "na"
    words = [w for w in re.split(r"[\s\-]+", norm.lower()) if w]
    numw = [w for w in words if NUM_WORD.match(w)]
    if cls == "ABBR":
        numw = words[-1:]
    if cls == "TIME":
        numw = [w for w in words if ORD_RE.search(w) or w in ("опівночі", "опівдні", "полудня", "північ", "полудень")][:1] or numw[:1]
    if not numw:
        return lab, alts, "na"
    cand = None
    gset, nset = set(), set()
    ordinal = mode == "ORDINAL" or any(ORD_RE.search(w) for w in numw[-1:])
    key = numw[-1:] if ordinal else numw
    for w in key:
        cs, gs, ns = _cases(w)
        if not cs:
            continue
        cand = cs if cand is None else (cand & cs or cand)
        gset |= gs
        nset |= ns
    if not cand:
        return lab, alts, "na"
    head = _head_noun(orig, e, verb_after)
    inner = _inner_head(norm) if cls in ("MEASURE", "MONEY", "PERCENT", "DECIMAL", "FRACTION") else None
    if inner:
        head = inner  # the unit / currency noun inside the span is the counted noun
    src = "morph"
    # ordinals: gender/number from the adjective, ambiguity on masc/neut
    if ordinal:
        if len(gset) == 1:
            lab["gender"] = next(iter(gset))
        elif gset and head and head["gender"] in gset:
            lab["gender"] = head["gender"]
            src = "context"
        elif gset:
            alts["gender"] = sorted(gset)
        # pymorphy leaves number unset on singular adjectives (gender implies SG)
        lab["number"] = "PL" if nset == {"PL"} else "SG" if ("SG" in nset or gset) else "NA"
    else:
        last = numw[-1]
        if re.match(r"^(одн|один)", last):
            g = {"одна": "FEM", "одну": "FEM", "одній": "FEM", "одної": "FEM", "однією": "FEM", "одною": "FEM",
                 "одне": "NEUT", "один": "MASC"}.get(last)
            lab["number"] = "SG"
            if g:
                lab["gender"] = g
            elif head:
                lab["gender"] = head["gender"]
                src = "context"
        else:
            lab["number"] = "PL"
            if re.match(r"^(дві|два|двох|двом|двома|обидва|обидві)$", last):
                lab["gender"] = "FEM" if last in ("дві", "обидві") else "MASC" if last in ("два", "обидва") else "NA"
            if lab["gender"] == "NA" and head and head["gender"] != "NA":
                lab["gender"] = head["gender"]
                src = "context"
    if head:
        lab["animacy"] = head["animacy"]
    # case resolution
    if len(cand) > 1:
        c2 = set(cand)
        prep = re.search(r"([а-яіїєґ']+)\s*$", before.lower())
        p = prep.group(1) if prep else ""
        if p in ("в", "у", "на", "о", "об", "при", "по") and "LOC" in c2 and not ({"ACC"} & c2 and p in ("в", "у", "на")):
            c2 = {"LOC"}
        elif p in ("з", "із", "зі", "до", "від", "біля", "без", "для", "після", "понад", "близько", "кількох",
                   "протягом", "замість", "серед", "навколо", "крім", "щодо", "близько") and "GEN" in c2 and p not in ("з", "із", "зі"):
            c2 = {"GEN"}
        elif p in ("з", "із", "зі") and {"INS", "GEN"} & c2 and len({"INS", "GEN"} & c2) == 1:
            c2 = {"INS", "GEN"} & c2
        elif p in ("за", "під", "над", "перед", "між", "поміж") and "INS" in c2 and "ACC" not in c2:
            c2 = {"INS"}
        elif p in ("про", "через", "крізь", "в", "у", "на", "за") and "ACC" in c2 and "LOC" not in c2:
            c2 = {"ACC"}
        if head and head.get("case") and len(c2) > 1 and ordinal and head["case"] in c2:
            c2 = {head["case"]}
            src = "context"
        if len(c2) == 1:
            cand = c2
            src = "context"
        else:
            cand = c2
    if len(cand) == 1:
        lab["case"] = next(iter(cand))
    else:
        order = ["NOM", "ACC", "GEN", "LOC", "DAT", "INS", "VOC"]
        alts["case"] = [c for c in order if c in cand]
        lab["case"] = alts["case"][0]
        src = "ambiguous"
    if "gender" in alts:
        lab["gender"] = alts["gender"][0]
        src = "ambiguous" if src != "ambiguous" else src
    return lab, alts, src


ANOM_WORD = re.compile(r"[а-щьюяєіїґ'’]{4,}|[А-ЩЬЮЯЄІЇҐ][а-щьюяєіїґ'’]{3,}")


def span_anomaly(sp: dict) -> str | None:
    """A whole ordinary word inside a span that vanished from norm = dataset defect
    ("Учень отримав 53,5" -> "п'ятдесят три цілих п'ять десятих")."""
    raw, norm = sp["raw"], sp["norm"].lower()
    if not (DIG.search(raw) or LAT.search(raw)) or sp.get("semiotic_class") in ("ELONGATION",):
        return None
    for w in re.findall(r"[^\s]+", raw):
        if "." in w or not ANOM_WORD.fullmatch(w):
            continue
        wl = re.sub(r"(.)\1+", r"\1", w.lower())
        if not re.search(r"[аеєиіїоуюя]", wl) or wl.endswith("біт") or wl.startswith("р") and wl[:3] in ("рок", "рік", "роц", "рр"):
            continue  # млрд, трлн, Мбіт-like abbreviations
        if not any(nw.startswith(wl[:2]) for nw in re.findall(r"[а-щьюяєіїґ']+", norm)):
            return f"dropped word {w!r}"
    return None


def verb_tail(orig: str, spans: list[dict], i: int, verbalized: str) -> str:
    """Text of the verbalized string right after span i."""
    shift = 0
    for sp in spans[: i + 1]:
        shift += len(sp["norm"]) - (sp["end"] - sp["start"])
    pos = spans[i]["end"] + shift
    return verbalized[pos: pos + 40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/normalizer/spans_v57.jsonl")
    ap.add_argument("--out", default="data/normalizer/labeled_v57.jsonl")
    args = ap.parse_args()
    stats = collections.Counter()
    cls_c = collections.Counter()
    with open(args.src) as f, open(args.out, "w") as fo:
        for line in f:
            r = json.loads(line)
            priors = [combo_prior(n) for n in r["combo_names"]]
            spans = sorted(r["spans"], key=lambda x: x["start"])
            for i, sp in enumerate(spans):
                cls, mode, conf = classify(sp["raw"], sp["norm"], r["original"], sp["start"], sp["end"], priors)
                prov_cls = "rule"
                tail = verb_tail(r["original"], spans, i, r["verbalized"])
                before = r["original"][max(0, sp["start"] - 20): sp["start"]]
                lab, alts, msrc = morph(cls, mode, sp["norm"], tail, before, r["original"], sp["end"])
                sp.update(semiotic_class=cls, reading_mode=mode, **lab, morph_alts=alts,
                          provenance={"class": prov_cls, "morph": msrc}, class_conf=conf)
                if apply_social_case(sp):  # v2: case of «хештегом X» / «користувачу x»
                    msrc = sp["provenance"]["morph"] = "social"
                stats[f"morph:{msrc}"] += 1
                stats[f"conf:{conf}"] += 1
                cls_c[cls] += 1
            r["spans"] = spans
            anom = [a for a in (span_anomaly(sp) for sp in spans) if a]
            for m in re.finditer(r"\b([а-щьюяєіїґ']{6,}) \1\b", r["verbalized"]):
                if m.group(0) not in r["original"] and (not NUM_WORD.match(m.group(1)) or m.group(1).startswith("відсот")):
                    anom.append(f"doubled word {m.group(1)!r}")
            for sp in spans:  # "Рахунок на 1500 €" -> "рахунок на ...": an ordinary first word lowercased
                a, b = sp["raw"], sp["norm"]
                if sp["start"] == 0 and a != b and a.lower() == b and a[:1].isupper() and a[1:].islower():
                    anom.append(f"sentence-initial word lowercased {a!r}")
            if anom:
                r["anomaly"] = anom
                stats["anomalous_rows"] += 1
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(dict(stats))
    print(cls_c.most_common())


if __name__ == "__main__":
    main()
