"""Phase 1 taxonomy: semiotic classes, Part 2 tag spaces, and the map of the
201 dataset_v57 combo_names to (semiotic_class, default reading_mode).

The combo map is only a prior: a row can carry several combos and spans are
classified one by one from their own raw/norm in label_spans.py.
"""
from __future__ import annotations

import re

SEMIOTIC_CLASSES = [
    "PLAIN",       # O / pass-through (negatives, no span)
    "CARDINAL",    # 5, 1 000 000, 12750, numeral agreement
    "ORDINAL",     # 3-й, 21-му, 5 (context ordinal), house/seat numbers read as ordinals
    "DECIMAL",     # 2,5  3.14
    "FRACTION",    # 1/2, 1 1/4
    "MONEY",       # 721,61 грн, $5, 3 млн грн
    "MEASURE",     # 5 кг, 2×3 м, 100 км², 45°, +9 °C, coordinates
    "PERCENT",     # 12%, ±3%
    "DATE",        # 3.02.2022, 3 (лютого), 2023 (році), пт, січ.
    "TIME",        # 10:15, 5 вечора, 07:00 – 08:00
    "RANGE",       # 3-6, 100-150 (без одиниць)
    "SCORE",       # 3:1, 1:100 (масштаб)
    "TELEPHONE",   # +38 095 440 97 68, 0 800 300 250
    "DIGITS",      # cards, IBAN, long digit strings, plates, indexes
    "ROMAN",       # XIX ст., IV
    "MATH",        # 2 + 2 = 4, √16, E = mc², (a+b)², minus sign
    "CODE",        # AZ-90, X5, v1.4, п. 4.1, CO₂
    "LATIN",       # English words / brands / phrases transliterated
    "LETTER",      # single letters: вітамін C, категорія B, Група крові А
    "ABBR",        # ООН, ЗСУ, вул., тис., т. ін., e.g., initials
    "URL",         # www.x.ua, x.com, file paths
    "EMAIL",
    "HASHTAG",
    "MENTION",
    "SYMBOL",      # &, №, §, ©, ®, ™, ~, #(номер), /, *
    "EMOJI",       # emoji / emoticons, deleted
    "ELONGATION",  # Дякуююю -> Дякую
    "PUNCT",       # quotes deleted, dash/hyphen fixes, apostrophes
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

# keyword rules, first match wins; (regex over the combo name, class, reading_mode)
_RULES = [
    (r"^\?$", "PLAIN", "DEFAULT"),  # unknown: per-span only
    (r"Pass-through|Важкі негативи|Email/хештеги/згадки|Складні слова та назви з дефісом", "PLAIN", "DEFAULT"),
    (r"Контраст: голий #", "SYMBOL", "SYMBOL_VERBAL"),
    (r"Двокрапка: рахунок", "SCORE", "SCORE_RATIO"),
    (r"Картки/IBAN/телефони", "DIGITS", "DIGIT_BY_DIGIT"),
    (r"Латиниця: назва й розмір моделі", "CODE", "DEFAULT"),
    (r"транслітерація в реченні", "LATIN", "TRANSLIT_EN"),
    (r"пошта|email|Email|'собачка'", "EMAIL", "TRANSLIT_EN"),
    (r"домен|Веб-адреси|URL", "URL", "TRANSLIT_EN"),
    (r"Шляхи до файлів", "URL", "TRANSLIT_EN"),
    (r"хештег|Хештег|решітки", "HASHTAG", "DEFAULT"),
    (r"Емодзі|смайлики", "EMOJI", "DROP_DELETE"),
    (r"Розтягнуті", "ELONGATION", "AS_WORD"),
    (r"Латиниця: українськ|пошта з українського", "LATIN", "TRANSLIT_UK"),
    (r"Латиниця: нік", "LATIN", "TRANSLIT_UK"),
    (r"англійськ|Латиниця|Транслітерація брендів|Назви брендів|латиниця/бренд|нові слова словника",
     "LATIN", "TRANSLIT_EN"),
    (r"Латинська C у медконтексті|Літерні позначення", "LETTER", "LETTER_BY_LETTER"),
    (r"Латинські абревіатури|Латинські скорочення|латинські з голосними|U/E/M|США|гомогліфний|"
     r"Кириличні абревіатури політерно|кириличні з голосними|кирилична Ш|читаються по буквах",
     "ABBR", "LETTER_BY_LETTER"),
    (r"читаються як слово", "ABBR", "AS_WORD"),
    (r"Скорочення слів|Ініціали|Дні тижня та місяці", "ABBR", "DEFAULT"),
    (r"Ціни|Гроші|Валют|гроші|Десяткові гроші", "MONEY", "CARDINAL"),
    (r"Відсотки|відсотки", "PERCENT", "CARDINAL"),
    (r"Діапазони часу", "TIME", "TIME_24H"),
    (r"розмовний і 12-годинний", "TIME", "TIME_12H_COLLOQ"),
    (r"Час|час|HH:0M|HH:MM", "TIME", "TIME_24H"),
    (r"Дати|Роки", "DATE", "ORDINAL"),
    (r"Номери телефонів|телефон|Картки/IBAN/телефони", "TELEPHONE", "DIGIT_BY_DIGIT"),
    (r"банківські картки|IBAN|Довгі цифрові|серія нулів|Номерні знаки|Числові рядки",
     "DIGITS", "DIGIT_BY_DIGIT"),
    (r"Римські|Століття|римські", "ROMAN", "ORDINAL"),
    (r"Формули|Арифметичні|Математичні|арифметичний мінус|мінус перед", "MATH", "SYMBOL_VERBAL"),
    (r"Коди|Номери версій|ідентифікатори|стандарти|Коди з літерним", "CODE", "DEFAULT"),
    (r"Спеціальні символи|амперсанда|слешу|номера \(№\)|Тире: дефіс|Пакет S", "SYMBOL", "SYMBOL_VERBAL"),
    (r"Складні слова та назви з дефісом", "ORDINAL", "ORDINAL"),
    (r"Звичайні дроби|дробові", "FRACTION", "CARDINAL"),
    (r"Десяткові", "DECIMAL", "CARDINAL"),
    (r"Діапазони|діапазон", "RANGE", "CARDINAL"),
    (r"Температур|температур|Градуси|Одиниці|одиниці|Знак множення|Величини|Координати|координати|"
     r"Географічні", "MEASURE", "CARDINAL"),
    (r"Збірні", "CARDINAL", "COLLECTIVE"),
    (r"Номери й оцінки: grades", "CARDINAL", "CARDINAL"),
    (r"Порядкові|ordinal|Номери й оцінки", "ORDINAL", "ORDINAL"),
    (r"Кількісні прислівники|скорочення розрядів|Скорочення розрядів", "CARDINAL", "CARDINAL"),
    (r"Кількісні|Кількості|cardinal|числа|числівник|Числа|число|Узгодження|Складені|"
     r"Відмінкове керування|Переліки|Лічба|Великі", "CARDINAL", "CARDINAL"),
    (r"Абревіатур", "ABBR", "LETTER_BY_LETTER"),
    (r"Довгий|Довгі речення|Крайні довжини|Змішані|Позиція сутності|Регістр|Робастність|"
     r"Приблизність|Контрастні|Конвенції|Медицина|Право|Наука|Пошта/адреси|Авто|Спорт",
     "PLAIN", "DEFAULT"),  # mixed topical packs: per-span only
]


def combo_prior(name: str) -> tuple[str, str]:
    for rx, cls, rm in _RULES:
        if re.search(rx, name):
            return cls, rm
    return "PLAIN", "DEFAULT"
