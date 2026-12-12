import torch

from lilnormalizer.model import ModelConfig, TextNormalizer
from lilnormalizer.vocab import Vocab

TEXTS = [
    "Пий вітамін C щоранку, а B12 — увечері.",
    "Зустріч о 10:30, ціна 721,61 грн. 👍",
    "Просто речення без змін.",
    "Категорія B і група В, сайт tools.io.",
]


def row(text, spans):
    """spans: list of (raw, norm, cls, extra attrs dict)."""
    out, pos = [], 0
    for raw, norm, cls, attrs in spans:
        s = text.index(raw, pos)
        sp = {"start": s, "end": s + len(raw), "raw": raw, "norm": norm, "semiotic_class": cls,
              "reading_mode": "DEFAULT", "case": "NA", "gender": "NA", "number": "NA",
              "animacy": "NA", "morph_alts": {}}
        sp.update(attrs)
        out.append(sp)
        pos = s + len(raw)
    verb = text
    for sp in sorted(out, key=lambda x: -x["start"]):
        verb = verb[:sp["start"]] + sp["norm"] + verb[sp["end"]:]
    return {"id": "t", "original": text, "verbalized": verb, "spans": out}


ROWS = [
    row(TEXTS[0], [("C", "це", "LETTER", {"reading_mode": "LETTER_BY_LETTER"}),
                   ("B12", "бе дванадцять", "CODE", {})]),
    row(TEXTS[1], [("10:30", "десятій тридцять", "TIME",
                    {"reading_mode": "TIME_24H", "case": "LOC", "gender": "FEM", "number": "SG",
                     "animacy": "INAN"}),
                   ("721,61 грн", "сімсот двадцять одна гривня шістдесят одна копійка", "MONEY",
                    {"reading_mode": "CARDINAL", "case": "NOM", "gender": "FEM", "number": "SG",
                     "animacy": "INAN", "morph_alts": {"case": ["NOM", "ACC"]}}),
                   (" 👍", "", "EMOJI", {"reading_mode": "DROP_DELETE"})]),
    row(TEXTS[2], []),
    row(TEXTS[3], [("B", "бе", "LETTER", {}), ("В", "ве", "LETTER", {}),
                   ("tools.io", "тулз крапка айо", "URL", {"reading_mode": "TRANSLIT_EN"})]),
]


def vocab():
    texts = []
    for r in ROWS:
        texts += [r["original"], r["verbalized"]]
    return Vocab.build(texts, min_count=1)


def tiny_model(v, **kw):
    cfg = ModelConfig(vocab_size=len(v), d=64, heads=4, ff=128, enc_layers=2, dec_layers=2,
                      dropout=0.0, part2_hidden=64, **kw)
    torch.manual_seed(0)
    return TextNormalizer(cfg)
