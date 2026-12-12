import random

import pytest
import torch

from lilnormalizer import taxonomy as tx
from lilnormalizer.infer import (MAX_LEN, Normalizer, merge_spans, plan_windows, splice)
from lilnormalizer.vocab import Vocab

from .helpers import ROWS, tiny_model, vocab


def test_splice_right_to_left():
    t = "о 10:30 і 721,61 грн 👍"
    sp = [(2, 7, "десятій тридцять"), (10, 20, "гривні"), (20, 22, "")]
    assert splice(t, sp) == "о десятій тридцять і гривні"
    assert splice(t, []) == t


def test_merge_spans_drops_overlaps():
    assert merge_spans([(5, 9, "b"), (0, 3, "a"), (2, 6, "x"), (9, 10, "c")]) == \
        [(0, 3, "a"), (5, 9, "b"), (9, 10, "c")]


def long_text(seed, n, sentences):
    rng = random.Random(seed)
    words = ["слово", "дім", "123", "ок", "B", "В", "tools.io", "😀", "45,6", "дуже-дуже"]
    out = []
    while sum(map(len, out)) < n:
        out.append(rng.choice(words))
        if sentences and rng.random() < 0.08:
            out[-1] += "."
    return " ".join(out)


@pytest.mark.parametrize("sentences", [True, False])
@pytest.mark.parametrize("seed", range(5))
def test_windows_cover_and_cores_partition(seed, sentences):
    text = long_text(seed, 2000, sentences)
    wins = plan_windows(text)
    assert all(w.end - w.start <= MAX_LEN for w in wins)
    assert wins[0].core_lo == 0 and wins[-1].core_hi == len(text)
    for a, b in zip(wins, wins[1:]):
        assert a.core_hi == b.core_lo            # cores tile the text without gaps/overlaps
    for w in wins:
        assert w.start <= w.core_lo < w.core_hi <= w.end
    assert plan_windows("коротко") [0].end == 7


class DigitTagger:
    """Stand-in emissions: every digit token is an S span, everything else O."""

    def __init__(self, model, v):
        self.orig = model.encode
        self.digit_ids = {v.char_to_id[c] for c in "0123456789" if c in v.char_to_id}

    def __call__(self, ids, mask):
        h, _ = self.orig(ids, mask)
        em = torch.full(ids.shape + (5,), -10.0)
        isd = torch.zeros_like(ids, dtype=torch.bool)
        for d in self.digit_ids:
            isd |= ids == d
        em[..., tx.O] = torch.where(isd, -10.0, 10.0)
        em[..., tx.S] = torch.where(isd, 10.0, -10.0)
        return h, em


def make_norm(force_o=False, digits=False):
    v = Vocab.build([long_text(s, 3000, True) for s in range(3)] + [r["original"] for r in ROWS]
                    + ["Ціна 0123456789"], min_count=1)
    m = tiny_model(v).eval()
    if force_o:
        with torch.no_grad():
            m.part1.tag_head.bias.zero_()
            m.part1.tag_head.bias[tx.O] = 1e3
    if digits:
        m.encode = DigitTagger(m, v)
    return Normalizer(m, v, "cpu")


def test_zero_span_pass_through_exact():
    nz = make_norm(force_o=True)
    texts = ["Просто речення без змін.", "", "  подвійні  пробіли ", "Емодзі 😀 і 𝔘 лишаються",
             long_text(7, 1500, True), long_text(8, 1500, False)]
    res = nz.analyze_batch(texts)
    for t, r in zip(texts, res):
        assert r["output"] == t and r["spans"] == []


@pytest.mark.parametrize("sentences", [True, False])
def test_sliding_window_finds_every_span_once(sentences):
    nz = make_norm(digits=True)
    text = long_text(3, 1500, sentences)
    assert len(text) > 3 * MAX_LEN
    r = nz.analyze_batch([text])[0]
    want = [k for k, c in enumerate(text) if c.isdigit()]
    assert [s["start"] for s in r["spans"]] == want
    assert all(s["end"] == s["start"] + 1 and s["raw"] == text[s["start"]] for s in r["spans"])
    assert r["output"] == splice(text, [(s["start"], s["end"], s["norm"]) for s in r["spans"]])


def test_batch_equals_single_and_beam_runs():
    nz = make_norm(digits=True)
    texts = [r["original"] for r in ROWS] + [long_text(1, 700, True)]
    batch = nz.normalize_batch(texts)
    single = [nz.normalize(t) for t in texts]
    assert batch == single
    assert len(nz.normalize_batch(texts, beam_size=3)) == len(texts)


def test_gold_spans_mode():
    nz = make_norm()
    r = ROWS[1]
    res = nz.analyze_batch([r["original"]], gold_spans=[[(s["start"], s["end"]) for s in r["spans"]]])[0]
    assert [(s["start"], s["end"]) for s in res["spans"]] == [(s["start"], s["end"]) for s in r["spans"]]
    for s in res["spans"]:
        assert s["semiotic_class"] in tx.SEMIOTIC_CLASSES and s["case"] in tx.CASES
