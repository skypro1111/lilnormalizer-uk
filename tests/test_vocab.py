import importlib.util
import random
from pathlib import Path

import pytest

from lilnormalizer import taxonomy as tx
from lilnormalizer.vocab import (BYTE0, FIRST_CHAR, Vocab, char_span_to_tokens,
                                  token_span_to_chars)

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "normalizer" / "train.jsonl"


def small_vocab():
    return Vocab.build(["Вітамін C і вітамін С, категорія B, група В, I та І. 123 грн 😀"], min_count=1)


def test_taxonomy_matches_phase1_lists():
    spec = importlib.util.spec_from_file_location("taxonomy_map", ROOT / "scripts/data_pipeline/taxonomy_map.py")
    tm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tm)
    assert tx.SEMIOTIC_CLASSES == tm.SEMIOTIC_CLASSES and len(tx.SEMIOTIC_CLASSES) == 28
    assert tx.CASES == tm.CASES and tx.GENDERS == tm.GENDERS
    assert tx.NUMBERS == tm.NUMBERS and tx.ANIMACY == tm.ANIMACY
    assert tx.READING_MODES == tm.READING_MODES and len(tx.READING_MODES) == 14


@pytest.mark.parametrize("lat,cyr", [("B", "В"), ("C", "С"), ("I", "І")])
def test_homoglyphs_are_distinct_tokens(lat, cyr):
    v = small_vocab()
    assert ord(lat) < 128 and ord(cyr) > 1000
    a, _ = v.encode(lat)
    b, _ = v.encode(cyr)
    assert len(a) == len(b) == 1 and a != b
    assert v.decode(a) == lat and v.decode(b) == cyr


def test_case_sensitive_no_normalisation():
    v = small_vocab()
    for t in ["вітамін", "Вітамін", "é", "é"]:   # combining accent vs precomposed stay different
        assert v.decode(v.encode(t)[0]) == t
    assert v.encode("é")[0] != v.encode("é")[0]


def test_byte_fallback_roundtrip_and_offsets():
    v = small_vocab()
    text = "Ціна 🦄 123 грн 𝔘 ок"              # 🦄 and 𝔘 are not in the vocab
    ids, offs = v.encode(text)
    assert v.decode(ids) == text
    assert len(offs) == len(ids)
    uni = text.index("🦄")
    toks = [t for t, c in enumerate(offs) if c == uni]
    assert len(toks) == 4 and all(BYTE0 <= ids[t] < FIRST_CHAR for t in toks)
    # char span after the byte-encoded emoji maps to tokens and back exactly
    s = text.index("123")
    ts, te = char_span_to_tokens(offs, s, s + 7)
    assert v.decode(ids[ts:te]) == "123 грн"
    assert token_span_to_chars(offs, len(text), ts, te) == (s, s + 7)
    # emoji span itself
    ts, te = char_span_to_tokens(offs, uni, uni + 1)
    assert te - ts == 4 and token_span_to_chars(offs, len(text), ts, te) == (uni, uni + 1)


def test_byte_dropout_is_lossless():
    v = small_vocab()
    text = "Клас 😀 123 грн"
    rng = random.Random(0)
    for _ in range(20):
        ids, offs = v.encode(text, byte_dropout=0.5, rng=rng)
        assert v.decode(ids) == text and len(offs) == len(ids)


def test_bioes_roundtrip():
    spans = [(0, 1), (2, 5), (6, 8), (9, 10)]
    tags = tx.tags_from_spans(11, spans)
    assert tags == [tx.S, tx.O, tx.B, tx.I, tx.E, tx.O, tx.B, tx.E, tx.O, tx.S, tx.O]
    assert tx.spans_from_tags(tags) == spans


@pytest.mark.skipif(not TRAIN.exists(), reason="data/normalizer not present")
def test_train_vocab_keeps_v57_homoglyph_contrast():
    import json
    texts = []
    with open(TRAIN) as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            texts += [r["original"], r["verbalized"]]
    v = Vocab.build(texts, 3)
    for ch in "BCIВСІ":
        assert ch in v.char_to_id
