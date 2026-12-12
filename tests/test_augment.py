"""v3 online augmentation (src/augment.py): lossless round-trip, no held-out / probe leaks, train only."""
import copy
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pytest

from lilnormalizer.augment import Augmenter, check_row
from lilnormalizer.data import Encoder
from lilnormalizer.vocab import Vocab

from .helpers import row

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "normalizer"
sys.path.insert(0, str(ROOT / "scripts"))

KINDS = ["numero", "times", "super", "temp", "decimal", "range", "currency", "apostrophe", "paren"]
ALL_ON = {k: 1.0 for k in KINDS + ["noun"]}


def _train(r):
    return dict(r, split="train")


def _aug_one(r, p, seed=0, dis=None):
    return Augmenter(dis, p=dict({k: 0.0 for k in KINDS + ["noun"]}, **p))(r, random.Random(seed))


# --------------------------------------------------------------------------- unit cases
def test_numero_times_super_temp():
    r = _train(row("Склад №5 має площу 175 м², стіл 80×120 см, вода 90 °C.",
                   [("№5", "номер п'ять", "SYMBOL", {}), ("175 м²", "сто сімдесят п'ять квадратних метрів", "MEASURE", {}),
                    ("80×120 см", "вісімдесят на сто двадцять сантиметрів", "MEASURE", {}),
                    ("90 °C", "дев'яносто градусів Цельсія", "MEASURE", {})]))
    for seed in range(20):
        a = _aug_one(r, {"numero": 1, "times": 1, "super": 1, "temp": 1}, seed)
        assert check_row(a) and a["verbalized"] == r["verbalized"]
        raws = [s["raw"] for s in a["spans"]]
        assert "№" not in raws[0] and raws[0].startswith("N")
        assert "²" not in raws[1] and ("м2" in raws[1] or "м^2" in raws[1])
        assert "×" not in raws[2]
        assert "°C" not in raws[3]
        assert [s["norm"] for s in a["spans"]] == [s["norm"] for s in r["spans"]]


def test_vitamin_c_and_dates_untouched():
    r = _train(row("Вітамін C і дата 05.03.2025, версія 2,5.",
                   [("C", "це", "LETTER", {}), ("05.03.2025", "п'ятого березня дві тисячі двадцять п'ятого року", "DATE", {}),
                    ("2,5", "два п'ять", "CARDINAL", {})]))
    for seed in range(20):
        a = _aug_one(r, {k: 1 for k in ["temp", "decimal", "range", "numero", "times", "super", "currency"]}, seed)
        assert a["original"] == r["original"]


def test_decimal_range_currency():
    r = _train(row("Ціна 721,61 грн, вночі -7…-12 °C, бюджет $500 і 10–15 хвилин.",
                   [("721,61 грн", "сімсот двадцять одна гривня шістдесят одна копійка", "MONEY", {}),
                    ("-7…-12 °C", "від мінус семи до мінус дванадцяти градусів Цельсія", "MEASURE", {}),
                    ("$500", "п'ятсот доларів", "MONEY", {}), ("10–15", "від десяти до п'ятнадцяти", "RANGE", {})]))
    seen = Counter()
    for seed in range(40):
        a = _aug_one(r, {"decimal": 1, "range": 1, "currency": 1}, seed)
        assert check_row(a) and a["verbalized"] == r["verbalized"]
        m, t, d, g = (s["raw"] for s in a["spans"])
        seen["dot"] += "721.61" in m
        seen["uah"] += m.endswith("UAH")
        assert "--" not in t and not t.startswith("-7-")   # a negative bound never gets a hyphen separator
        seen["usd"] += d == "500 USD"
        seen["range"] += "–" not in g
    assert all(seen[k] > 0 for k in ("dot", "uah", "usd", "range")), seen


def test_paren_outside_spans_and_apostrophes():
    r = _train(row("Курʼєр приїде за 11 хв, обов'язково зателефонуйте.",
                   [("11 хв", "одинадцять хвилин", "MEASURE", {})]))
    for seed in range(30):
        a = _aug_one(r, {"paren": 1, "apostrophe": 1}, seed)
        assert check_row(a)
        for s in a["spans"]:
            assert "(" not in s["raw"] and ")" not in s["raw"]
        if "paren" in a.get("augmented", []):
            assert "(" in a["original"] and "(" in a["verbalized"]
        if "ʼязково" in a["original"]:
            assert "обовʼязково" in a["verbalized"]                 # ʼ passes through, as in v57
        if "’язково" in a["original"] or "`язково" in a["original"]:
            assert "обов'язково" in a["verbalized"]                 # ’ and ` become a PUNCT span, as in v57
            assert any(s["semiotic_class"] == "PUNCT" for s in a["spans"])


def test_noun_disagreement_entry():
    r = _train(row("На полиці стоять 4 книги.", [("4", "чотири", "CARDINAL", {"case": "NOM"})]))
    r["id"] = "x1"
    s = r["spans"][0]
    ent = {"s": s["start"], "e": s["end"], "ns": s["end"] + 1, "ne": s["end"] + 6, "sep": " ", "right": "книги",
           "wrong": ["книг", "книгу"]}
    a = _aug_one(r, {"noun": 1}, 0, {"x1": [ent]})
    assert check_row(a) and a["verbalized"] == r["verbalized"]
    assert a["spans"][0]["raw"] in ("4 книг", "4 книгу") and a["spans"][0]["norm"] == "чотири книги"


def test_never_mutates_and_never_touches_eval_rows():
    r = _train(row("Склад №5 і 90 °C.", [("№5", "номер п'ять", "SYMBOL", {}), ("90 °C", "дев'яносто градусів Цельсія", "MEASURE", {})]))
    before = copy.deepcopy(r)
    aug = Augmenter(None, p=ALL_ON)
    for seed in range(10):
        aug(r, random.Random(seed))
    assert r == before
    for split in ("val", "test", None):
        e = dict(r, split=split) if split else {k: v for k, v in r.items() if k != "split"}
        assert aug(e, random.Random(0)) is e
    v = Vocab.build([r["original"], r["verbalized"]], 1)
    enc = Encoder(v, augment=aug)
    ev = dict(r, split="val")
    assert enc(ev, random.Random(0)) == Encoder(v)(ev, random.Random(0))


# --------------------------------------------------------------------------- 5,000 real train rows
@pytest.fixture(scope="module")
def real():
    if not (DATA / "train.jsonl").exists() or not (DATA / "disagree_v3.json").exists():
        pytest.skip("data/normalizer v3 files not present")
    dis = json.load(open(DATA / "disagree_v3.json"))["rows"]
    rows = [json.loads(l) for l in open(DATA / "train.jsonl")]
    rng = random.Random(5000)
    # v5: sample the pre-v5 rows (= the v4 train, same order), so this is the same 5,000-row sample as
    # before; syn5- rows are covered exhaustively by test_v5_rows_augment_lossless_and_leak_free.
    # v6: syn6- rows are left out the same way (covered by tests/test_v6_data.py).
    sample = rng.sample([r for r in rows if not r["id"].startswith(("syn5-", "syn6-"))], 5000)
    with_table = [r for r in rows if r["id"] in dis]
    return rows, sample, with_table, dis


@pytest.mark.parametrize("p", ["brief", "all_on"])
def test_5000_train_rows_lossless_and_leak_free(real, p):
    from v2_checks import held_tokens, load_held
    from v3_checks import ProbeGuard
    rows, sample, _, dis = real
    held = load_held()
    guard = ProbeGuard()
    aug = Augmenter(dis, p=None if p == "brief" else ALL_ON)
    rng = random.Random(1)
    fails = leaks = probe = 0
    kinds = Counter()
    for r in sample:
        before = json.dumps(r, ensure_ascii=False, sort_keys=True)
        a = aug(r, rng)
        assert json.dumps(r, ensure_ascii=False, sort_keys=True) == before
        fails += not check_row(a)
        if a is not r:
            kinds.update(a["augmented"])
            leaks += bool((held_tokens(a["original"]) - held_tokens(r["original"])) & held)
            probe += guard.ok(r) and not guard.ok(a)
    assert fails == 0 and aug.stats["invariant_fail"] == 0
    assert leaks == 0 and probe == 0
    if p == "all_on":
        assert all(kinds[k] > 0 for k in KINDS + ["noun"]), kinds


def test_every_disagreement_entry_round_trips(real):
    _, _, with_table, dis = real
    aug = Augmenter(dis, p={k: 0.0 for k in KINDS} | {"noun": 1.0}, typography=False)
    rng = random.Random(2)
    n = 0
    for r in with_table:
        a = aug(r, rng)
        assert a is not r and check_row(a) and a["verbalized"] == r["verbalized"]
        n += 1
    assert n == len(dis) and aug.stats["noun_stale"] == 0


def test_val_test_never_augmented():
    if not (DATA / "val.jsonl").exists():
        pytest.skip("data not present")
    aug = Augmenter(None, p=ALL_ON)
    rng = random.Random(3)
    for split in ("val", "test"):
        with open(DATA / f"{split}.jsonl") as f:
            for i, line in enumerate(f):
                if i >= 2000:
                    break
                r = json.loads(line)
                assert r["split"] == split and aug(r, rng) is r


def test_v5_rows_augment_lossless_and_leak_free(real):
    """Every syn5- row, augmented 5 times with all transforms on: invariant holds, no new held-out
    word, no new ProbeGuard / V5ProbeGuard hit."""
    from v2_checks import held_tokens, load_held
    from v3_checks import ProbeGuard
    from v5_checks import V5ProbeGuard
    rows, _, _, dis = real
    syn5 = [r for r in rows if r["id"].startswith("syn5-")]
    if not syn5:
        pytest.skip("train.jsonl has no syn5- rows")
    held = load_held()
    guard, g5 = ProbeGuard(), V5ProbeGuard()
    aug = Augmenter(dis, p=ALL_ON)
    rng = random.Random(5)
    fails = leaks = probe = 0
    for r in syn5:
        for _ in range(5):
            a = aug(r, rng)
            fails += not check_row(a)
            if a is not r:
                leaks += bool((held_tokens(a["original"]) - held_tokens(r["original"])) & held)
                probe += not guard.ok(a) or not g5.ok(a)
    assert fails == 0 and aug.stats["invariant_fail"] == 0
    assert leaks == 0 and probe == 0
