"""Metrics shared by train.py (periodic eval), eval.py and the smoke test.

Everything is measured end to end through `Normalizer.analyze_batch`, i.e. predicted
spans -> predicted class/form -> KV-cached decode -> splice, except the Part 2 gold
slice, which is scored on the reference (gold) span boundaries by construction.
"""
from __future__ import annotations

import re
import time
from collections import Counter

from . import taxonomy as tx

_LATIN = re.compile(r"[A-Za-z]+")
_DIGIT_RUN = re.compile(r"\d+")


def long_number(raw: str) -> bool:
    """A maximal run of 4-13 contiguous digits (12750, 1234567890123); dates, times and
    spaced phone groups (03.09.2021, 0 800 300 250) do not count."""
    return any(4 <= len(m) <= 13 for m in _DIGIT_RUN.findall(raw))


def is_heldout_row(row: dict, held: set[str]) -> bool:
    return any(w.lower() in held for w in _LATIN.findall(row["original"]))


def _ratio(a: int, b: int) -> dict:
    return {"n": b, "ok": a, "acc": round(a / b, 5) if b else None}


def evaluate(norm, rows: list[dict], held: set[str] | None = None, gold: dict | None = None,
             batch_size: int = 64, beam_size: int = 1, keep_errors: int = 50) -> dict:
    """norm: infer.Normalizer; rows: split rows; held: held-out English words;
    gold: {"id|start|end": gold span labels} for the Part 2 gold slice."""
    held = held or set()
    t0 = time.time()
    preds = []
    for i in range(0, len(rows), batch_size):
        preds += norm.analyze_batch([r["original"] for r in rows[i:i + batch_size]], beam_size)
    elapsed = time.time() - t0

    em = Counter()
    errors = []
    tp = fp = fn = 0
    cls_tot, cls_ok, cls_bound, cls_pred_ok = Counter(), Counter(), Counter(), Counter()
    big_tot = big_ok = 0
    for r, p in zip(rows, preds):
        ok = p["output"] == r["verbalized"]
        groups = ["all"]
        if not r.get("template_seen", False):
            groups.append("template_unseen")
        if held and is_heldout_row(r, held):
            groups.append("heldout_english")
        else:
            groups.append("non_heldout_english")
        if any(long_number(s["raw"]) for s in r["spans"]):
            groups.append("digits_4_13")
        if len(r["spans"]) >= 2:
            groups.append("multi_span")
        if not r["spans"]:
            groups.append("neg_hard" if r.get("hard") else "neg_clean")
            groups.append("neg_all")
        else:
            groups.append("with_spans")
        for g in groups:
            em[g + "/n"] += 1
            em[g + "/ok"] += ok
        if not ok and len(errors) < keep_errors:
            errors.append({"id": r["id"], "original": r["original"], "want": r["verbalized"],
                           "got": p["output"],
                           "spans": [(s["raw"], s["norm"], s["semiotic_class"]) for s in p["spans"]]})
        gold_sp = {(s["start"], s["end"]): s for s in r["spans"]}
        pred_sp = {(s["start"], s["end"]): s for s in p["spans"]}
        tp += len(gold_sp.keys() & pred_sp.keys())
        fp += len(pred_sp.keys() - gold_sp.keys())
        fn += len(gold_sp.keys() - pred_sp.keys())
        for k, gs in gold_sp.items():
            c = gs["semiotic_class"]
            cls_tot[c] += 1
            ps = pred_sp.get(k)
            if ps is not None:
                cls_bound[c] += 1
                cls_pred_ok[c] += ps["semiotic_class"] == c
                cls_ok[c] += ps["norm"] == gs["norm"]
            if long_number(gs["raw"]) and c in ("CARDINAL", "MONEY", "MEASURE", "PERCENT", "DECIMAL"):
                big_tot += 1
                big_ok += ps is not None and ps["norm"] == gs["norm"]

    groups = sorted({k.split("/")[0] for k in em})
    sent = {g: _ratio(em[g + "/ok"], em[g + "/n"]) for g in groups}
    fpr = {}
    for g in ("neg_all", "neg_clean", "neg_hard"):
        n = em[g + "/n"]
        fpr[g] = {"n": n, "changed": n - em[g + "/ok"],
                  "fpr": round((n - em[g + "/ok"]) / n, 5) if n else None}
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    out = {
        "rows": len(rows), "seconds": round(elapsed, 1),
        "sentence_em": sent,
        "negatives": fpr,
        "span_boundary": {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 5),
                          "recall": round(rec, 5),
                          "f1": round(2 * prec * rec / (prec + rec), 5) if prec + rec else 0.0},
        "per_class": {c: {"n": cls_tot[c], "span_acc": round(cls_ok[c] / cls_tot[c], 4),
                          "boundary_acc": round(cls_bound[c] / cls_tot[c], 4),
                          "class_acc_on_matched": round(cls_pred_ok[c] / cls_bound[c], 4) if cls_bound[c] else None}
                      for c in sorted(cls_tot, key=lambda c: -cls_tot[c])},
        "big_number_spans_digit_exact": _ratio(big_ok, big_tot),
        "errors": errors,
    }
    if gold:
        out["part2_gold"] = evaluate_gold(norm, rows, gold, batch_size)
    return out


def evaluate_gold(norm, rows: list[dict], gold: dict, batch_size: int = 64) -> dict:
    """Part 2 attributes on the gold slice, scored on the gold span boundaries."""
    todo = []
    for r in rows:
        keys = [(s["start"], s["end"]) for s in r["spans"]]
        if any(f'{r["id"]}|{s}|{e}' in gold for s, e in keys):
            todo.append((r, keys))
    hit, tot = Counter(), Counter()
    for i in range(0, len(todo), batch_size):
        part = todo[i:i + batch_size]
        res = norm.analyze_batch([r["original"] for r, _ in part], gold_spans=[k for _, k in part])
        for (r, _), p in zip(part, res):
            for ps in p["spans"]:
                g = gold.get(f'{r["id"]}|{ps["start"]}|{ps["end"]}')
                if g is None:
                    continue
                inflected = g["case"] != "NA"
                for a in ["semiotic_class", *tx.ATTR_NAMES]:
                    tot[a] += 1
                    hit[a] += ps[a] == g[a]
                    if a != "semiotic_class" and a != "reading_mode" and inflected:
                        tot[a + "@inflected"] += 1
                        hit[a + "@inflected"] += ps[a] == g[a]
                if g["semiotic_class"] not in tx.MODE_MASKED_CLASSES:
                    tot["reading_mode@unmasked"] += 1
                    hit["reading_mode@unmasked"] += ps["reading_mode"] == g["reading_mode"]
                tot["norm_on_gold_boundaries"] += 1
                hit["norm_on_gold_boundaries"] += ps["norm"] == g["norm"]
    return {k: _ratio(hit[k], tot[k]) for k in sorted(tot)}


def summary_line(m: dict) -> str:
    se = m["sentence_em"]
    neg = m["negatives"]["neg_all"]
    return (f"EM {se['all']['acc']} (unseen-tpl {se.get('template_unseen', {}).get('acc')}, "
            f"heldout-en {se.get('heldout_english', {}).get('acc')}, "
            f"4-13dig {se.get('digits_4_13', {}).get('acc')}, multi {se.get('multi_span', {}).get('acc')}) "
            f"FPR {neg['fpr']} spanF1 {m['span_boundary']['f1']}")
