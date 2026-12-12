#!/usr/bin/env python3
"""Phase 1.5 — leak-free train/val/test.

Inputs
  data/normalizer/labeled_v57.jsonl   (label_spans.py)
  data/normalizer/negatives.jsonl     (build_negatives.py)
  data/normalizer/synthetic.jsonl     (build_synthetic.py, optional, TRAIN ONLY)
  data/normalizer/llm_labels.jsonl    (optional span-label overrides from subagents:
                                       {"id", "start", "end", <attrs>, "provenance": "llm"|"gold"})
Outputs
  data/normalizer/{train,val,test}.jsonl, heldout_words.json, split_assign.json,
  excluded.jsonl (anomalous v57 rows: dropped words / doubled words in verbalized)

Leak control
  * Held-out English words: ~7% of the unique Latin words (rare-to-mid frequency, from
    LATIN-class spans), keyed lowercased across EVERY Latin token of a row (emails,
    domains, hashtags, word+number, lists).  A row holding one goes to val (H_val) or
    test (H_test); none ever reaches train.
  * Template siblings: rows are grouped by their original lowercased with every digit
    masked to 0 (Latin kept, so English-word templates stay word-specific).  A group
    and its exact duplicates live in one split.
  * Stratified per rarest combo_name of a group: rarest combos first, groups dealt so each combo
    with >= 3 groups gets val and test groups (~4.5% each).
  * Negatives: focus sentences by hash; v57_verb negatives follow their source row.
  * Synthetic rows: train only, and dropped if they contain a held-out word or a
    val/test carrier sentence.
  * v5 (V5_BRIEF.md): synthetic_v5.jsonl rows go to train only, after the v4 rows, at positions from
    rng(seed + 5), filtered by held-out words, eval keys and V5ProbeGuard (Stress + Probe + the 45-case
    v4 probe). `--from-existing-v4` merges them into the existing v4 train.jsonl (the other inputs of a
    full run are not needed); a full run gives the same train byte for byte.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from social_case import apply_social_case  # noqa: E402
from v2_checks import StressGuard, held_tokens  # noqa: E402
from v3_checks import ProbeGuard  # noqa: E402
from v5_checks import V5ProbeGuard  # noqa: E402
from v6_checks import V6ProbeGuard, ban_hit  # noqa: E402

D = Path("data/normalizer")
LAT_WORD = re.compile(r"[A-Za-z]{2,}")
ROMANISH = re.compile(r"^[ivxlcdm]+$")


def h01(s: str) -> float:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def latin_words(text: str) -> set[str]:
    return {w.lower() for w in LAT_WORD.findall(text)}


def group_key(orig: str) -> str:
    return re.sub(r"\d", "0", orig.lower())


def load(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout-frac", type=float, default=0.07)
    ap.add_argument("--val", type=float, default=0.045)
    ap.add_argument("--test", type=float, default=0.045)
    ap.add_argument("--seed", type=int, default=57)
    ap.add_argument("--max-group", type=int, default=60)
    ap.add_argument("--freeze", action="store_true", help="write split_frozen.json from this run")
    ap.add_argument("--synthetic-v2", default=str(D / "synthetic_v2.jsonl"),
                    help="v2 bucket rows (build_synthetic_v2.py), train only; '' to leave them out")
    ap.add_argument("--synthetic-v3", default=str(D / "synthetic_v3.jsonl"),
                    help="v3 rows (build_synthetic_v3.py), train only, inserted after the v2 rows with rng seed+3; "
                         "'' to leave them out (= the v2 splits byte for byte)")
    ap.add_argument("--synthetic-v4", default=str(D / "synthetic_v4.jsonl"),
                    help="v4 rows (build_synthetic_v4.py), train only, inserted after the v3 rows with rng seed+4; "
                         "'' to leave them out (= the v3 splits byte for byte)")
    ap.add_argument("--synthetic-v5", default=str(D / "synthetic_v5.jsonl"),
                    help="v5 rows (build_synthetic_v5.py), train only, inserted after the v4 rows with rng seed+5 and the "
                         "V5ProbeGuard filter; '' to leave them out (= the v4 splits byte for byte)")
    ap.add_argument("--synthetic-v6", default=str(D / "synthetic_v6.jsonl"),
                    help="v6 rows (build_synthetic_v6.py), train only, inserted after the v5 rows with rng seed+6 and the "
                         "V6ProbeGuard + frozen ban-word filters; '' to leave them out (= the v5 splits byte for byte)")
    ap.add_argument("--from-existing-v5", action="store_true",
                    help="fast exact mode: merge --synthetic-v6 into the v5 train (data/normalizer/v5_backup/train.jsonl "
                         "when it exists, else train.jsonl without syn6- rows); val/test/heldout untouched; "
                         "byte-identical to a full run with the same seed")
    ap.add_argument("--from-existing-v4", action="store_true",
                    help="fast exact mode: merge --synthetic-v5 directly into the existing v4 train in data/normalizer "
                         "(val/test/heldout untouched; byte-identical to a full run with the same seed)")
    ap.add_argument("--from-existing-v3", action="store_true",
                    help="fast exact mode: merge --synthetic-v4 directly into existing v3 train/val/test/heldout in data/normalizer "
                         "(byte-identical to a full run with the same seed)")
    ap.add_argument("--out-dir", default=str(D), help="where the split files are written (inputs stay in data/normalizer)")
    args = ap.parse_args()
    O = Path(args.out_dir)
    O.mkdir(parents=True, exist_ok=True)
    if args.from_existing_v5:
        _merge_v6_into_existing(args, O)
        return
    if args.from_existing_v4:
        _merge_v5_into_existing(args, O)
        return
    if args.from_existing_v3:
        _merge_v4_into_existing(args, O)
        return
    rng = random.Random(args.seed)

    v57 = load(D / "labeled_v57.jsonl")
    negs = load(D / "negatives.jsonl")
    synth = load(D / "synthetic.jsonl")
    overrides = {}
    for o in load(D / "llm_labels.jsonl"):
        overrides[(o["id"], o["start"], o["end"])] = o
    # subagent cases that the norm's word forms cannot have (check_overrides.py): keep the rule case
    cf = D / "override_case_conflicts.json"
    case_conflict = {tuple(k.rsplit("|", 2)[:1]) + tuple(map(int, k.rsplit("|", 2)[1:]))
                     for k in (json.load(open(cf))["conflicts"] if cf.exists() else {})}
    n_case_kept = 0

    excluded = [r for r in v57 if r.get("anomaly")]
    v57 = [r for r in v57 if not r.get("anomaly")]

    # ---- held-out English words
    rows_per = collections.Counter()
    for r in v57:
        for w in latin_words(r["original"]):
            rows_per[w] += 1
    latin_cls = collections.Counter()
    for r in v57:
        for s in r["spans"]:
            if s["semiotic_class"] == "LATIN":
                for w in latin_words(s["raw"]):
                    latin_cls[w] += 1
    all_words = sorted(rows_per)
    eligible = sorted(w for w in latin_cls if 1 <= rows_per[w] <= 25 and len(w) >= 3 and not ROMANISH.match(w))
    n_hold = int(round(args.heldout_frac * len(all_words)))
    held = rng.sample(eligible, min(n_hold, len(eligible)))
    held_val = set(held[: len(held) // 2])
    held_test = set(held[len(held) // 2:])
    frozen = None
    if (D / "split_frozen.json").exists() and not args.freeze:
        # the gold slice and LLM batches were drawn from this split: keep it fixed
        frozen = json.load(open(D / "split_frozen.json"))
        held_val, held_test = set(frozen["held_val"]), set(frozen["held_test"])
        held = sorted(held_val | held_test)

    # ---- groups
    groups = collections.defaultdict(list)
    for r in v57:
        groups[group_key(r["original"])].append(r)
    # a huge template group (bare "00:00", "Відстань становить 0,0 кілометра.") would
    # sink a whole combo into one split: break it into exact-text groups and mark
    # its eval rows template_seen so metrics can be reported with and without them
    big = set()
    for k in [k for k, rs in groups.items() if len(rs) > args.max_group]:
        rs = groups.pop(k)
        for r in rs:
            groups["\x00" + r["original"]].append(r)
            big.add(r["id"])
    assign = {}
    forced = collections.Counter()
    for k, rs in groups.items():
        ws = set().union(*(latin_words(r["original"]) for r in rs))
        if ws & held_test:
            assign[k] = "test"
        elif ws & held_val:
            assign[k] = "val"
        if k in assign:
            forced[assign[k]] += len(rs)
    # stratified dealing per primary combo, rarest first
    combo_freq = collections.Counter(n for r in v57 for n in r["combo_names"])
    combo_groups = collections.defaultdict(list)
    for k, rs in groups.items():  # stratify on the rarest combo of the group
        combo_groups[min((n for r in rs for n in r["combo_names"]), key=lambda n: (combo_freq[n], n))].append(k)
    combo_size = {c: sum(len(groups[k]) for k in ks) for c, ks in combo_groups.items()}
    for c in sorted(combo_groups, key=lambda c: combo_size[c]):
        ks = [k for k in combo_groups[c] if k not in assign]
        ks.sort()
        rng.shuffle(ks)
        tot = combo_size[c]
        have = collections.Counter()
        for k in combo_groups[c]:
            if k in assign:
                have[assign[k]] += len(groups[k])
        for k in ks:
            n = len(groups[k])
            if len(ks) >= 2 and have["val"] < args.val * tot and (have["val"] + n) <= max(args.val * tot * 1.5, 1) + n * (have["val"] == 0):
                assign[k] = "val"
            elif len(ks) >= 2 and have["test"] < args.test * tot and (have["test"] + n) <= max(args.test * tot * 1.5, 1) + n * (have["test"] == 0):
                assign[k] = "test"
            else:
                assign[k] = "train"
            have[assign[k]] += n

    if frozen:
        fa = frozen["assign"]
        for k, rs in groups.items():
            sps = {fa[r["id"]] for r in rs if r["id"] in fa}
            if sps:
                assign[k] = "test" if "test" in sps else "val" if "val" in sps else "train"
    split_of_row = {}
    out = {"train": [], "val": [], "test": []}
    n_override = 0
    n_social = 0
    for k, rs in groups.items():
        for r in rs:
            sp = assign[k]
            split_of_row[r["id"]] = sp
            for s in r["spans"]:
                o = overrides.get((r["id"], s["start"], s["end"]))
                if o:
                    keep_case = (r["id"], s["start"], s["end"]) in case_conflict
                    for a in ("semiotic_class", "reading_mode", "case", "gender", "number", "animacy"):
                        if a in o and not (a == "case" and keep_case):
                            s[a] = o[a]
                    s["provenance"] = {"class": o.get("provenance", "llm"), "morph": o.get("provenance", "llm")}
                    if keep_case:
                        n_case_kept += 1
                        s["provenance"]["case"] = "rule"
                        s["morph_alts"] = {k: v for k, v in s.get("morph_alts", {}).items() if k == "case"}
                    else:
                        s["morph_alts"] = {}
                    n_override += 1
            for s in r["spans"]:  # v2: HASHTAG/MENTION case after the overrides (they carry NA)
                n_social += apply_social_case(s)
            r = dict(r, source="v57", split=sp, hard=not r["spans"])
            if sp != "train" and r["id"] in big:
                r["template_seen"] = True
            out[sp].append(r)
    # negatives
    for r in negs:
        if r["source"] == "v57_verb":
            sp = split_of_row.get(r["src_id"])
            if sp is None:
                continue
        else:
            x = h01(r["original"])
            sp = "val" if x < args.val else "test" if x < args.val + args.test else "train"
        out[sp].append(dict(r, split=sp))
    # synthetic: train only, filtered
    evaltexts = {r["original"] for s in ("val", "test") for r in out[s]}
    evalkeys = {group_key(t) for t in evaltexts}
    held_all = held_val | held_test
    n_syn = n_syn_drop = 0
    for r in synth:
        if latin_words(r["original"]) & held_all or group_key(r["original"]) in evalkeys:
            n_syn_drop += 1
            continue
        out["train"].append(dict(r, split="train"))
        n_syn += 1
    # v2 bucket rows: train only, stricter filters (CamelCase/snake/URL parts of held-out words,
    # eval keys also with ordinal hyphens removed, the 38 stress-test sentences)
    def dehyph(k):
        return re.sub(r"(\d)-([а-яіїєґ])", r"\1\2", k)
    evalkeys_dh = evalkeys | {dehyph(k) for k in evalkeys}
    guard = StressGuard()
    syn2, syn2_drop = [], collections.Counter()
    for r in load(args.synthetic_v2) if args.synthetic_v2 else []:
        if held_tokens(r["original"]) & held_all:
            syn2_drop["heldout_word"] += 1
        elif group_key(r["original"]) in evalkeys_dh or r["original"] in evaltexts:
            syn2_drop["eval_key"] += 1
        elif not guard.ok(r):
            syn2_drop["stress_test"] += 1
        else:
            syn2.append(dict(r, split="train"))

    # no eval target may be a train input (identity negatives / pass-through rows)
    evalverb = {r["verbalized"] for s in ("val", "test") for r in out[s]}
    before = len(out["train"])
    out["train"] = [r for r in out["train"] if not (r["original"] in evalverb and not r["spans"])]
    n_drop_verb = before - len(out["train"])
    # leak checks
    train_words = set()
    for r in out["train"]:
        train_words |= latin_words(r["original"])
    leak_words = train_words & held_all
    train_keys = {group_key(r["original"]) for r in out["train"]}
    leak_keys = sum(1 for s in ("val", "test") for r in out[s]
                    if r.get("source") == "v57" and not r.get("template_seen") and group_key(r["original"]) in train_keys)
    leak_exact = len({r["original"] for r in out["train"]} & evaltexts)

    # v1 order is kept: train is shuffled as in v1, val/test get exactly the v1 rng state (their
    # order matters: train.py evaluates the first --eval-rows val rows), v2 rows are then
    # inserted into train at positions drawn from a separate rng
    for s in out:
        rng.shuffle(out[s])
    rng2 = random.Random(args.seed + 2)
    slots = collections.defaultdict(list)  # v1 train index -> v2 rows placed before it
    for r in syn2:
        slots[rng2.randint(0, len(out["train"]))].append(r)
    merged = []
    for i, r in enumerate(out["train"] + [None]):
        merged += slots.get(i, [])
        if r is not None:
            merged.append(r)
    out["train"] = merged
    # v3 rows: same filters as v2 plus ProbeGuard (V3_BRIEF probes), inserted into the final v2 train
    # at positions from a third rng, so the v2 train order is kept and v3-less runs are unchanged
    pguard = ProbeGuard()
    syn3, syn3_drop = [], collections.Counter()
    for r in load(args.synthetic_v3) if args.synthetic_v3 else []:
        if held_tokens(r["original"]) & held_all:
            syn3_drop["heldout_word"] += 1
        elif group_key(r["original"]) in evalkeys_dh or r["original"] in evaltexts:
            syn3_drop["eval_key"] += 1
        elif not pguard.ok(r):
            syn3_drop["stress_or_probe"] += 1
        else:
            syn3.append(dict(r, split="train"))
    if syn3:
        rng3 = random.Random(args.seed + 3)
        slots3 = collections.defaultdict(list)
        for r in syn3:
            slots3[rng3.randint(0, len(out["train"]))].append(r)
        merged = []
        for i, r in enumerate(out["train"] + [None]):
            merged += slots3.get(i, [])
            if r is not None:
                merged.append(r)
        out["train"] = merged
    # v4 rows: cubic units (ASCII+Unicode) + adjacent spans + currency scale/rate + 2-4 disagreement + SYMBOL digits
    out["train"], syn4, syn4_drop = _apply_syn4(
        out["train"], args.synthetic_v4, held_all, evalkeys_dh, evaltexts, pguard, args.seed)
    # v5 rows: the 7 failure families of the 45-case probe on v4, filters as v4 plus V5ProbeGuard
    v5guard = V5ProbeGuard()
    out["train"], syn5, syn5_drop = _apply_syn5(
        out["train"], args.synthetic_v5, held_all, evalkeys_dh, evaltexts, v5guard, args.seed)
    # v6 rows: mass English phonetics + IT brands + acronyms + edge fixes; filters as v5 plus V6ProbeGuard and
    # the frozen ban words (held-out, bench_unseen_en, probe words)
    v6guard = V6ProbeGuard()
    out["train"], syn6, syn6_drop = _apply_syn6(
        out["train"], args.synthetic_v6, held_all, evalkeys_dh, evaltexts, v6guard, args.seed)
    # v2/v3/v4/v5/v6 leak checks over the final train
    v2_tokens, v1_tokens = set(), set()
    for r in out["train"]:
        (v2_tokens if r["id"].startswith(("syn2-", "mir2-", "syn3-", "syn4-", "syn5-", "syn6-")) else v1_tokens).update(held_tokens(r["original"]))
    leak_held_v2 = sorted(v2_tokens & held_all)
    leak_held_v1_parts = sorted(v1_tokens & held_all - leak_words)  # inside CamelCase of v1 rows (PayPal -> pal)
    leak_stress_exact = sum(1 for r in out["train"] if r["original"] in guard.exact
                            or re.sub(r"\d", "0", r["original"].lower()) in guard.keys)
    leak_stress_v2 = sum(1 for r in syn2 if not guard.ok(r))
    leak_exact = len({r["original"] for r in out["train"]} & evaltexts)
    for s in out:
        with open(O / f"{s}.jsonl", "w") as fo:
            for r in out[s]:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(O / "excluded.jsonl", "w") as fo:
        for r in excluded:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"held_val": sorted(held_val), "held_test": sorted(held_test), "n_unique_latin": len(all_words),
               "n_eligible": len(eligible)}, open(O / "heldout_words.json", "w"), ensure_ascii=False, indent=0)
    json.dump(split_of_row, open(O / "split_assign.json", "w"))
    if args.freeze:
        json.dump({"held_val": sorted(held_val), "held_test": sorted(held_test), "assign": split_of_row},
                  open(D / "split_frozen.json", "w"))
    summary = {s: {"rows": len(out[s]), "by_source": dict(collections.Counter(r.get("source") for r in out[s]))}
               for s in out}
    summary.update(excluded=len(excluded), train_negatives_dropped_as_eval_targets=n_drop_verb,
                   eval_template_seen=sum(1 for s in ("val", "test") for r in out[s] if r.get("template_seen")), heldout_words=len(held), forced_rows=dict(forced),
                   synthetic_kept=n_syn, synthetic_dropped=n_syn_drop, overrides_applied=n_override, override_case_kept_from_rule=n_case_kept,
                   leak_heldout_words_in_train=len(leak_words), leak_group_keys=leak_keys,
                   leak_exact_text=leak_exact, synthetic_v2_kept=len(syn2), synthetic_v2_dropped=dict(syn2_drop),
                   synthetic_v2_by_bucket=dict(collections.Counter(r["bucket"] for r in syn2)),
                   hashtag_mention_case_set=n_social, leak_heldout_parts_in_v2_rows=len(leak_held_v2),
                   heldout_parts_inside_v1_train_tokens=leak_held_v1_parts,
                   leak_stress_test_exact_or_digit_key_in_train=leak_stress_exact,
                   leak_stress_test_5gram_in_v2_rows=leak_stress_v2,
                   synthetic_v3_kept=len(syn3), synthetic_v3_dropped=dict(syn3_drop),
                   synthetic_v3_by_bucket=dict(collections.Counter(r["bucket"] for r in syn3)),
                   leak_probe_in_v3_rows=sum(1 for r in syn3 if not pguard.ok(r)),
                   synthetic_v4_kept=len(syn4), synthetic_v4_dropped=dict(syn4_drop),
                   synthetic_v4_by_bucket=dict(collections.Counter(r["bucket"] for r in syn4)),
                   leak_probe_in_v4_rows=sum(1 for r in syn4 if not pguard.ok(r)),
                   synthetic_v5_kept=len(syn5), synthetic_v5_dropped=dict(syn5_drop),
                   synthetic_v5_by_bucket=dict(collections.Counter(r["bucket"] for r in syn5)),
                   leak_probe_in_v5_rows=sum(1 for r in syn5 if not v5guard.ok(r)),
                   synthetic_v6_kept=len(syn6), synthetic_v6_dropped=dict(syn6_drop),
                   synthetic_v6_by_bucket=dict(collections.Counter(r["bucket"] for r in syn6)),
                   leak_probe_in_v6_rows=sum(1 for r in syn6 if not v6guard.ok(r)))
    json.dump(summary, open(O / "split_summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def _dehyph(k: str) -> str:
    return re.sub(r"(\d)-([а-яіїєґ])", r"\1\2", k)


def _apply_syn4(train_rows, syn4_path, held_all, evalkeys_dh, evaltexts, pguard, seed):
    syn4, syn4_drop = [], collections.Counter()
    for r in load(syn4_path) if syn4_path else []:
        if held_tokens(r["original"]) & held_all:
            syn4_drop["heldout_word"] += 1
        elif group_key(r["original"]) in evalkeys_dh or r["original"] in evaltexts:
            syn4_drop["eval_key"] += 1
        elif not pguard.ok(r):
            syn4_drop["stress_or_probe"] += 1
        else:
            syn4.append(dict(r, split="train"))
    if not syn4:
        return train_rows, syn4, syn4_drop
    rng4 = random.Random(seed + 4)
    slots4 = collections.defaultdict(list)
    for r in syn4:
        slots4[rng4.randint(0, len(train_rows))].append(r)
    merged = []
    for i, r in enumerate(train_rows + [None]):
        merged += slots4.get(i, [])
        if r is not None:
            merged.append(r)
    return merged, syn4, syn4_drop


def _apply_syn5(train_rows, syn5_path, held_all, evalkeys_dh, evaltexts, v5guard, seed):
    """v5 rows into train at positions from rng(seed + 5); the v4 train order is kept."""
    syn5, syn5_drop = [], collections.Counter()
    for r in load(syn5_path) if syn5_path else []:
        if held_tokens(r["original"]) & held_all:
            syn5_drop["heldout_word"] += 1
        elif group_key(r["original"]) in evalkeys_dh or r["original"] in evaltexts:
            syn5_drop["eval_key"] += 1
        elif not v5guard.ok(r):
            syn5_drop["stress_or_probe"] += 1
        else:
            syn5.append(dict(r, split="train"))
    if not syn5:
        return train_rows, syn5, syn5_drop
    rng5 = random.Random(seed + 5)
    slots5 = collections.defaultdict(list)
    for r in syn5:
        slots5[rng5.randint(0, len(train_rows))].append(r)
    merged = []
    for i, r in enumerate(train_rows + [None]):
        merged += slots5.get(i, [])
        if r is not None:
            merged.append(r)
    return merged, syn5, syn5_drop


def _apply_syn6(train_rows, syn6_path, held_all, evalkeys_dh, evaltexts, v6guard, seed):
    """v6 rows into train at positions from rng(seed + 6); the v5 train order is kept."""
    syn6, syn6_drop = [], collections.Counter()
    for r in load(syn6_path) if syn6_path else []:
        ban = ban_hit(r["original"])
        if held_tokens(r["original"]) & held_all or ban == "heldout_word":
            syn6_drop["heldout_word"] += 1
        elif ban:
            syn6_drop[ban] += 1
        elif group_key(r["original"]) in evalkeys_dh or r["original"] in evaltexts:
            syn6_drop["eval_key"] += 1
        elif not v6guard.ok(r):
            syn6_drop["stress_or_probe"] += 1
        else:
            syn6.append(dict(r, split="train"))
    if not syn6:
        return train_rows, syn6, syn6_drop
    rng6 = random.Random(seed + 6)
    slots6 = collections.defaultdict(list)
    for r in syn6:
        slots6[rng6.randint(0, len(train_rows))].append(r)
    merged = []
    for i, r in enumerate(train_rows + [None]):
        merged += slots6.get(i, [])
        if r is not None:
            merged.append(r)
    return merged, syn6, syn6_drop


def _merge_v6_into_existing(args, O: Path):
    backup = D / "v5_backup" / "train.jsonl"
    v5_train = load(backup if backup.exists() else D / "train.jsonl")
    assert v5_train and not any(r["id"].startswith("syn6-") for r in v5_train), (
        "the v5 train already contains syn6- rows or is empty (restore data/normalizer/v5_backup/train.jsonl first)")
    val_rows = load(D / "val.jsonl")
    test_rows = load(D / "test.jsonl")
    hw = json.load(open(D / "heldout_words.json"))
    held_all = set(hw["held_val"]) | set(hw["held_test"])
    evaltexts = {r["original"] for r in val_rows + test_rows}
    evalkeys = {group_key(t) for t in evaltexts}
    evalkeys_dh = evalkeys | {_dehyph(k) for k in evalkeys}
    v6guard = V6ProbeGuard()
    merged, syn6, syn6_drop = _apply_syn6(
        v5_train, args.synthetic_v6, held_all, evalkeys_dh, evaltexts, v6guard, args.seed)
    v6_tokens = set()
    for r in syn6:
        v6_tokens.update(held_tokens(r["original"]))
    leak_held_v6 = sorted(v6_tokens & held_all)
    leak_exact = len({r["original"] for r in syn6} & evaltexts)
    leak_probe = sum(1 for r in syn6 if not v6guard.ok(r))
    leak_ban = sum(1 for r in syn6 if ban_hit(r["original"]))
    assert not leak_held_v6, f"held-out leak in v6: {leak_held_v6[:10]}"
    assert leak_exact == 0, f"exact eval leak: {leak_exact}"
    assert leak_probe == 0, f"probe leak: {leak_probe}"
    assert leak_ban == 0, f"ban-word leak: {leak_ban}"
    with open(O / "train.jsonl", "w") as fo:
        for r in merged:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "mode": "from_existing_v5",
        "v5_train_source": str(backup if backup.exists() else D / "train.jsonl"),
        "v5_train_rows": len(v5_train),
        "v6_train_rows": len(merged),
        "synthetic_v6_kept": len(syn6),
        "synthetic_v6_dropped": dict(syn6_drop),
        "synthetic_v6_by_bucket": dict(collections.Counter(r["bucket"] for r in syn6)),
        "leak_heldout_parts_in_v6_rows": len(leak_held_v6),
        "leak_exact_text_in_v6_rows": leak_exact,
        "leak_probe_in_v6_rows": leak_probe,
        "leak_ban_words_in_v6_rows": leak_ban,
    }
    json.dump(summary, open(O / "split_summary_v6.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def _merge_v5_into_existing(args, O: Path):
    v4_train = load(D / "train.jsonl")
    assert v4_train and not any(r["id"].startswith("syn5-") for r in v4_train), (
        "train.jsonl already contains syn5- rows or is empty (restore the v4 train first)")
    val_rows = load(D / "val.jsonl")
    test_rows = load(D / "test.jsonl")
    hw = json.load(open(D / "heldout_words.json"))
    held_all = set(hw["held_val"]) | set(hw["held_test"])
    evaltexts = {r["original"] for r in val_rows + test_rows}
    evalkeys = {group_key(t) for t in evaltexts}
    evalkeys_dh = evalkeys | {_dehyph(k) for k in evalkeys}
    v5guard = V5ProbeGuard()
    merged, syn5, syn5_drop = _apply_syn5(
        v4_train, args.synthetic_v5, held_all, evalkeys_dh, evaltexts, v5guard, args.seed)
    v5_tokens = set()
    for r in syn5:
        v5_tokens.update(held_tokens(r["original"]))
    leak_held_v5 = sorted(v5_tokens & held_all)
    leak_exact = len({r["original"] for r in merged} & evaltexts)
    leak_probe = sum(1 for r in syn5 if not v5guard.ok(r))
    assert not leak_held_v5, f"held-out leak in v5: {leak_held_v5[:10]}"
    assert leak_exact == 0, f"exact eval leak: {leak_exact}"
    assert leak_probe == 0, f"probe leak: {leak_probe}"
    with open(O / "train.jsonl", "w") as fo:
        for r in merged:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "mode": "from_existing_v4",
        "v4_train_rows": len(v4_train),
        "v5_train_rows": len(merged),
        "synthetic_v5_kept": len(syn5),
        "synthetic_v5_dropped": dict(syn5_drop),
        "synthetic_v5_by_bucket": dict(collections.Counter(r["bucket"] for r in syn5)),
        "leak_heldout_parts_in_v5_rows": len(leak_held_v5),
        "leak_exact_text": leak_exact,
        "leak_probe_in_v5_rows": leak_probe,
    }
    json.dump(summary, open(O / "split_summary_v5.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def _merge_v4_into_existing(args, O: Path):
    v3_train = load(D / "train.jsonl")
    assert v3_train and not any(r["id"].startswith("syn4-") for r in v3_train), (
        "train.jsonl already contains syn4- rows or is empty")
    val_rows = load(D / "val.jsonl")
    test_rows = load(D / "test.jsonl")
    hw = json.load(open(D / "heldout_words.json"))
    held_all = set(hw["held_val"]) | set(hw["held_test"])
    evaltexts = {r["original"] for r in val_rows + test_rows}
    evalkeys = {group_key(t) for t in evaltexts}
    evalkeys_dh = evalkeys | {_dehyph(k) for k in evalkeys}
    pguard = ProbeGuard()
    merged, syn4, syn4_drop = _apply_syn4(
        v3_train, args.synthetic_v4, held_all, evalkeys_dh, evaltexts, pguard, args.seed)
    v4_tokens = set()
    for r in syn4:
        v4_tokens.update(held_tokens(r["original"]))
    leak_held_v4 = sorted(v4_tokens & held_all)
    leak_exact = len({r["original"] for r in merged} & evaltexts)
    assert not leak_held_v4, f"held-out leak in v4: {leak_held_v4[:10]}"
    assert leak_exact == 0, f"exact eval leak: {leak_exact}"
    with open(O / "train.jsonl", "w") as fo:
        for r in merged:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "mode": "from_existing_v3",
        "v3_train_rows": len(v3_train),
        "v4_train_rows": len(merged),
        "synthetic_v4_kept": len(syn4),
        "synthetic_v4_dropped": dict(syn4_drop),
        "synthetic_v4_by_bucket": dict(collections.Counter(r["bucket"] for r in syn4)),
        "leak_heldout_parts_in_v4_rows": len(leak_held_v4),
        "leak_exact_text": leak_exact,
        "leak_probe_in_v4_rows": sum(1 for r in syn4 if not pguard.ok(r)),
    }
    json.dump(summary, open(O / "split_summary_v4.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
