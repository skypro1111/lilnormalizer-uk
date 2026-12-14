#!/usr/bin/env python3
"""Download skypro1111/lilnormalizer-uk-dataset into data/normalizer/ and verify sha256 hashes.

Usage:
    python3 scripts/download_data.py [--out data/normalizer] [--with-synthetic]
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

EXPECTED_SHA256 = {
    "train.jsonl": "ab1ad2ff7136acef",
    "val.jsonl": "1b8e477f67b0f4a6",
    "test.jsonl": "e7863a963ff01d9a",
    "gold_spans.jsonl": "bc787055e738750c",
    "heldout_words.json": "68203b95357ab3f2",
    "disagree_v3.json": "a795633de744dacf",
    "word_morph_v3.json": "11dd5712df6ab7d0",
}


def sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default="skypro1111/lilnormalizer-uk-dataset")
    p.add_argument("--out", default="data/normalizer")
    p.add_argument("--with-synthetic", action="store_true", help="Also copy individual synthetic_v*.jsonl packs")
    a = p.parse_args()

    allow = ["splits/*", "aux_tables/*"]
    if a.with_synthetic:
        allow.append("synthetic_packs/*")

    snap = Path(snapshot_download(repo_id=a.repo, repo_type="dataset", allow_patterns=allow))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    subdirs = ["splits", "aux_tables"] + (["synthetic_packs"] if a.with_synthetic else [])
    for sub in subdirs:
        src_dir = snap / sub
        if not src_dir.exists():
            continue
        for f in sorted(src_dir.iterdir()):
            if f.is_file():
                dst = out / f.name
                shutil.copy2(f, dst)
                print(f"  -> {dst} ({dst.stat().st_size / 1e6:.2f} MB)")

    print("\nVerifying SHA-256 prefixes:")
    ok = True
    for name, want in EXPECTED_SHA256.items():
        path = out / name
        got = sha256_prefix(path) if path.exists() else "MISSING"
        status = "OK" if got == want else f"MISMATCH (want {want})"
        print(f"  {name:22s} {got}  {status}")
        if got != want:
            ok = False
    if not ok:
        raise SystemExit(1)
    print("\nAll dataset files verified.")


if __name__ == "__main__":
    main()
