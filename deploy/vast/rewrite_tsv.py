#!/usr/bin/env python3
"""Rewrite CrPuOCR manifest image paths for a Linux box.

Manifests mix three path flavours for the SAME corpus:

    D:\\khmer-datasets\\extracted\\SoyVitou\\KHOB-LEVEL2\\images\\x.jpg   (Windows)
    /mnt/d/khmer-datasets/extracted/SoyVitou/KHOB-LEVEL2/images/x.jpg   (WSL)
    /workspace/corpus/SoyVitou/KHOB-LEVEL2/images/x.jpg                (remote)

All of them collapse to  <root>/<Set>/<subset>/images/<file>, so the mapping is
lossless: keep everything after '/extracted/' and re-prefix it.

    python deploy/vast/rewrite_tsv.py --root /workspace/corpus data/train_mix.tsv
    python deploy/vast/rewrite_tsv.py --check --source-root /d/khmer-datasets data/train_mix.tsv

--check reports how many referenced images are actually missing on disk, and
writes nothing. Run it BEFORE paying for a GPU: a manifest with dangling paths
fails on epoch 1, not at upload time.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

MARKER = "/extracted/"


def to_relative(raw: str) -> str | None:
    """Return '<Set>/.../images/<file>' or None if the path is unrecognisable."""
    p = raw.strip().replace("\\", "/")
    idx = p.find(MARKER)
    if idx != -1:
        return p[idx + len(MARKER):]
    # already relative?
    if not p.startswith("/") and ":" not in p:
        return p
    return None


def local_candidates(rel: str) -> list[str]:
    """Places the corpus may live on this machine, in probe order."""
    return [
        f"D:/khmer-datasets/extracted/{rel}",
        f"/d/khmer-datasets/extracted/{rel}",
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifests", nargs="+", type=Path)
    ap.add_argument("--root", default="/workspace/corpus",
                    help="prefix used on the remote box")
    ap.add_argument("--check", action="store_true",
                    help="verify images exist locally; write nothing")
    ap.add_argument("--in-place", action="store_true",
                    help="overwrite the manifest instead of writing <name>.remote.tsv")
    args = ap.parse_args()

    grand_missing = 0
    for mf in args.manifests:
        if not mf.exists():
            print(f"skip (missing): {mf}")
            continue
        with mf.open(newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        if not rows:
            print(f"skip (empty): {mf}")
            continue

        field = "image" if "image" in rows[0] else next(iter(rows[0]))
        missing, unmapped, out = 0, 0, []
        for r in rows:
            rel = to_relative(r[field])
            if rel is None:
                unmapped += 1
                continue
            if args.check:
                if not any(os.path.exists(c) for c in local_candidates(rel)):
                    missing += 1
            r[field] = f"{args.root.rstrip('/')}/{rel}"
            out.append(r)

        if args.check:
            total = len(rows)
            print(f"{mf.name}: {total} rows, {missing} missing on disk, "
                  f"{unmapped} unmapped  ({100.0 * (total - missing) / total:.1f}% resolvable)")
            grand_missing += missing
            continue

        dest = mf if args.in_place else mf.with_suffix(".remote.tsv")
        with dest.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
            w.writeheader()
            w.writerows(out)
        print(f"{mf.name} -> {dest.name}  ({len(out)} rows, {unmapped} unmapped)")

    return 1 if (args.check and grand_missing) else 0


if __name__ == "__main__":
    sys.exit(main())
