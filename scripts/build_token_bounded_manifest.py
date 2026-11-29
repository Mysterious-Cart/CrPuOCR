"""Sample a manifest whose targets fit the decoder's 512-entry positional table.

The decoder's positional embedding is a fixed nn.Parameter of max_len=512. A line
whose cluster-token count exceeds that cannot be trained on at all - the forward
pass raises a size mismatch. The original 105,868-line mix happened to contain no
such lines; the full Khmer corpus does (long paragraph-style crops).

This samples from a source manifest, keeps only rows whose image exists and whose
tokenised target is <= --max-tokens, and stops at --n rows.

Usage
    python scripts/build_token_bounded_manifest.py \
        --source D:/khmer-datasets/bilingual-package/train_khmer.tsv \
        --out    D:/khmer-datasets/bilingual-filtered/train_106k_khmer.tsv \
        --n 106000 --max-tokens 500
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crpuc.data.manifest import LineSample, read_manifest  # noqa: E402
from crpuc.tokenizer import ClusterTokenizer        # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=106000)
    ap.add_argument("--max-tokens", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--candidates", type=int, default=0,
                    help="pool size to draw from (default 1.6x n)")
    ap.add_argument("--root", default=None,
                    help="prefix applied to relative image paths, so the output manifest "
                         "is absolute and does not depend on the trainer's cwd. The 1.5M "
                         "corpus ships paths like 'SoyVitou/.../0.jpg' relative to its "
                         "extraction root; pass --root <extraction dir>.")
    ap.add_argument("--no-header", action="store_true",
                    help="the source TSV has no header row (the 1.5M train.tsv is "
                         "headerless: relative_path<TAB>label)")
    args = ap.parse_args()

    # whole-paragraph rows can exceed csv's default 131,072-character field limit;
    # without this the reader raises instead of letting us filter the row out
    csv.field_size_limit(10_000_000)

    # Parse with the SAME reader the trainer uses. Whole-paragraph rows are quoted
    # fields containing newlines; a line-based split turns one 9,828-character row
    # into hundreds of short ones, so the length filter passes it and training then
    # crashes on the decoder's 512-entry positional table.
    if args.no_header:
        # headerless source: first line is data, so read it row-wise
        samples = []
        with open(args.source, "r", encoding="utf-8", newline="") as f:
            for row in csv.reader(f, delimiter="\t"):
                if len(row) >= 2 and row[0] and row[1]:
                    samples.append(LineSample(image_path=row[0], text=row[1]))
    else:
        samples = read_manifest(args.source)
    print(f"source rows: {len(samples):,}")

    if args.root:
        root = Path(args.root)
        samples = [
            LineSample(image_path=s.image_path if Path(s.image_path).is_absolute()
                       else str(root / s.image_path), text=s.text, source=s.source)
            for s in samples
        ]
        print(f"root prefix applied: {root}")

    pool_n = args.candidates or int(args.n * 1.6)
    rng = random.Random(args.seed)
    pool = rng.sample(samples, min(pool_n, len(samples)))

    tok = ClusterTokenizer()
    kept, too_long, missing = [], 0, 0
    for s in pool:
        if not s.text or not s.text.strip():
            continue
        if len(tok.encode(s.text)) > args.max_tokens:
            too_long += 1
            continue
        if not Path(s.image_path).exists():
            missing += 1
            continue
        kept.append(s)
        if len(kept) >= args.n:
            break

    if len(kept) < args.n:
        print(f"WARNING: only {len(kept):,} rows passed (wanted {args.n:,}); "
              f"increase --candidates")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["image", "text"])
        for s in kept:
            w.writerow([s.image_path, s.text])

    print(f"pool {len(pool):,} | kept {len(kept):,} | too long {too_long:,} "
          f"({100 * too_long / max(1, len(pool)):.1f}%) | missing {missing:,}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
