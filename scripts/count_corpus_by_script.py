"""Count the corpus by script, per source, so 'Khmer data' is a measured number.

Every dataset under D:/khmer-datasets/extracted carries a ``labels.txt`` of
``relative/path<TAB>text``. This walks them and buckets each line with the same
classifier the dev split uses:

    khmer        >=90% of characters in the Khmer block
    latin_heavy  >=70% ASCII letters        <- what we want to EXCLUDE
    mixed        anything else (Khmer text with Latin names/numbers)

The distinction that matters: a line with a Latin product name inside Khmer text is
still Khmer training data; a pure English line is not.

Usage
    python scripts/count_corpus_by_script.py
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from split_dev_by_script import classify            # noqa: E402

ROOT = Path("D:/khmer-datasets/extracted")


def main() -> int:
    files = sorted(p for p in ROOT.glob("*/*/labels.txt")
                   if "__MACOSX" not in p.parts)
    files += sorted(p for p in ROOT.glob("*/labels.txt") if p not in files)

    rows, totals = [], Counter()
    for f in files:
        counts = Counter()
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                rel, _, text = line.partition("\t")
                if not text.strip():
                    continue
                counts[classify(text)] += 1
        if not counts:
            continue
        # the source is the dataset folder above labels.txt
        src = f.parent.name
        rows.append((src, sum(counts.values()), counts))

    rows.sort(key=lambda r: -r[1])
    print(f"{'source':38} {'total':>10} {'khmer':>10} {'mixed':>10} {'latin':>10}")
    print("-" * 82)
    for src, total, c in rows:
        print(f"{src[:38]:38} {total:>10,} {c['khmer']:>10,} {c['mixed']:>10,} {c['latin_heavy']:>10,}")
        totals.update(c)

    print("-" * 82)
    t = sum(totals.values())
    print(f"{'TOTAL':38} {t:>10,} {totals['khmer']:>10,} {totals['mixed']:>10,} {totals['latin_heavy']:>10,}")
    print()
    print(f"Khmer-only lines:            {totals['khmer']:>10,}")
    print(f"Khmer + mixed (contains Khmer): {totals['khmer'] + totals['mixed']:>10,}")
    print(f"Latin-heavy (to exclude):    {totals['latin_heavy']:>10,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
