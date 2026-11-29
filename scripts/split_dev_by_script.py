"""Split a manifest into script buckets so CER can be reported per script.

Aggregate CER hides which script is failing: a model that reads Khmer at 15% but
emits garbage for Latin still looks mediocre overall, and a model with terrible
Khmer but perfect English numbers can look "fine". Filling English labels in from
an English-heavy corpus makes that worse, not better.

Buckets
    khmer        >=90% of characters in the Khmer block
    latin_heavy  >=70% ASCII letters (the bucket that measures English quality)
    mixed        anything else -- Khmer text with Latin names, URLs, numbers

Usage
    python scripts/split_dev_by_script.py data/dev_wsl.tsv outdir/
"""

from __future__ import annotations

import sys
from pathlib import Path

KHMER_LO, KHMER_HI = 0x1780, 0x17FF

KHMER_MIN = 0.90
LATIN_MIN = 0.70


def classify(text: str) -> str:
    """Bucket a line by the dominant script of its non-space characters."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return "mixed"
    khm = sum(1 for c in chars if KHMER_LO <= ord(c) <= KHMER_HI)
    lat = sum(1 for c in chars if ("a" <= c <= "z") or ("A" <= c <= "Z"))
    if khm / len(chars) >= KHMER_MIN:
        return "khmer"
    if lat / len(chars) >= LATIN_MIN:
        return "latin_heavy"
    return "mixed"


def main(src: str, outdir: str) -> int:
    src_path = Path(src)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    lines = src_path.read_text(encoding="utf-8").splitlines()
    if not lines:
        print(f"empty manifest: {src_path}")
        return 1

    header = lines[0]
    body = [ln for ln in lines[1:] if ln.strip()]

    buckets: dict[str, list[str]] = {"khmer": [], "latin_heavy": [], "mixed": []}
    for ln in body:
        cols = ln.split("\t")
        text = cols[1] if len(cols) > 1 else ""
        buckets[classify(text)].append(ln)

    for name, rows in buckets.items():
        p = out / f"dev_{name}.tsv"
        # binary newline: the data loader reads CRLF manifests fine, but these are
        # regenerated often and lf keeps diffs readable
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(header + "\n")
            f.writelines(r + "\n" for r in rows)
        print(f"  {name:12} {len(rows):5} lines -> {p}")

    total = sum(len(v) for v in buckets.values())
    print(f"  {'total':12} {total:5} lines (from {len(body)})")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
