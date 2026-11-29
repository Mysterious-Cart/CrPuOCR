"""Build a training manifest from whatever SynthTIGER images are on disk.

gt.txt has 10,000,000 rows; checking os.path.exists() per row would be 10M stat
calls. Instead we walk the extracted tree once (tens of thousands of files), build
a set of relative paths, and filter gt.txt against that set in one pass.

Also reports the height distribution, because these are scene-style word crops and
their height tells us whether they can be used at our native-resolution settings.

Usage
    python scripts/build_synthtiger_manifest.py
"""

from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

ROOT = Path("D:/khmer-datasets/latin-ocr/synthtiger_sample/synthtiger_v1.1")
GT = Path("D:/khmer-datasets/latin-ocr/synthtiger_v1.1/gt.txt")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--gt", type=Path, default=GT)
    ap.add_argument("--probe", type=int, default=400, help="images to measure")
    args = ap.parse_args()

    if not args.root.exists():
        print(f"missing image root: {args.root}")
        return 2

    have = {p.relative_to(args.root).as_posix()
            for p in args.root.rglob("*.jpg")}
    print(f"images on disk: {len(have):,}")

    rows, seen = [], 0
    for line in args.gt.read_text(encoding="utf-8", errors="replace").splitlines():
        seen += 1
        rel, _, text = line.partition("\t")
        if rel in have and text.strip():
            rows.append((rel, text))

    out = args.root.parent / "manifest.tsv"
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("image\ttext\n")
        for rel, text in rows:
            fh.write(f"{args.root / rel}\t{text}\n")

    print(f"gt rows scanned: {seen:,}")
    print(f"manifest rows:   {len(rows):,}  ->  {out}")

    from PIL import Image
    step = max(1, len(rows) // args.probe)
    hs, ws = [], []
    for rel, _ in rows[::step][:args.probe]:
        with Image.open(args.root / rel) as im:
            ws.append(im.width)
            hs.append(im.height)
    if hs:
        hs.sort(); ws.sort()
        q = lambda v, p: v[min(len(v) - 1, int(len(v) * p))]
        print(f"height p10/med/p90: {q(hs,.1)} / {st.median(hs):.0f} / {q(hs,.9)}")
        print(f"width  p10/med/p90: {q(ws,.1)} / {st.median(ws):.0f} / {q(ws,.9)}")
        print(f"height >=40px: {sum(1 for h in hs if h >= 40) / len(hs):.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
