"""Extract a random SAMPLE of SynthTIGER images instead of all 10 million.

The v1.1 archive holds 10,001,003 files (40 GB uncompressed). Extracting all of them
takes hours of NTFS churn and leaves training to random-access 10M tiny JPEGs. We
need ~100-200k Latin word/line crops, so this pulls a random subset.

`gt.txt` lines are already `image_path<TAB>text`, so the output manifest is the
training manifest -- no conversion step.

Filenames are fed to `unzip -@` (read list from stdin) rather than through argv,
which keeps batches well under any command-line length limit, and avoids building
a 10M-entry dict in Python.

Usage
    python scripts/extract_synthtiger_sample.py --n 200000
    python scripts/extract_synthtiger_sample.py --n 300 --out D:/tmp/st_test   # smoke
"""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ZIP = Path("D:/khmer-datasets/latin-ocr/synthtiger_v1.1.zip")
GT = Path("D:/khmer-datasets/latin-ocr/synthtiger_v1.1/gt.txt")
OUT = Path("D:/khmer-datasets/latin-ocr/synthtiger_sample")
ROOT = "synthtiger_v1.1"
TAR = "C:/Windows/System32/tar.exe"   # bsdtar: handles zip + -T
BATCH = 5000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--zip", type=Path, default=ZIP)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not GT.exists():
        print(f"missing gt.txt: {GT}")
        return 2
    args.out.mkdir(parents=True, exist_ok=True)

    rows = GT.read_text(encoding="utf-8", errors="replace").splitlines()
    rows = [r for r in rows if "\t" in r]
    print(f"gt.txt rows: {len(rows):,}")

    random.seed(args.seed)
    k = min(args.n, len(rows))
    picked = random.sample(rows, k)
    print(f"sampling {k:,} -> {args.out}")

    want = [r.split("\t", 1)[0] for r in picked]
    done = 0
    for i in range(0, len(want), BATCH):
        chunk = want[i:i + BATCH]
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                         encoding="utf-8") as fh:
            fh.write("\n".join(f"{ROOT}/{p}" for p in chunk) + "\n")
            listfile = fh.name
        # bsdtar reads the member list from a file (-T); the unzip shipped with
        # git-bash has no -@ (list from stdin), and GNU tar cannot read zip.
        subprocess.run([TAR, "-xf", str(args.zip), "-C", str(args.out), "-T", listfile],
                       check=False)
        done += len(chunk)
        print(f"  {done:,}/{k:,}", flush=True)

    man = args.out / "manifest.tsv"
    with open(man, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("image\ttext\n")
        for r in picked:
            rel, text = r.split("\t", 1)
            fh.write(f"{args.out / ROOT / rel}\t{text}\n")
    print(f"manifest: {man}  ({k:,} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
