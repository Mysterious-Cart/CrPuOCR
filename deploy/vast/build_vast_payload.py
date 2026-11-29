"""Build the Vast.ai payload for the A2 + xattn0.3 + AdamW 0.05 arm.

Produces, in C:/Users/soeng/crpucocr-bundle:
  code.tgz        the repo source (train.py carries --optimizer and --repetition-penalty)
  data_subset.tgz subset/{train.tsv,dev.tsv,img/...} with subset-relative paths
  best.pth        unchanged (Netra L10_5e5 decoder init)

Why not pull from HF: crpucocr-bilingual holds only the Latin extras and manifests;
the packaged Khmer images (the ones these manifests reference) were never uploaded,
so the 2.69 GB has to travel from this machine.

Run:  python build_vast_payload.py
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

BUNDLE = Path("C:/Users/soeng/crpucocr-bundle")
REPO = Path("C:/Users/soeng/Documents/Projects/CrPuOCR")
PKG = "D:/khmer-datasets/bilingual-package/"
TRAIN = "D:/khmer-datasets/bilingual-filtered/train_106k_khmer.tsv"
DEV = "D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv"

csv.field_size_limit(10 ** 9)


def rel(p: str) -> str:
    """Manifest paths mix backslashes and forward slashes; normalise to the part
    below bilingual-package/ so the same string works as a tar path and a URL."""
    p = p.replace("\\", "/")
    marker = "bilingual-package/"
    if marker not in p:
        raise ValueError(f"unexpected image path: {p}")
    return p.split(marker, 1)[1]


def stage_one(manifest: str, out_tsv: Path, seen: dict[str, str]) -> int:
    n = 0
    with open(manifest, newline="", encoding="utf-8") as f, open(out_tsv, "w", newline="", encoding="utf-8") as w:
        r = csv.DictReader(f, delimiter="\t")
        wr = csv.writer(w, delimiter="\t", lineterminator="\n")
        wr.writerow(["image", "text"])
        for row in r:
            src = row["image"]
            rid = rel(src)
            # one flat-ish tree: img/<source-path>/<file>, collision-free by construction
            dst_rel = "img/" + rid.split("images/khmer/", 1)[-1]
            if dst_rel not in seen:
                seen[dst_rel] = src.replace("\\", "/")
            wr.writerow([dst_rel, row["text"]])
            n += 1
    return n


def main() -> int:
    staging = BUNDLE / "subset"
    if staging.exists():
        print("removing old staging dir")
        shutil.rmtree(staging)
    (staging / "img").mkdir(parents=True)

    seen: dict[str, str] = {}
    n_tr = stage_one(TRAIN, staging / "train.tsv", seen)
    n_dv = stage_one(DEV, staging / "dev.tsv", seen)
    print(f"train rows {n_tr}, dev rows {n_dv}, unique images {len(seen)}")

    total = 0
    made = 0
    for dst_rel, src in seen.items():
        dst = staging / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.link(src, dst) if True else shutil.copy2(src, dst)
            made += 1
        total += os.path.getsize(src)
    print(f"hardlinked {made} images, {total / 1e9:.2f} GB")

    # data_subset.tgz
    tgz = BUNDLE / "data_subset.tgz"
    if tgz.exists():
        tgz.unlink()
    print("writing data_subset.tgz ...")
    with tarfile.open(tgz, "w", format=tarfile.PAX_FORMAT) as t:
        t.add(staging, arcname="subset")
    print(f"  {tgz.stat().st_size / 1e9:.2f} GB")

    # code.tgz — source only
    codes = BUNDLE / "code.tgz"
    if codes.exists():
        codes.unlink()
    print("writing code.tgz ...")
    with tarfile.open(codes, "w:gz") as t:
        for item in ["scripts", "crpuc", "configs", "deploy"]:
            t.add(REPO / item, arcname=item,
                  filter=lambda ti: None if "__pycache__" in ti.name else ti)
        for f in ["requirements.txt", "README.md", "pyproject.toml"]:
            if (REPO / f).exists():
                t.add(REPO / f, arcname=f)
    print(f"  {codes.stat().st_size / 1e6:.1f} MB")

    # prove the new flags actually travelled
    with tarfile.open(codes) as t:
        member = t.extractfile("scripts/train.py").read().decode()
    for flag in ("--optimizer", "--repetition-penalty"):
        print(f"  code.tgz contains {flag}: {flag in member}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
