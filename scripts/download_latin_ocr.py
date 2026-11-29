"""Download Latin-script OCR training data to D:/khmer-datasets/latin-ocr/.

Every dataset here is either CC BY 4.0 or MIT (verified 2026-11-26). Sizes are
deliberately capped: the NVIDIA English split alone is ~670 GB, so a handful of
HDF5 shards is downloaded instead of the full corpus -- one shard is ~10.6 GB and
holds ~29k synthetic document pages, which is far more line crops than we need to
test the domain gap.

Usage
    python scripts/download_latin_ocr.py              # default caps
    python scripts/download_latin_ocr.py --nvidia 2   # 2 shards (~21 GB)
    python scripts/download_latin_ocr.py --only sroie
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path("D:/khmer-datasets/latin-ocr")

SROIE = ("jsdnrs/ICDAR2019-SROIE", ["data/train-00000-of-00001.parquet",
                                   "data/test-00000-of-00001.parquet"])
NVIDIA_EN = ("nvidia/OCR-Synthetic-Multilingual-v1", "en/train/train_{i:03d}.h5")
KHMER_EN = ("mrrtmob/khmer_english_ocr_image_line", "data/train-{i:05d}.parquet")


def fetch(repo: str, files: list[str], dest: Path) -> int:
    from huggingface_hub import hf_hub_download

    dest.mkdir(parents=True, exist_ok=True)
    ok = 0
    for f in files:
        try:
            p = hf_hub_download(repo, f, repo_type="dataset", local_dir=str(dest))
            print(f"  ok   {f}  ->  {Path(p).stat().st_size / 1e9:.2f} GB", flush=True)
            ok += 1
        except Exception as e:                      # keep going, one file is not fatal
            print(f"  FAIL {f}: {type(e).__name__}: {e}", flush=True)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nvidia", type=int, default=1, help="number of en/train HDF5 shards")
    ap.add_argument("--khmer-en", type=int, default=4, help="number of mrrtmob parquet shards")
    ap.add_argument("--only", choices=["sroie", "nvidia", "khmer_en"], default=None)
    args = ap.parse_args()

    ROOT.mkdir(parents=True, exist_ok=True)
    plan = {
        "sroie":     lambda: fetch(SROIE[0], SROIE[1], ROOT / "sroie"),
        "nvidia":    lambda: fetch(NVIDIA_EN[0],
                                   [NVIDIA_EN[1].format(i=i) for i in range(args.nvidia)],
                                   ROOT / "nvidia_en"),
        "khmer_en":  lambda: fetch(KHMER_EN[0],
                                   [KHMER_EN[1].format(i=i) for i in range(1, args.khmer_en + 1)],
                                   ROOT / "khmer_english_lines"),
    }
    total = 0
    for name, run in plan.items():
        if args.only and name != args.only:
            continue
        print(f"=== {name} -> {ROOT / name}", flush=True)
        total += run()
    print(f"=== done: {total} files under {ROOT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
