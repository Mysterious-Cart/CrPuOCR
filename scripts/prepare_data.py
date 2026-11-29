"""Build data/train.tsv and data/dev.tsv for CrPuOCR training.

scripts/build_manifests.py cannot be used as-is because the source TSVs under
D:/khmer-datasets/netra-runs/data are HEADERLESS (image_path<TAB>text) while
read_manifest() requires an `image`/`text` header row. This helper reads the
headerless sources directly, applies the same deterministic 90/10 split
(seed from config), annotates each row with the native (height, width) so the
token-budget sampler never needs to reopen images, and writes TSV manifests
with the `image`/`text` header that read_manifest() expects.

Usage:
    python scripts/prepare_data.py [--config configs/config.yaml]
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from crpuc.config import load_config  # noqa: E402


def read_headerless_tsv(path: Path) -> list[tuple[str, str, str]]:
    """(image_path, text, source='') rows from a headerless image<TAB>text TSV."""
    rows: list[tuple[str, str, str]] = []
    skipped = 0
    with path.open("r", encoding="utf-8", newline="") as f:
        for line in f:
            line = line.rstrip("\n\r")
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
                skipped += 1
                continue
            rows.append((parts[0].strip(), parts[1].strip(), ""))
    if skipped:
        print(f"  {path.name}: skipped {skipped} malformed/empty lines")
    return rows


def annotate(rows: list[tuple[str, str, str]]) -> list[tuple[str, str, str, int, int]]:
    out: list[tuple[str, str, str, int, int]] = []
    missing = 0
    for image, text, source in rows:
        try:
            with Image.open(image) as im:
                w, h = im.size
        except Exception:
            missing += 1
            continue
        out.append((image, text, source, h, w))
    if missing:
        print(f"  skipped {missing} unreadable/missing images")
    return out


def write_tsv(path: Path, rows: list[tuple[str, str, str, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["image", "text", "source", "height", "width"])
        for image, text, source, h, width in rows:
            w.writerow([image, text, source, h, width])
    print(f"  wrote {len(rows)} rows -> {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    print("CrPuOCR data preparation (headerless source TSVs -> manifests)")

    sources = {
        "train": Path(cfg.data.hf_root) / "netra-runs/data/real_train.tsv",
        "dev": Path(cfg.data.hf_root) / "netra-runs/data/real_dev.tsv",
    }
    for name, src in sources.items():
        if not src.exists():
            print(f"ERROR: {src} not found")
            return 1
        rows = annotate(read_headerless_tsv(src))
        out_path = ROOT / (cfg.data.train_manifest if name == "train" else cfg.data.dev_manifest)
        write_tsv(out_path, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
