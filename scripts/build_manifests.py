"""Build train/dev/eval manifests from D:\\khmer-datasets.

Produces TSV manifests with `image` and `text` columns at the paths named in
configs/config.yaml. Native resolutions are recorded alongside so the bucketing
sampler can group by token cost without opening every image at train time.

Usage:
    python scripts/build_manifests.py [--config configs/config.yaml]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from crpuc.config import load_config  # noqa: E402
from crpuc.data.manifest import LineSample, read_manifest, write_manifest  # noqa: E402


def annotate_sizes(samples: list[LineSample]) -> list[tuple[LineSample, int, int]]:
    out = []
    missing = 0
    for s in samples:
        p = Path(s.image_path)
        if not p.exists():
            missing += 1
            continue
        try:
            with Image.open(p) as im:
                w, h = im.size
        except Exception:
            missing += 1
            continue
        out.append((s, h, w))
    if missing:
        print(f"  skipped {missing} unreadable/missing images")
    return out


def write_with_sizes(path: Path, rows: list[tuple[LineSample, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["image", "text", "source", "height", "width"])
        for s, h, width in rows:
            w.writerow([s.image_path, s.text, s.source, h, width])
    print(f"  wrote {len(rows)} rows -> {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    print("CrPuOCR manifest builder")
    print(f"  hf_root: {cfg.data.hf_root}")

    train_src = Path(cfg.data.hf_root) / "netra-runs/data/real_train.tsv"
    if not train_src.exists():
        print(f"ERROR: {train_src} not found")
        return 1

    samples = read_manifest(train_src)
    print(f"  real_train: {len(samples)} rows")

    # Deterministic 90/10 split, seed from config
    import random

    random.seed(cfg.train.seed)
    idx = list(range(len(samples)))
    random.shuffle(idx)
    cut = int(len(idx) * 0.9)
    train_idx, dev_idx = set(idx[:cut]), set(idx[cut:])

    train_rows = annotate_sizes([s for i, s in enumerate(samples) if i in train_idx])
    dev_rows = annotate_sizes([s for i, s in enumerate(samples) if i in dev_idx])

    write_with_sizes(ROOT / cfg.data.train_manifest, train_rows)
    write_with_sizes(ROOT / cfg.data.dev_manifest, dev_rows)

    print("\nEval manifests are built from their own sources when present;")
    print("see docs/superpowers/specs/2026-11-23-crpucocr-design.md §5.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
