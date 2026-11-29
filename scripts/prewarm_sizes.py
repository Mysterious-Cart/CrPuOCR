"""Pre-warm runs/image_sizes_cache.json in parallel.

`load_sizes()` in train.py measures image dimensions one file at a time, which is
fine for 100k lines and takes ~30 min for 1.24M. This does the same work with a
process pool so the epoch starts immediately.

The cache format is exactly train.py's: {manifest_path_string: [height, width]}.

    python scripts/prewarm_sizes.py --manifest D:/khmer-datasets/filtered-1p5m/train_1p24m.tsv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CACHE = Path(__file__).resolve().parents[1] / "runs" / "image_sizes_cache.json"


def _measure(path: str):
    from PIL import Image
    try:
        with Image.open(path) as im:
            return path, [im.height, im.width]
    except Exception:  # noqa: BLE001 — trainer drops these anyway
        return path, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--workers", type=int, default=min(16, (os.cpu_count() or 4)))
    args = ap.parse_args()

    csv.field_size_limit(10_000_000)
    paths: list[str] = []
    with open(args.manifest, encoding="utf-8", newline="") as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            if row.get("image"):
                paths.append(row["image"])

    cache: dict[str, list[int]] = {}
    if Path(args.cache).exists():
        cache = json.loads(Path(args.cache).read_text(encoding="utf-8"))
    missing = [p for p in paths if p not in cache]
    print(f"manifest {len(paths):,} | cached {len(paths) - len(missing):,} | "
          f"to measure {len(missing):,}", flush=True)
    if not missing:
        print("nothing to do")
        return 0

    done = bad = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for path, size in pool.map(_measure, missing, chunksize=512):
            done += 1
            if size is None:
                bad += 1
            else:
                cache[path] = size
            if done % 100_000 == 0:
                print(f"  {done:,}/{len(missing):,} (unreadable {bad})", flush=True)

    Path(args.cache).parent.mkdir(parents=True, exist_ok=True)
    Path(args.cache).write_text(json.dumps(cache), encoding="utf-8")
    print(f"cache now {len(cache):,} entries; {done:,} measured, {bad:,} unreadable",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
