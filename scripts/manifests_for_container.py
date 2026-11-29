"""Rewrite the training manifests to POSIX paths for the Linux container.

The manifests store absolute Windows paths (D:\\khmer-datasets\\...). Inside a Linux
container those do not exist, so mount D:/khmer-datasets at /data and rewrite here.

    python scripts/manifests_for_container.py D:/khmer-datasets/filtered-1p5m
"""

from __future__ import annotations

import sys
from pathlib import Path

WIN_PREFIX = "D:"
WIN_FOLDER = "D:\\khmer-datasets"      # mounted at /data, so this part is dropped
LINUX_PREFIX = "/data"


def to_posix(path: str) -> str:
    """D:\\khmer-datasets\\a\\b.jpg -> /data/a/b.jpg (handles / and \\ separators)."""
    for sep in ("\\", "/"):
        folder = WIN_FOLDER.replace("\\", sep)
        if path.lower().startswith(folder.lower()):
            return LINUX_PREFIX + path[len(folder):].replace("\\", "/")
    return path


def convert(src: Path) -> tuple[Path, int]:
    dst = src.with_name(src.stem + "_posix" + src.suffix)
    kept = 0
    with src.open(encoding="utf-8", newline="") as f, dst.open("w", encoding="utf-8", newline="") as g:
        for line in f:
            if "\t" not in line:
                g.write(line)          # header row
                continue
            path, _, label = line.partition("\t")
            path = to_posix(path)
            g.write(f"{path}\t{label}")
            kept += 1
    return dst, kept


def main() -> int:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "D:/khmer-datasets/filtered-1p5m")
    for src in sorted(folder.glob("*.tsv")):
        if src.stem.endswith("_posix"):
            continue
        dst, n = convert(src)
        print(f"{src.name}: {n:,} rows -> {dst.name}")

    sample = folder / "train_1p24m_posix.tsv"
    if sample.is_file():
        with sample.open(encoding="utf-8") as f:
            f.readline()
            first = f.readline().split("\t")[0]
        host_path = Path("D:" + first[len(LINUX_PREFIX):]) if first.startswith(LINUX_PREFIX) else None
        print(f"sample path: {first}")
        if host_path is not None:
            print(f"exists on host: {host_path.exists()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
