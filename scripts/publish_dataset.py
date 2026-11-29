"""Publish the CrPuOCR 100K corpus to a PRIVATE HuggingFace dataset repo.

Uploads the training-ready tarball plus the manifests and a provenance card, so any
rented instance can pull it at datacentre speed instead of pushing 1.6 GB through the
local uplink.

Run (after `hf auth login`):
    python scripts/publish_dataset.py --repo <user>/crpucocr-100k [--dry-run]

Licensing note carried in the README: the corpus is derived from WildKhmerST
(research/non-commercial) and KhmerSynthetic1M, so the repo must stay private and
research-only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi, create_repo, whoami

BUNDLE = Path("C:/Users/soeng/crpucocr-bundle")
REPO_ROOT = Path("C:/Users/soeng/Documents/Projects/CrPuOCR")

CARD = """# CrPuOCR 100K corpus (private, research only)

Training-ready Khmer line corpus used for the CrPuOCR native-resolution recognizer.

## Contents

| file | what |
|---|---|
| `data.tgz` | the full image tree — 108,845 images, 1.7 GB uncompressed (`crpuocr-data/extracted/...`) |
| `train_mix.tsv` | training manifest, 105,868 lines (85,000 synthetic + 20,868 real) |
| `dev.tsv` | dev split, 2,977 real lines (scored every epoch) |

Manifest paths inside the TSVs are `/mnt/d/khmer-datasets/...`; rewrite the prefix to
wherever `data.tgz` is extracted:

```bash
sed "s#/mnt/d/khmer-datasets#/path/to/crpuocr-data#g" train_mix.tsv > train_local.tsv
```

## Provenance and licensing

Derived from **WildKhmerST** (ICDAR 2025, non-commercial research licence) and
**KhmerSynthetic1M** (SoyVitou), plus KHOB/real scans. Because of the WildKhmerST
terms this repository is **private** and **research-only** — do not publish, redistribute,
or use it commercially.

## Composition

- 80.3% synthetic / 19.7% real by line count
- median 320 tokens per line at patch 8, p90 1,330 (native resolution, no resizing)
- 0.11% of lines exceed the 2,048-token budget and are truncated by the model
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="e.g. soengchhan/crpucocr-100k")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    try:
        me = whoami()
        print(f"authenticated as {me.get('name')}")
    except Exception as exc:  # noqa: BLE001
        print(f"not authenticated: {exc}\nRun:  hf auth login")
        return 2

    files = {
        BUNDLE / "data.tgz": "data.tgz",
        REPO_ROOT / "data" / "train_mix.tsv": "train_mix.tsv",
        REPO_ROOT / "data" / "dev_wsl.tsv": "dev.tsv",
    }
    for p in files:
        if not p.exists():
            print(f"missing: {p}")
            return 1
        print(f"  {p.name}: {p.stat().st_size/1e6:.0f} MB")

    if args.dry_run:
        print("dry run: nothing uploaded")
        return 0

    create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    api = HfApi()
    api.upload_file(path_or_fileobj=str(BUNDLE / "data.tgz"),
                    path_in_repo="data.tgz", repo_id=args.repo, repo_type="dataset")
    print("  data.tgz uploaded")
    for local, remote in list(files.items())[1:]:
        api.upload_file(path_or_fileobj=str(local), path_in_repo=remote,
                        repo_id=args.repo, repo_type="dataset")
        print(f"  {remote} uploaded")
    (BUNDLE / "README_dataset.md").write_text(CARD, encoding="utf-8")
    api.upload_file(path_or_fileobj=str(BUNDLE / "README_dataset.md"),
                    path_in_repo="README.md", repo_id=args.repo, repo_type="dataset")
    print(f"\ndone: https://huggingface.co/datasets/{args.repo} (private)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
