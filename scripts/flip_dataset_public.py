"""Flip the published dataset repo to public and refresh its provenance card."""
from __future__ import annotations

from pathlib import Path

from huggingface_hub import HfApi

REPO = "Mysterious-Cart/crpucocr-100k"

CARD = """# CrPuOCR 100K corpus

Training-ready Khmer **line** corpus used for the CrPuOCR native-resolution recognizer.

## Contents

| file | what |
|---|---|
| `data.tgz` | full image tree — 108,845 images, 1.7 GB uncompressed (`crpuocr-data/extracted/...`) |
| `train_mix.tsv` | training manifest, 105,868 lines (85,000 synthetic + 20,868 real) |
| `dev.tsv` | dev split, 2,977 real lines |

Manifest paths are `/mnt/d/khmer-datasets/...`; rewrite the prefix after extracting:

```bash
sed "s#/mnt/d/khmer-datasets#/path/to/crpuocr-data#g" train_mix.tsv > train_local.tsv
```

## Licence and provenance — read this before using

This corpus is a **derivative** of:

- **WildKhmerST** (ICDAR 2025) — licensed for **non-commercial research only**
- **KhmerSynthetic1M** (`SoyVitou/KhmerSynthetic1M`)
- KHOB / real scan material

Because the WildKhmerST terms propagate, treat this dataset as **research and
non-commercial use only**. It is published for reproducibility of the CrPuOCR results,
not as a redistributable commercial asset. If you need a commercially clear corpus,
build one from commercially licensed sources.

## Composition

- 80.3% synthetic / 19.7% real by line count
- median 320 tokens per line at patch 8, p90 1,330 (native resolution, never resized)
- 0.11% of lines exceed the 2,048-token budget and are truncated by the model
"""


def main() -> int:
    api = HfApi()
    api.update_repo_settings(repo_id=REPO, repo_type="dataset", private=False)
    print("visibility: public")
    p = Path("C:/Users/soeng/crpucocr-bundle/README_dataset.md")
    p.write_text(CARD, encoding="utf-8")
    api.upload_file(path_or_fileobj=str(p), path_in_repo="README.md",
                    repo_id=REPO, repo_type="dataset")
    print(f"card updated: https://huggingface.co/datasets/{REPO}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
