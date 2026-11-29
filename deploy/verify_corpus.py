"""Verify the 1.5M corpus parts against SHA256SUMS and re-fetch anything corrupt.

Hugging Face's CDN occasionally serves a truncated LFS blob; `snapshot_download`
does not notice, and `cat parts | tar` then produces a corrupt archive an hour
later. This checks every part and re-downloads only the bad ones.

    python deploy/verify_corpus.py /workspace/crpucocr/work/data --repo Mysterious-Cart/crpucocr-khmer-1p5m
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path


def sha256(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_sums(path: Path) -> dict[str, str]:
    sums = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            sums[parts[1].lstrip("*")] = parts[0]
    return sums


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--repo", default="Mysterious-Cart/crpucocr-khmer-1p5m")
    ap.add_argument("--passes", type=int, default=3)
    args = ap.parse_args()

    root = Path(args.root)
    sums = read_sums(root / "SHA256SUMS")
    print(f"{len(sums)} files in SHA256SUMS", flush=True)

    from huggingface_hub import hf_hub_download

    for attempt in range(1, args.passes + 1):
        bad = []
        for name, want in sums.items():
            p = root / name
            if not p.is_file():
                bad.append(name)
                continue
            got = sha256(p)
            if got != want:
                bad.append(name)
                print(f"  MISMATCH {name}: {got[:12]} != {want[:12]}", flush=True)
        if not bad:
            print(f"SHA-OK all {len(sums)} files verified (pass {attempt})", flush=True)
            return 0
        print(f"pass {attempt}: re-downloading {len(bad)} bad part(s): {bad}", flush=True)
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        for name in bad:
            hf_hub_download(repo_id=args.repo, filename=name, repo_type="dataset",
                            local_dir=str(root), force_download=True)
    print("SHA-FAIL: corrupt parts remain after retries", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
