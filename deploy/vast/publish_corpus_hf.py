"""Publish the 106k Khmer corpus bundle to HF once, so GPU instances pull it fast.

Context: the corpus is 2.86 GB and this box uploads at ~2 MB/s, so pushing it
directly to a rented instance means ~25 min of billed GPU time doing nothing -
and the transfer kept breaking and taking the container down with it. Uploading
once here (private repo) turns every future run into a 2-3 minute datacenter
download.

Resumable: huggingface_hub retries per chunk, and re-running this script picks up
from the repo state rather than restarting from zero.
"""

from __future__ import annotations

import os
import sys
import time

from huggingface_hub import HfApi, create_repo

REPO = "Mysterious-Cart/crpucocr-khmer-106k"
FILE = r"C:/Users/soeng/crpucocr-bundle/data_subset.tgz"
LOG = r"C:/Users/soeng/crpucocr-bundle/hf_upload.log"


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> int:
    size = os.path.getsize(FILE)
    log(f"file {size / 1e9:.2f} GB; repo {REPO}")

    api = HfApi()
    who = api.whoami()
    log(f"authed as {who.get('name')}")

    create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    log("repo ready (private)")

    api.upload_file(
        path_or_fileobj=FILE,
        path_in_repo="data_subset.tgz",
        repo_id=REPO,
        repo_type="dataset",
        commit_message="106k Khmer line crops (train+dev) with manifests",
    )
    log("upload finished")

    info = api.repo_info(REPO, repo_type="dataset", files_metadata=True)
    for s in info.siblings:
        log(f"  {s.rfilename}  {(s.size or 0) / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
