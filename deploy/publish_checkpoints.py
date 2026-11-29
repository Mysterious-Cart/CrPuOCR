"""Publish the run's checkpoints to a private Hugging Face repo.

GitHub refuses files over 100 MB, and this run's checkpoints are ~200 MB each, so the
weights belong on HF alongside the corpus. The repo is private; the token is read from
the user's HF cache (never passed on the command line).

    python deploy/publish_checkpoints.py --run runs/F_p16_1p24m_local
"""

from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_REPO = "Mysterious-Cart/crpucocr-checkpoints"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/F_p16_1p24m_local")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import HfApi

    run = Path(args.run)
    paths = [run / p for p in ("best.pth", "last.pth", "final.pth", "metrics.csv",
                               "train.log", "report_state.json")]
    paths = [p for p in paths if p.is_file()]
    paths += sorted(run.glob("samples_epoch*.tsv"))       # already full paths
    if not paths:
        raise SystemExit(f"nothing to publish in {run}")

    total = sum(p.stat().st_size for p in paths) / 1e6
    print(f"{len(paths)} files, {total:.0f} MB -> {args.repo}")

    api = HfApi()
    if args.dry_run:
        for p in paths:
            print(f"  {p.name}  {p.stat().st_size / 1e6:.0f} MB")
        return 0

    # Snapshot first: `last.pth` is rewritten every 300 batches while training runs, so
    # uploading the live file makes the result unverifiable (the local file changes
    # under the upload). Copy, hash the copy, upload the copy, then compare hashes.
    import hashlib
    import shutil
    import tempfile

    api.create_repo(repo_id=args.repo, repo_type="model", private=True, exist_ok=True)
    staged: list[tuple[Path, str]] = []
    with tempfile.TemporaryDirectory() as td:
        for path in paths:
            dst = Path(td) / path.name
            shutil.copy2(path, dst)
            h = hashlib.sha256()
            with dst.open("rb") as f:
                for block in iter(lambda: f.read(8 << 20), b""):
                    h.update(block)
            staged.append((dst, h.hexdigest()))

        for (dst, _), path in zip(staged, paths):
            print(f"uploading {path.name} ({dst.stat().st_size / 1e6:.0f} MB)…", flush=True)
            api.upload_file(path_or_fileobj=str(dst), path_in_repo=f"{run.name}/{path.name}",
                            repo_id=args.repo, repo_type="model")

    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    print("\nverifying remote hashes:")
    all_ok = True
    for (_, local_sha), path in zip(staged, paths):
        meta = get_hf_file_metadata(hf_hub_url(args.repo, f"{run.name}/{path.name}",
                                               repo_type="model"))
        remote = (meta.etag or "").strip('"')
        big = (meta.size or 0) > (10 << 20)    # LFS objects carry the sha256 as etag
        ok = (remote == local_sha) if big else (meta.size == path.stat().st_size)
        all_ok &= ok
        print(f"  {path.name:28s} {'sha256 MATCH' if ok else 'MISMATCH'}"
              f"{'' if big else ' (size only)'}")
    print("ALL VERIFIED" if all_ok else "VERIFICATION FAILED")

    # a README so the repo explains itself on a fresh machine
    readme = (
        f"# CrPuOCR checkpoints — {run.name}\n\n"
        f"Private training artefacts for the Khmer line recognizer. Not weights to reuse\n"
        f"blindly: `last.pth` carries model + Adam moments + epoch/step, so training\n"
        f"resumes exactly (see `docs/RESUME.md` in the code repo).\n\n"
        f"```\n"
        f"hf download {args.repo} --repo-type model --include \"{run.name}/*\" --local-dir .\n"
        f"```\n"
    )
    api.upload_file(path_or_fileobj=readme.encode(), path_in_repo="README.md",
                    repo_id=args.repo, repo_type="model")
    print(f"done: https://huggingface.co/{args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
