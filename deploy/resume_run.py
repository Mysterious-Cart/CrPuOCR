"""Resume a run from its last.pth on this machine.

    python deploy/resume_run.py --preset p16_local --epochs 20

The run is started through the same persistent path as a fresh launch: this script
builds the trainer command (same batch geometry as the preset, which must match the
run being resumed) and execs it in the foreground so the caller can background it.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "deploy"))
sys.path.insert(0, str(REPO / "notebooks"))

import arms as A  # noqa: E402
import nb_utils as U  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="p16_local")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--ckpt", default=None, help="default: runs/<name>/last.pth")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    arm = A.preset(args.preset)
    if args.epochs:
        arm["schedule"]["epochs"] = args.epochs
    if args.device:
        arm["io"]["device"] = args.device

    ckpt = Path(args.ckpt) if args.ckpt else Path(arm["io"]["out_dir"]) / "last.pth"
    if not ckpt.is_file():
        raise SystemExit(f"no checkpoint at {ckpt} — nothing to resume")

    arm["io"]["init_decoder"] = None      # weights travel in the checkpoint
    arm["io"]["resume"] = str(ckpt)
    cmd = U.build_train_cmd(arm)
    print(U.describe_arm(arm))
    print("resuming from:", ckpt)
    print(" ".join(cmd), flush=True)
    if args.dry_run:
        return 0
    return subprocess.call(cmd, cwd=str(REPO), env=dict(os.environ))


if __name__ == "__main__":
    raise SystemExit(main())
