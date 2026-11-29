"""One entry point for both targets.

    python deploy/orchestrator.py local --preset g --device cuda:1
    python deploy/orchestrator.py local --preset g --smoke --device cuda:1
    python deploy/orchestrator.py vast  --preset g
    python deploy/orchestrator.py vast  --preset g --dry-run
    python deploy/orchestrator.py status | logs | pull | down | stop-local
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "deploy"))
sys.path.insert(0, str(REPO / "notebooks"))

import arms as A  # noqa: E402
import local_runner as L  # noqa: E402
import vast_runner as V  # noqa: E402


def resolve_arm(args) -> dict:
    if getattr(args, "arm_file", None):
        arm = json.loads(Path(args.arm_file).read_text(encoding="utf-8"))
    else:
        arm = A.preset(args.preset)
    if getattr(args, "epochs", None):
        arm["schedule"]["epochs"] = args.epochs
    if getattr(args, "base_lr", None):
        arm["optim"]["base_lr"] = args.base_lr
    if getattr(args, "warmup", None) is not None:
        arm["schedule"]["warmup_epochs"] = args.warmup
    if getattr(args, "scheduler", None):
        arm["schedule"]["scheduler"] = args.scheduler
    if getattr(args, "min_lr", None):
        arm["schedule"]["min_lr"] = args.min_lr
    if getattr(args, "device", None) and "local" in sys.argv:
        arm["io"]["device"] = args.device
    if getattr(args, "out_dir", None):
        arm["io"]["out_dir"] = args.out_dir
    if getattr(args, "resume", None):
        target = args.resume
        if target == "auto":
            target = str(Path(arm["io"]["out_dir"]) / "last.pth")
        arm["io"]["resume"] = target
        # the checkpoint carries the weights, so don't also warm-start the decoder
        arm["io"]["init_decoder"] = None
    return arm


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CrPuOCR deploy: local or 5090 on Vast.ai")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--preset", default="g", help="g | h | b1e-4 | b1p75e-4 | b2p5e-4")
        p.add_argument("--arm-file", default=None, help="JSON file with an ARM dict (overrides --preset)")
        p.add_argument("--epochs", type=int)
        p.add_argument("--base-lr", type=float, dest="base_lr")
        p.add_argument("--warmup", type=int)
        p.add_argument("--scheduler", choices=["cosine", "linear", "constant"])
        p.add_argument("--min-lr", type=float, dest="min_lr")
        p.add_argument("--out-dir", default=None)

    p_loc = sub.add_parser("local", help="train on this machine, detached")
    common(p_loc)
    p_loc.add_argument("--device", default=None, help="cuda:0 / cuda:1")
    p_loc.add_argument("--smoke", action="store_true")
    p_loc.add_argument("--resume", nargs="?", const="auto", default=None,
                       help="continue from runs/<name>/last.pth (or an explicit path): "
                            "restores weights, Adam moments, epoch counter and best CER")
    p_loc.add_argument("--dry-run", action="store_true")
    p_loc.add_argument("--force", action="store_true", help="skip the GPU-free check")

    p_vast = sub.add_parser("vast", help="rent a 5090, train, pull results, destroy")
    common(p_vast)
    p_vast.add_argument("--max-price", type=float, default=0.85)
    p_vast.add_argument("--disk", type=int, default=None)
    p_vast.add_argument("--dataset", default="khmer106k",
                        choices=["khmer106k", "khmer1p5m"],
                        help="corpus profile: which HF repo the host downloads")

    p_vast.add_argument("--offer", type=int, default=None,
                        help="pin a specific offer id instead of searching by price")
    p_vast.add_argument("--exclude-machine", type=int, nargs="*", default=[],
                        help="machine ids to avoid (a host that stalls in 'created')")
    p_vast.add_argument("--image", default=None,
                        help="docker image (default: pytorch 2.11 cu128; a base image "
                             "boots faster and torch is installed during provisioning)")
    p_vast.add_argument("--keep", action="store_true", help="do not destroy the instance")
    p_vast.add_argument("--dry-run", action="store_true")
    p_vast.add_argument("--skip-train", action="store_true", help="provision only")

    sub.add_parser("status", help="show the tracked Vast instance")

    p_logs = sub.add_parser("logs", help="tail the remote training log")
    p_logs.add_argument("--lines", type=int, default=40)

    sub.add_parser("pull", help="copy runs/<name> back from the remote host")
    sub.add_parser("down", help="destroy the tracked instance")

    p_stop = sub.add_parser("stop-local", help="kill a local run by out-dir")
    p_stop.add_argument("--out-dir", required=True)

    args = ap.parse_args(argv)

    if args.cmd == "local":
        arm = resolve_arm(args)
        return 0 if L.launch(arm, dry_run=args.dry_run, smoke=args.smoke,
                             skip_gpu_check=args.force) else 0

    if args.cmd == "vast":
        arm = resolve_arm(args)
        V.deploy(arm, max_price=args.max_price, disk=args.disk, keep=args.keep,
                 dry_run=args.dry_run, skip_train=args.skip_train, dataset=args.dataset,
                 exclude=tuple(args.exclude_machine), image=args.image,
                 pinned_offer=args.offer)
        return 0

    if args.cmd == "status":
        st = V.load_state()
        if not st:
            print("no tracked instance (.deploy_state.json missing)")
            return 0
        print(json.dumps(st, indent=2))
        try:
            print(V.vast("show instance", str(st["instance"]), "--raw")[:600])
        except Exception as e:
            print("vastai:", e)
        return 0

    if args.cmd == "logs":
        st = V.load_state()
        print(V.ssh_cmd(st["host"], str(st["port"]),
                        f"tail -n {args.lines} {V.REMOTE}/work/logs/{st['name']}.log"))
        return 0

    if args.cmd == "pull":
        st = V.load_state()
        arm = A.preset(st["name"].split("_")[0].lower()) if "_" in st["name"] else A.preset("g")
        arm["name"] = st["name"]
        print(V.pull(st["host"], str(st["port"]), arm))
        return 0

    if args.cmd == "down":
        st = V.load_state()
        V.destroy(int(st["instance"]))
        return 0

    if args.cmd == "stop-local":
        L.stop(args.out_dir)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
