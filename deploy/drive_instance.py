"""Drive an already-created instance: upload → provision → train → pull → destroy.

    python deploy/drive_instance.py --instance 63027610 --preset p16 --dataset khmer1p5m

Why this exists: `vastai show instance --raw` reports an `ssh_port` that does not
always match the one that actually answers (`vastai ssh-url` has it right). When the
orchestrator waits on the wrong port it never connects, so this tool resolves the
endpoint by *probing both* and then runs the remaining phases against a live box
instead of renting a new one.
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
import vast_runner as V  # noqa: E402


def resolve_endpoint(iid: int, timeout_s: int = 900) -> tuple[str, str]:
    """Probe every candidate (ip:ssh_port from the record, host:port from ssh-url)."""
    import time

    t0 = time.time()
    while time.time() - t0 < timeout_s:
        cands: list[tuple[str, str]] = []
        try:
            d = json.loads(V.vast("show instance", str(iid), "--raw"))
            inst = d[0] if isinstance(d, list) else d
            if inst.get("public_ipaddr") and inst.get("ssh_port"):
                cands.append((inst["public_ipaddr"], str(inst["ssh_port"])))
        except Exception:
            pass
        try:
            url = V.vast("ssh-url", str(iid)).strip().splitlines()[-1]
            import re
            m = re.search(r"ssh://[^@]*@([^:]+):(\d+)", url)
            if m:
                cands.append((m.group(1), m.group(2)))
        except Exception:
            pass
        for host, port in dict.fromkeys(cands):
            try:
                if "READY" in V.ssh_cmd(host, port, "echo READY", timeout=40):
                    print(f"endpoint: {host}:{port}")
                    return host, port
            except Exception as e:
                print(f"  {host}:{port} -> {str(e).splitlines()[-1][:60] if str(e) else 'failed'}")
        time.sleep(20)
    raise SystemExit(f"no working endpoint for {iid}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", type=int, required=True)
    ap.add_argument("--preset", default="p16")
    ap.add_argument("--dataset", default="khmer1p5m")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--skip-provision", action="store_true",
                    help="corpus already unpacked on the host")
    ap.add_argument("--keep-on-error", action="store_true",
                    help="leave the instance up when a phase fails, so the downloaded "
                         "corpus is not thrown away (resume with the same command)")
    args = ap.parse_args()

    ds = V.DATASETS[args.dataset]
    arm = A.preset(args.preset)
    host, port = resolve_endpoint(args.instance)
    V.save_state(instance=args.instance, name=arm["name"], host=host, port=port,
                 dataset=args.dataset, out_dir=arm["io"]["out_dir"])

    try:
        V.upload(host, port, arm)
        if not args.skip_provision:
            V.provision(host, port, dataset=args.dataset, max_tokens=500,
                        n_train=ds["n_train"], n_dev=ds["n_dev"])
        V.start(host, port, arm)
        V.monitor(host, port, arm)
        V.pull(host, port, arm)
    except Exception:
        if args.keep_on_error:
            print(f"\nFAILED — instance {args.instance} kept for resume "
                  f"({host}:{port}). Rerun with the same command + --skip-provision "
                  f"if the corpus is already unpacked.")
            raise
        raise
    finally:
        if args.keep or (args.keep_on_error and sys.exc_info()[0] is not None):
            print(f"kept {args.instance}")
        else:
            V.destroy(args.instance)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
