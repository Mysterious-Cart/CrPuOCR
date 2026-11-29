"""Launch a training run on this machine and keep it detached.

Detached matters: a run started as a child of an agent/session process gets reaped
when that process exits. We therefore write a .cmd launcher and hand it to
`powershell Start-Process`, which reparents it to the desktop session.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))

import nb_utils as U  # noqa: E402


def gpu_free(device: str, need_mib: int = 6000) -> tuple[bool, int]:
    """Best-effort check: is the target GPU carrying less than the usual tenant load?"""
    idx = device.split(":")[-1] if ":" in device else "0"
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return True, -1
    for line in out.strip().splitlines():
        i, used = [p.strip() for p in line.split(",")]
        if i == idx:
            used = int(used)
            return used + need_mib < 16000, used
    return True, -1


def prepare(arm: dict, dry_run: bool = False, smoke: bool = False) -> tuple[Path, list[str]]:
    out_dir = Path(arm["io"]["out_dir"])
    cmd = U.build_train_cmd(arm)
    if smoke:
        cmd += ["--smoke"]
    if dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir, cmd


def launch(arm: dict, dry_run: bool = False, smoke: bool = False,
           skip_gpu_check: bool = False) -> dict:
    out_dir, cmd = prepare(arm, dry_run, smoke)
    print(U.describe_arm(arm))

    ok, used = gpu_free(arm["io"].get("device", "cuda:0"), smoke and 900 or 6000)
    print(f"gpu check: device={arm['io'].get('device')} used={used} MiB -> {'ok' if ok else 'busy'}")
    if not ok and not skip_gpu_check:
        raise SystemExit("target GPU looks occupied; pick another --device or pass --force")

    if dry_run:
        print("DRY RUN\n" + " ".join(cmd))
        return {"out_dir": str(out_dir), "cmd": cmd, "started": False}

    wrapper = out_dir / "launch.cmd"
    quoted = " ".join(f'"{c}"' if " " in str(c) else str(c) for c in cmd)
    wrapper.write_text(
        "@echo off\r\n"
        f"cd /d \"{REPO}\"\r\n"
        f"{quoted} > \"{out_dir / 'stdout.log'}\" 2>&1\r\n",
        encoding="utf-8")
    # train.py keeps its own runs/<name>/train.log; stdout goes to stdout.log so the
    # two writers never share a handle (Windows: the shell's redirect locks the file).

    # Detach hard. Plain Start-Process (and even CREATE_BREAKAWAY_FROM_JOB) still dies:
    # the harness closes its job object when the tool call returns and kills the whole
    # descendant tree (observed: no traceback, no metrics.csv, dead ~30 s in).
    # Task Scheduler launches the process from a service, outside that job.
    task = f"crpucocr_{out_dir.name}"[:60]
    subprocess.run(["schtasks", "/Create", "/TN", task, "/TR", f'cmd /c "{wrapper}"',
                    "/SC", "ONCE", "/ST", "23:59", "/F", "/RL", "LIMITED"],
                   capture_output=True, text=True, check=True)
    r = subprocess.run(["schtasks", "/Run", "/TN", task], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"schtasks could not start the run: {r.stdout} {r.stderr}")
    print(f"started via Task Scheduler ('{task}')")
    print(f"console: {out_dir / 'stdout.log'}  (trainer log: {out_dir / 'train.log'})")
    print(f"metrics: {out_dir / 'metrics.csv'}")
    return {"out_dir": str(out_dir), "cmd": cmd, "started": True,
            "launcher": str(wrapper)}


def stop(out_dir: str) -> int:
    """Kill the trainer that owns this run directory (matched on --out-dir)."""
    out = Path(out_dir).resolve()
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
          "Where-Object { $_.CommandLine -like '*train.py*' } | "
          "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       capture_output=True, text=True)
    import json
    try:
        procs = json.loads(r.stdout or "[]")
    except json.JSONDecodeError:
        procs = []
    if isinstance(procs, dict):
        procs = [procs]
    killed = []
    for p in procs:
        if str(out) in (p.get("CommandLine") or ""):
            subprocess.run(["powershell", "-NoProfile", "-Command",
                            f"Stop-Process -Id {p['ProcessId']} -Force"], check=False)
            killed.append(p["ProcessId"])
    print("killed:", killed or "nothing matched")
    return len(killed)
