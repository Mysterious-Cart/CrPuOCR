"""Rent an RTX 5090 on Vast.ai, provision it, train, pull results home, destroy.

One call does the whole chain:

    orchestrator.py vast --preset g --epochs 15

Phases (each resumable from `.deploy_state.json`):
    search -> create -> wait_ssh -> upload -> provision -> train -> monitor -> pull -> destroy

Everything the remote host needs travels with the repo tarball except the corpus,
which is downloaded from Hugging Face there (2.9 GB over the host's link beats
uploading 36 GB over this one) and rebuilt into token-bounded manifests on arrival.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
sys.path.insert(0, str(REPO / "deploy"))

import nb_utils as U  # noqa: E402
import arms as A  # noqa: E402

STATE = REPO / ".deploy_state.json"
KEY = Path.home() / ".ssh" / "id_ed25519_vast"
PROFILE_ENV = Path.home() / "AppData/Local/hermes/profiles/eli/.env"
HF_TOKEN = Path.home() / ".cache/huggingface/token"
IMAGE = "pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime"
IMAGE_MINI = "vastai/base-image:cuda-12.9-mini-py312"
# 13 GB image vs 2.5 GB + a ~5 min torch install. The install has wedged on several
# hosts (pip stalls on both mirrors), so a fast link should use the prebuilt image.
FAST_LINK_MBPS = 3000
CKPT_REPO = "Mysterious-Cart/crpucocr-checkpoints"
REPO_URL = "https://github.com/Mysterious-Cart/CrPuOCR.git"
REMOTE = "/workspace/crpucocr"

# Corpus profiles. The rental host downloads these itself — 37 GB over its link
# takes minutes; uploading from here would take hours.
DATASETS = {
    "khmer106k": dict(
        repo="Mysterious-Cart/crpucocr-khmer-106k",
        patterns=["data_subset.tgz"],
        disk=60,
        steps=[
            "tar xzf work/data/data_subset.tgz -C work/data",
        ],
        raw_train="work/data/subset/train.tsv",
        raw_dev="work/data/subset/dev.tsv",
        header=True,
        n_train=106_000,
        n_dev=2_400,
    ),
    "khmer1p5m": dict(
        repo="Mysterious-Cart/crpucocr-khmer-1p5m",
        patterns=["corpus.tar.part-*", "train.tsv", "eval_real.tsv", "SHA256SUMS"],
        disk=150,   # 37 GB parts + 37 GB extracted, plus code and checkpoints
        steps=[
            # verify every part and re-fetch corrupt ones; HF serves truncated LFS
            # blobs occasionally and snapshot_download does not notice
            f"cd {REMOTE} && python deploy/verify_corpus.py work/data "
            f"--repo Mysterious-Cart/crpucocr-khmer-1p5m",
            "cd work/data && cat corpus.tar.part-* | tar -xf - && echo EXTRACT-OK",
            "cd work/data && rm -f corpus.tar.part-* && df -h . | tail -1",
        ],
        raw_train="work/data/train.tsv",
        raw_dev="work/data/eval_real.tsv",
        header=False,   # headerless: relative_path<TAB>label
        n_train=1_365_000,
        n_dev=2_400,
    ),
}


# ------------------------------------------------------------------------ plumbing
def api_key() -> str:
    if os.environ.get("VAST_API_KEY"):
        return os.environ["VAST_API_KEY"]
    for line in PROFILE_ENV.read_text(encoding="utf-8").splitlines():
        if line.startswith("VASTAI_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("no VASTAI_API_KEY in env or profile .env")


def vast(*args: str, timeout: int = 120) -> str:
    env = dict(os.environ, VAST_API_KEY=api_key())
    exe = str(Path.home() / ".local/bin/vastai")
    r = subprocess.run([exe, *args], capture_output=True, text=True, env=env, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"vastai {' '.join(args)} failed:\n{r.stderr[-800:]}")
    return r.stdout


def ssh_cmd(host: str, port: str, remote: str, timeout: int = 900) -> str:
    base = ["ssh", "-i", str(KEY), "-p", str(port), "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=20",
            "-o", "ServerAliveInterval=15", f"root@{host}"]
    r = subprocess.run([*base, remote], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"ssh failed ({r.returncode}): {r.stderr[-600:]}")
    return r.stdout


def scp(host: str, port: str, local: Path, remote: str, timeout: int = 1800) -> None:
    base = ["scp", "-i", str(KEY), "-P", str(port), "-C", "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null"]
    r = subprocess.run([*base, str(local), f"root@{host}:{remote}"],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"scp {local.name} failed: {r.stderr[-400:]}")


def save_state(**kw) -> dict:
    st = load_state()
    st.update(kw)
    STATE.write_text(json.dumps(st, indent=2), encoding="utf-8")
    return st


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.is_file() else {}


# ------------------------------------------------------------------------- phases
def best_offer(disk_needed: int, max_price: float = 0.85,
               exclude: tuple[int, ...] = ()) -> dict:
    """Cheapest total cost = GPU $/h + storage $/h for the disk we actually need.

    Storage is priced per GB per month, so a host at $0.067/GB/mo costs half of one at
    $0.133 for the same run; ranking on dph_total alone hides that.
    """
    q = (f"gpu_name=RTX_5090 num_gpus=1 rentable=true reliability>0.95 "
         f"disk_space>={disk_needed} cuda_vers>=12.8")
    for mid in exclude:
        q += f" machine_id!={mid}"
    offers = json.loads(vast("search offers", "--raw", q))

    def effective(o: dict) -> float:
        storage_h = float(o.get("storage_cost", 0.1333)) * disk_needed / 730.0
        return float(o["dph_total"]) + storage_h

    offers = [o for o in offers if effective(o) <= max_price]
    if not offers:
        raise SystemExit(f"no offers matched (disk {disk_needed} GB, <${max_price}/h total)")
    offers.sort(key=effective)
    o = offers[0]
    print(f"offer {o['id']}: ${o['dph_total']:.3f}/h + "
          f"${float(o.get('storage_cost', 0)) * disk_needed / 730:.3f}/h storage "
          f"= ${effective(o):.3f}/h · {o.get('disk_space', 0):.0f} GB disk · "
          f"{o.get('inet_down', 0):.0f} Mb/s · {o.get('geolocation', '?')}")
    return o


def search(gpu: str = "RTX_5090", max_price: float = 0.85, min_down: int = 1000,
           exclude: tuple[int, ...] = ()) -> dict:
    """Quick pick by GPU price only (kept for fast probes; best_offer is the real one)."""
    q = (f"gpu_name={gpu} num_gpus=1 rentable=true reliability>0.99 "
         f"dph_total<{max_price} inet_down>{min_down} disk_space>60 cuda_vers>=12.8")
    for mid in exclude:
        q += f" machine_id!={mid}"
    offers = json.loads(vast("search offers", "--raw", q, "-o", "dph_total"))
    if not offers:
        raise SystemExit(f"no offers matched: {q}")
    o = offers[0]
    print(f"offer {o['id']}: ${o['dph_total']:.3f}/h  {o.get('geolocation','?')}  "
          f"{o.get('inet_down')} Mb/s  reliability {o.get('reliability', 0):.2f}")
    return o


def create(offer_id: int, label: str, disk: int = 60, price: float | None = None,
           image: str | None = None) -> int:
    out = vast("create", "instance", str(offer_id), "--image", image or IMAGE,
               "--disk", str(disk), "--ssh", "--direct", "--label", label, "--raw")
    m = re.search(r'"new_contract"\s*:\s*(\d+)', out)
    if not m:
        raise SystemExit(f"could not parse instance id from: {out[:400]}")
    iid = int(m.group(1))
    rate = f"{price:.3f}" if price else "?"
    print(f"instance {iid} created at ${rate}/h")
    return iid


def save_state_and_print_price(iid: int) -> float:
    """Best-effort: read the instance's real dph_total once it exists."""
    try:
        d = json.loads(vast("show instance", str(iid), "--raw"))
        i = d[0] if isinstance(d, list) else d
        return float(i.get("dph_total") or 0.0)
    except Exception:
        return 0.0


def ssh_info(iid: int, timeout_s: int = 1800) -> tuple[str, str]:
    """Wait for the box to finish booting, then for sshd to answer.

    Two traps this handles:
      * a 150 GB disk + this image can take 10-15 min to come up, so a 10-minute
        budget destroys a perfectly good instance just before it is usable;
      * `vastai ssh-url` returns the *proxy* (ssh1.vast.ai:PORT) while the raw
        instance record carries the direct ip:port, which is what actually
        answers once --direct is in effect.
    """
    t0 = time.time()
    last_msg = ""
    last_err = ""
    created_since = 0.0
    while time.time() - t0 < timeout_s:
        cands: list[tuple[str, str]] = []
        status = "?"
        try:
            d = json.loads(vast("show instance", str(iid), "--raw"))
            inst = d[0] if isinstance(d, list) else d
            status = inst.get("actual_status")
            if inst.get("public_ipaddr") and inst.get("ssh_port"):
                cands.append((inst["public_ipaddr"], str(inst["ssh_port"])))
        except RuntimeError:
            pass
        try:
            url = vast("ssh-url", str(iid)).strip().splitlines()[-1].strip()
            m = re.search(r"ssh://[^@]*@([^:]+):(\d+)", url)
            if m:
                cands.append((m.group(1), m.group(2)))
        except RuntimeError:
            pass
        # the record's ssh_port does not always match the port that answers, so
        # probe every candidate rather than trusting the first one
        if status in ("running", None, "?"):
            for host, port in dict.fromkeys(cands):
                try:
                    if "READY" in ssh_cmd(host, port, "echo READY", timeout=40):
                        print(f"ssh ready: {host}:{port} (status={status}, "
                              f"{time.time()-t0:.0f}s)")
                        return host, port
                except RuntimeError as e:
                    last_err = str(e).splitlines()[-1][:80] if str(e) else "ssh failed"
        host = cands[0][0] if cands else None
        msg = f"status={status} host={host}"
        if msg != last_msg:
            print(f"  waiting… {msg} ({time.time()-t0:.0f}s)")
            last_msg = msg
        # 'created' means the image pull finished and the container should start.
        # A host that sits there for many minutes is broken (seen twice today) —
        # abandon it instead of burning the full budget.
        if status == "created":
            created_since = created_since or time.time()
            if time.time() - created_since > 480:
                raise SystemExit(f"host stalled in 'created' for 8 min — abandoning {iid}")
        else:
            created_since = 0
        time.sleep(30)
    raise SystemExit(f"ssh never came up for instance {iid} after {timeout_s}s ({last_err})")


def pack_repo() -> Path:
    """Code only, and only what the trainer actually needs.

    A blacklist is not enough here: this repo also holds app/ (1.1 GB),
    label-studio/ (678 MB) and parts.*/ staging dirs (1.6 GB), none of which the
    trainer reads. Whitelisting keeps the upload at a few MB.
    """
    out = Path(os.environ.get("TMPDIR", REPO)) / "crpucocr_code.tar.gz"
    include = ["crpuc", "scripts", "configs", "deploy", "notebooks", "tests"]
    files = ["README.md", "pyproject.toml", "requirements.txt"]
    with tarfile.open(out, "w:gz") as tf:
        for name in include:
            p = REPO / name
            if p.exists():
                tf.add(p, arcname=name, filter=_drop_caches)
        for name in files:
            p = REPO / name
            if p.is_file():
                tf.add(p, arcname=name)
    mb = out.stat().st_size / 1e6
    print(f"packed code: {mb:.1f} MB -> {out}")
    if mb > 50:
        raise SystemExit(f"tarball is {mb:.0f} MB — something large slipped into the whitelist")
    return out


def _drop_caches(ti):
    if "__pycache__" in ti.name or ti.name.endswith(".pyc"):
        return None
    return ti


def upload(host: str, port: str, arm: dict) -> None:
    ssh_cmd(host, port, f"mkdir -p {REMOTE}/work/data {REMOTE}/work/logs {REMOTE}/runs "
                        f"/root/.cache/huggingface /root/.ssh")
    # the `mini` base images ship python3 but no `python`; mirror it so the trainer
    # script and every provisioning step can keep calling `python`
    ssh_cmd(host, port, "if [ ! -e /usr/local/bin/python ]; then "
                        "P=$(command -v python3 || command -v python); "
                        "[ -n \"$P\" ] && ln -sf \"$P\" /usr/local/bin/python; fi; "
                        "python -V 2>&1 | tail -1")

    # Code comes from the public GitHub repo — no credential on the box at all.
    # Falls back to a tarball if GitHub is unreachable from the host.
    cloned = False
    try:
        out = ssh_cmd(host, port,
                      f"cd /workspace && rm -rf crpucocr && "
                      f"git clone --depth 1 {REPO_URL} crpucocr 2>&1 && "
                      f"cd crpucocr && git log --oneline -1")
        print(f"cloned from GitHub: {out.strip().splitlines()[-1] if out.strip() else '?'}")
        cloned = True
    except RuntimeError as e:
        print(f"git clone failed ({str(e)[:120]}); falling back to tarball")
    if not cloned:
        scp(host, port, pack_repo(), "/workspace/code.tar.gz")
        ssh_cmd(host, port, f"tar xzf /workspace/code.tar.gz -C {REMOTE} && rm /workspace/code.tar.gz")
        print("code uploaded as a tarball")
    ssh_cmd(host, port, f"mkdir -p {REMOTE}/work/data {REMOTE}/work/logs {REMOTE}/runs")
    if HF_TOKEN.is_file():
        # the destination directory does not exist on a fresh instance — create it
        # first, or scp fails with "dest open: No such file or directory"
        scp(host, port, HF_TOKEN, "/root/.cache/huggingface/token")
    else:
        print("WARNING: no HF token at ~/.cache/huggingface/token — private repos will 401")
    dec = arm["io"].get("init_decoder")
    if dec and Path(dec).is_file():
        scp(host, port, Path(dec), f"{REMOTE}/netra_best.pth", timeout=1800)
        print("warm-start checkpoint uploaded")

    # Pull the run's checkpoint from HF so the box resumes at the exact epoch/step.
    # curl, not the HF library: this must work before python deps are installed.
    run_name = arm["name"]
    want_ckpt = arm["io"].get("resume_from_hf", True)
    if want_ckpt and HF_TOKEN.is_file():
        url = f"https://huggingface.co/{CKPT_REPO}/resolve/main/{run_name}/last.pth"
        out = ssh_cmd(host, port,
                      f"mkdir -p {REMOTE}/runs/{run_name} && "
                      f"curl -sSL --max-time 900 -H \"Authorization: Bearer $(cat /root/.cache/huggingface/token)\" "
                      f"-o {REMOTE}/runs/{run_name}/last.pth '{url}' && "
                      f"ls -l {REMOTE}/runs/{run_name}/last.pth | awk '{{print $5}}'", timeout=1200)
        print(f"checkpoint pulled from HF: {out.strip().splitlines()[-1]} bytes")
    print("code uploaded")


def provision(host: str, port: str, dataset: str = "khmer106k",
              max_tokens: int = 500, n_train: int = 106_000, n_dev: int = 2_400) -> None:
    """Install deps, fetch+unpack the corpus, build token-bounded manifests."""
    ds = DATASETS[dataset]
    patterns = ", ".join(f"'{p}'" for p in ds["patterns"])
    header_flag = "" if ds["header"] else " --no-header"
    steps = [
        # a base image has no torch: install it only when missing, so the same
        # provisioning works with either the pytorch image or a lighter base.
        # (python3 -m pip, because `pip` may not be on PATH in the mini images)
        "python -m pip --version >/dev/null 2>&1 || "
        "(apt-get update -qq && apt-get install -y -qq python3-pip) >/dev/null 2>&1; "
        "python -m pip --version | tail -1",
        "python -c \"import torch\" >/dev/null 2>&1 || "
        "(timeout 300 python -m pip install -q --break-system-packages "
        "-f https://mirrors.aliyun.com/pytorch-wheels/cu128/ "
        "-i https://mirrors.aliyun.com/pypi/simple/ torch torchvision "
        "|| timeout 600 python -m pip install -q --break-system-packages --index-url "
        "https://download.pytorch.org/whl/cu128 torch torchvision) 2>&1 | tail -3",
        "python -m pip install -q --break-system-packages huggingface_hub pillow 2>&1 | tail -2",
        f"mkdir -p {REMOTE}/work/data {REMOTE}/work/logs",
        f"cd {REMOTE} && HF_HUB_DISABLE_XET=1 python -c \"from huggingface_hub import snapshot_download as s; "
        f"print(s(repo_id='{ds['repo']}', repo_type='dataset', local_dir='{REMOTE}/work/data', "
        f"allow_patterns=[{patterns}]))\"",
        *[f"cd {REMOTE} && {s}" for s in ds["steps"]],
        f"cd {REMOTE} && python scripts/build_token_bounded_manifest.py "
        f"--source {ds['raw_train']} --out work/data/train_b.tsv "
        f"--n {n_train} --max-tokens {max_tokens} --root {REMOTE}/work/data"
        f"{header_flag} --candidates {int(n_train * 1.6)}",
        f"cd {REMOTE} && python scripts/build_token_bounded_manifest.py "
        f"--source {ds['raw_dev']} --out work/data/dev_b.tsv "
        f"--n {n_dev} --max-tokens {max_tokens} --root {REMOTE}/work/data"
        f"{header_flag} --candidates {int(n_dev * 4)}",
        f"wc -l {REMOTE}/work/data/train_b.tsv {REMOTE}/work/data/dev_b.tsv",
    ]
    for s in steps:
        print("  $", s[:110])
        print(ssh_cmd(host, port, s, timeout=7200).strip()[-400:])


def start(host: str, port: str, arm: dict) -> str:
    """Write the trainer invocation as a remote script and nohup it."""
    remote_arm = A.rewrite_data_paths(arm, REMOTE)
    remote_arm["io"] = dict(remote_arm["io"])
    remote_arm["io"]["device"] = "cuda:0"
    remote_arm["io"]["out_dir"] = f"{REMOTE}/runs/{arm['name']}"
    if remote_arm["io"].get("init_decoder"):
        remote_arm["io"]["init_decoder"] = f"{REMOTE}/netra_best.pth"

    cmd = U.build_train_cmd(remote_arm)
    cmd[0] = "python"
    trainer = [i for i, c in enumerate(cmd) if c.endswith("train.py")][0]
    cmd[trainer] = "scripts/train.py"
    # resume if the HF-pulled checkpoint made it, so the run continues at its epoch/step
    ckpt = f"{REMOTE}/runs/{arm['name']}/last.pth"
    if "--resume" not in cmd and ssh_cmd(host, port, f"test -s {ckpt} && echo yes") .strip().endswith("yes"):
        cmd += ["--resume", ckpt]
    script = REPO / "deploy" / f"_run_{arm['name']}.sh"
    script.write_text("#!/usr/bin/env bash\nset -x\ncd " + REMOTE + "\n" +
                      " ".join(shlex.quote(c) for c in cmd) + "\n", encoding="utf-8")
    scp(host, port, script, f"{REMOTE}/run_{arm['name']}.sh")
    ssh_cmd(host, port, f"cd {REMOTE} && rm -f work/logs/{arm['name']}.log && "
                        f"nohup bash run_{arm['name']}.sh > work/logs/{arm['name']}.log 2>&1 & sleep 5; "
                        f"tail -3 work/logs/{arm['name']}.log")
    print(f"training started; remote log {REMOTE}/work/logs/{arm['name']}.log")
    return f"{REMOTE}/work/logs/{arm['name']}.log"


def monitor(host: str, port: str, arm: dict, poll: int = 300, max_hours: float = 12) -> None:
    """Poll metrics.csv until the epoch count is reached (or the process dies)."""
    run_dir = f"{REMOTE}/runs/{arm['name']}"
    total = int(arm["schedule"]["epochs"])
    t0 = time.time()
    seen = 0
    while time.time() - t0 < max_hours * 3600:
        out = ssh_cmd(host, port, f"cat {run_dir}/metrics.csv 2>/dev/null | tail -n +2 | wc -l; "
                                  f"pgrep -cf 'scripts/train.py' || true", timeout=120)
        lines = [l for l in out.strip().splitlines() if l.strip().isdigit()]
        done = int(lines[0]) if lines else 0
        alive = int(lines[1]) if len(lines) > 1 else 0
        if done > seen:
            row = ssh_cmd(host, port, f"tail -1 {run_dir}/metrics.csv", timeout=120).strip()
            print(f"[{time.strftime('%H:%M:%S')}] epoch {done}/{total}: {row[:160]}")
            seen = done
        if done >= total or (done > 0 and alive == 0):
            print(f"run finished ({done} epochs, trainer alive={alive})")
            return
        time.sleep(poll)
    print("monitor timeout — leaving the instance up; run `orchestrator.py down` when done")


def pull(host: str, port: str, arm: dict) -> Path:
    local = Path(arm["io"]["out_dir"])
    local.mkdir(parents=True, exist_ok=True)
    for f in ("metrics.csv", "train.log", "best.pth", "last.pth"):
        r = subprocess.run(["scp", "-i", str(KEY), "-P", str(port), "-C",
                            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                            f"root@{host}:{REMOTE}/runs/{arm['name']}/{f}", str(local / f)],
                           capture_output=True, text=True)
        if r.returncode == 0:
            print(f"  pulled {f} -> {local / f}")
    return local


def destroy(iid: int) -> None:
    try:
        vast("destroy", "instance", str(iid), "--yes")
    except RuntimeError:
        subprocess.run([str(Path.home() / ".local/bin/vastai"), "destroy", "instance", str(iid)],
                       input="y\n", text=True, env=dict(os.environ, VAST_API_KEY=api_key()))
    print(f"instance {iid} destroyed")
    if STATE.is_file():
        STATE.unlink()


# ---------------------------------------------------------------------------- flow
def deploy(arm: dict, max_price: float = 0.85, disk: int | None = None,
           keep: bool = False, dry_run: bool = False, skip_train: bool = False,
           dataset: str = "khmer106k", exclude: tuple[int, ...] = (),
           image: str | None = None, retries: int = 3,
           boot_timeout: int = 1200, pinned_offer: int | None = None) -> dict:
    ds = DATASETS[dataset]
    disk = disk or ds["disk"]
    print(U.describe_arm(arm))
    print(f"dataset: {dataset} ({ds['repo']}), disk {disk} GB, "
          f"train<= {ds['n_train']:,} / dev<= {ds['n_dev']:,}")
    if dry_run:
        o = search(max_price=max_price, exclude=exclude)
        print("\nDRY RUN — would run:")
        print(f"  vastai create instance {o['id']} --image {image or IMAGE} --disk {disk} --ssh --direct "
              f"--label crpucocr-{arm['name']}")
        for s in ("upload code", "install deps", f"download corpus {ds['repo']}",
                  "verify SHA256 + extract" if dataset == "khmer1p5m" else "extract",
                  "build token-bounded manifests", "nohup train", "poll metrics",
                  "scp runs back", "destroy instance"):
            print(f"  - {s}")
        return {"dry_run": True, "offer": o["id"]}

    retries = max(1, retries)
    failed = list(exclude)
    for attempt in range(1, retries + 1):
        print(f"\n=== attempt {attempt}/{retries} "
              f"({'excluding ' + str(failed) if failed else 'no exclusions'}) ===")
        try:
            if pinned_offer:
                # offers and instances live in different namespaces: an offer id must be
                # resolved through a search, not `show instance`
                pool = json.loads(vast("search offers", "--raw",
                                       "gpu_name=RTX_5090 num_gpus=1 rentable=true"))
                match = [o for o in pool if int(o.get("id", -1)) == int(pinned_offer)]
                if not match:
                    raise SystemExit(f"offer {pinned_offer} is no longer available")
                offer = match[0]
                print(f"pinned offer {pinned_offer}: ${offer['dph_total']:.3f}/h "
                      f"{offer.get('geolocation', '?')}")
            else:
                offer = best_offer(disk, max_price=max_price, exclude=tuple(failed))
            iid = create(offer["id"], f"crpucocr-{arm['name']}", disk=disk,
                         price=offer.get("dph_total"),
                         image=image or (IMAGE if float(offer.get("inet_down") or 0) >= FAST_LINK_MBPS
                                         else IMAGE_MINI))
        except SystemExit as e:
            print(f"no offer available: {e}")
            break
        save_state(instance=iid, name=arm["name"], out_dir=arm["io"]["out_dir"],
                   dataset=dataset, machine=offer.get("machine_id"),
                   started=time.strftime("%Y-%m-%dT%H:%M:%S"))
        try:
            host, port = ssh_info(iid, timeout_s=boot_timeout)
            save_state(host=host, port=port)
            upload(host, port, arm)
            provision(host, port, dataset=dataset, max_tokens=500,
                      n_train=ds["n_train"], n_dev=ds["n_dev"])
            if skip_train:
                print("stopping after provisioning (--skip-train)")
                return {"instance": iid, "host": host, "port": port}
            start(host, port, arm)
            monitor(host, port, arm)
            pull(host, port, arm)
            if keep:
                print(f"kept instance {iid} — `orchestrator.py down` to destroy")
            else:
                destroy(iid)
            return {"instance": iid, "host": host, "port": port}
        except SystemExit as e:
            # a host that never boots must not take the whole night with it
            print(f"attempt {attempt} abandoned: {e}")
            try:
                destroy(iid)
            except Exception as err:  # noqa: BLE001
                print(f"  destroy failed: {err}")
            if offer.get("machine_id"):
                failed.append(offer["machine_id"])
            continue
    raise SystemExit("all attempts failed")
