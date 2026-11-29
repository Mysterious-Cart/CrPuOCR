#!/usr/bin/env bash
# Finish provisioning instance 62966182 after up.sh's scp bug, then pull the HF
# corpus. Idempotent; re-runnable.
set -uo pipefail
HOST=ssh3.vast.ai
PORT=29004
KEY="$HOME/.ssh/id_ed25519_vast"
ROOT="C:/Users/soeng/Documents/Projects/CrPuOCR"
SSH=(ssh -i "$KEY" -p "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20)
SCP=(scp -i "$KEY" -P "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null)

echo "== payload"
TAR="$ROOT/deploy/vast/crpucocr.tar.gz"
tar --force-local -czf "$TAR" -C "$ROOT" --exclude=runs --exclude=__pycache__ --exclude='*.pyc' --exclude=.git \
  crpuc scripts configs docs
"${SCP[@]}" "$TAR" "root@$HOST:/workspace/" || exit 1
"${SSH[@]}" "root@$HOST" 'cd /workspace && tar -xzf crpucocr.tar.gz && rm -f crpucocr.tar.gz && ls crpuc/model/model.py && echo extracted' || exit 1

echo "== decoder checkpoint"
"${SCP[@]}" "D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth" "root@$HOST:/workspace/crpucocr/best.pth" || exit 1

echo "== helper scripts"
"${SCP[@]}" "$ROOT/deploy/vast/exp_g_enc448_15ep.sh" "root@$HOST:/workspace/crpucocr/exp_g.sh" || exit 1
"${SCP[@]}" "$ROOT/deploy/vast/mkmanifests.sh" "root@$HOST:/workspace/crpucocr/mkmanifests.sh" || exit 1

echo "== hf token"
"${SSH[@]}" "root@$HOST" 'mkdir -p /root/.cache/huggingface'
"${SCP[@]}" "$HOME/.cache/huggingface/token" "root@$HOST:/root/.cache/huggingface/token" || exit 1

echo "== deps"
"${SSH[@]}" "root@$HOST" 'cd /workspace && python -c "import torch;print(torch.__version__, torch.cuda.get_device_name(0))" && pip install -q huggingface_hub pillow && echo deps-ok' || exit 1

echo "== pull corpus (~2.9 GB)"
"${SSH[@]}" "root@$HOST" 'cd /workspace/crpucocr && HF_HUB_DISABLE_XET=1 hf download Mysterious-Cart/crpucocr-khmer-106k data_subset.tgz --repo-type dataset --local-dir /workspace/crpucocr' || exit 1

echo "== extract + manifests"
"${SSH[@]}" "root@$HOST" 'cd /workspace/crpucocr && rm -rf subset && tar xf data_subset.tgz && du -sh subset && ls subset | head -5 && bash mkmanifests.sh' || exit 1
echo "== provisioned"
