#!/usr/bin/env bash
# Provision a fresh 5090: payload, Netra decoder, HF token, corpus, manifests.
# Usage: provision2.sh <host> <port>
set -uo pipefail
HOST="${1:?host}"; PORT="${2:?port}"
KEY="$HOME/.ssh/id_ed25519_vast"
ROOT="C:/Users/soeng/Documents/Projects/CrPuOCR"
SSH=(ssh -i "$KEY" -p "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20)
SCP=(scp -i "$KEY" -P "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null)

echo "== payload"
TAR="$ROOT/deploy/vast/crpucocr.tar.gz"
tar --force-local -czf "$TAR" -C "$ROOT" --exclude=runs --exclude=__pycache__ --exclude='*.pyc' --exclude=.git crpuc scripts configs docs
"${SCP[@]}" "$TAR" "root@$HOST:/workspace/" || exit 1
"${SSH[@]}" "root@$HOST" 'cd /workspace && tar -xzf crpucocr.tar.gz && rm -f crpucocr.tar.gz && mkdir -p crpucocr && mv crpuc scripts configs docs crpucocr/ 2>/dev/null; mkdir -p crpucocr/work/{data,runs,logs} && ls crpucocr/crpuc/model/model.py' || exit 1

echo "== decoder + scripts + token"
"${SSH[@]}" "root@$HOST" 'mkdir -p /root/.cache/huggingface'
"${SCP[@]}" "D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth" "root@$HOST:/workspace/crpucocr/best.pth" || exit 1
"${SCP[@]}" "$HOME/.cache/huggingface/token" "root@$HOST:/root/.cache/huggingface/token" || exit 1
for f in exp_g_enc448_15ep.sh mkmanifests.sh ladder_lr.sh; do
  [ -f "$ROOT/deploy/vast/$f" ] && "${SCP[@]}" "$ROOT/deploy/vast/$f" "root@$HOST:/workspace/crpucocr/$f"
done

echo "== deps"
"${SSH[@]}" "root@$HOST" 'pip install -q --break-system-packages huggingface_hub 2>&1 | tail -1; python -c "import huggingface_hub, PIL, torch; print(\"hub\", huggingface_hub.__version__, torch.__version__, torch.cuda.get_device_name(0))"' || exit 1

echo "== corpus"
"${SSH[@]}" "root@$HOST" 'cd /workspace/crpucocr && HF_HUB_DISABLE_XET=1 hf download Mysterious-Cart/crpucocr-khmer-106k data_subset.tgz --repo-type dataset --local-dir /workspace/crpucocr 2>&1 | tail -2; ls -l data_subset.tgz' || exit 1

echo "== extract + manifests"
"${SSH[@]}" "root@$HOST" 'cd /workspace/crpucocr && rm -rf subset && tar xf data_subset.tgz && du -sh subset && bash mkmanifests.sh >/dev/null && python scripts/build_token_bounded_manifest.py --source work/data/train_inst.tsv --out work/data/train_b.tsv --n 106000 --max-tokens 500 | tail -1 && python scripts/build_token_bounded_manifest.py --source work/data/dev_inst.tsv --out work/data/dev_b.tsv --n 2400 --max-tokens 500 | tail -1 && wc -l work/data/train_b.tsv work/data/dev_b.tsv' || exit 1
echo "== provisioned"
