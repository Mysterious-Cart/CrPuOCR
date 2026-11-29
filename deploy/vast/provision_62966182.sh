#!/usr/bin/env bash
# Finish provisioning instance 62966182 after up.sh's scp bug, then pull the HF
# corpus and launch arm G. Everything is idempotent; re-runnable.
set -uo pipefail
HOST=ssh3.vast.ai
PORT=29004
KEY="$HOME/.ssh/id_ed25519_vast"
ROOT="C:/Users/soeng/Documents/Projects/CrPuOCR"
SSH=(ssh -i "$KEY" -p "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20)
SCP=(scp -i "$KEY" -P "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null)

echo "== payload"
TAR="$ROOT/deploy/vast/crpucocr.tar.gz"
tar -czf "$TAR" -C "$ROOT" --exclude=runs --exclude=__pycache__ --exclude='*.pyc' --exclude=.git crpuc crpuc scripts configs docs
"${SCP[@]}" "$TAR" "root@$HOST:/workspace/" || exit 1
"${SSH[@]}" "root@$HOST" 'cd /workspace && tar -xzf crpucocr.tar.gz && rm -f crpucocr.tar.gz && ls crpuc/model/model.py && echo extracted' || exit 1

echo "== decoder checkpoint"
"${SCP[@]}" "D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth" "root@$HOST:/workspace/crpucocr/best.pth" || exit 1

echo "== exp script"
"${SCP[@]}" "$ROOT/deploy/vast/exp_g_enc448_15ep.sh" "root@$HOST:/workspace/crpucocr/exp_g.sh" || exit 1

echo "== hf token"
"${SSH[@]}" "root@$HOST" 'mkdir -p ~/.cache/huggingface' 
"${SCP[@]}" "$HOME/.cache/huggingface/token" "root@$HOST:/root/.cache/huggingface/token" || exit 1

echo "== deps"
"${SSH[@]}" "root@$HOST" 'cd /workspace && python -c "import torch;print(torch.__version__, torch.cuda.get_device_name(0))" && pip install -q huggingface_hub pillow && echo deps-ok' || exit 1

echo "== pull corpus"
"${SSH[@]}" "root@$HOST" 'cd /workspace/crpucocr && HF_HUB_DISABLE_XET=1 python - <<PY
from huggingface_hub import hf_hub_download
p = hf_hub_download("Mysterious-Cart/crpucocr-khmer-106k", "data_subset.tgz", repo_type="dataset", local_dir="/workspace/crpucocr")
print("downloaded", p)
PY' || exit 1

echo "== extract + manifests"
"${SSH[@]}" "root@$HOST" 'cd /workspace/crpucocr && rm -rf subset && tar xf data_subset.tgz && ls subset | head && ls subset/img | head -3 && head -2 subset/train.tsv' || exit 1
"${SSH[@]}" "root@$HOST" 'cd /workspace/crpucocr && { printf "image\ttext\n"; awk -F"\t" -v OFS="\t" "NR>1{print \"/workspace/crpucocr/subset/\" \$1, \$2}" subset/train.tsv; } > work/data/train_inst.tsv; { printf "image\ttext\n"; awk -F"\t" -v OFS="\t" "NR>1{print \"/workspace/crpucocr/subset/\" \$1, \$2}" subset/dev.tsv; } > work/data/dev_inst.tsv; wc -l work/data/train_inst.tsv work/data/dev_inst.tsv; head -1 work/data/train_inst.tsv' || exit 1
echo "== done"
