#!/usr/bin/env bash
# 5090 experiment: decoder frozen for ALL 6 epochs, 15% encoder-token dropout,
# cross-attention LR 3e-4 (encoder 2e-4, decoder 2e-5 when it would train).
set -uo pipefail
ulimit -n 65536 2>/dev/null || true
cd /workspace/crpucocr
echo "=== $(date -u +%FT%TZ) setup"
python -m pip install -q --upgrade huggingface_hub 2>&1 | tail -1
mkdir -p work data-img
tar xzf code.tgz -C work
python - <<'PY'
from huggingface_hub import hf_hub_download
print("data:", hf_hub_download("Mysterious-Cart/crpucocr-100k", "data.tgz",
                               repo_type="dataset", local_dir="/workspace/crpucocr/hf"))
PY
[ -d data-img/crpuocr-data ] || tar xf hf/data.tgz -C data-img
R=/workspace/crpucocr/data-img/crpuocr-data
cd work
{ printf 'image\ttext\n'; sed "s#/mnt/d/khmer-datasets#$R#g" data/train_mix.tsv | tail -n +2; } > data/train_inst.tsv
{ printf 'image\ttext\n'; sed "s#/mnt/d/khmer-datasets#$R#g" data/dev_wsl.tsv | tail -n +2; } > data/dev_inst.tsv
echo "images=$(find $R -type f | wc -l) train=$(wc -l < data/train_inst.tsv) dev=$(wc -l < data/dev_inst.tsv)"

echo "=== $(date -u +%FT%TZ) training"
python scripts/train.py \
  --train-manifest data/train_inst.tsv --dev-manifest data/dev_inst.tsv \
  --epochs 6 --warmup-epochs 0 \
  --batch-tokens 32768 --max-images 128 --attn-cap-elems 536870912 \
  --lr 2e-4 --decoder-lr-scale 0.1 --xattn-lr-scale 15 \
  --freeze-decoder-epochs 6 --token-dropout 0.15 \
  --num-workers 3 --device cuda:0 \
  --init-decoder /workspace/crpucocr/best.pth \
  --abort-on-xattn-drift 300 \
  --out-dir runs/DROP15_FREEZE6 2>&1 | tee logs/drop15.log | grep -aE "^epoch |lr groups|dropout|UNFROZEN|WARNING"
echo "=== done $(date -u +%FT%TZ)"
