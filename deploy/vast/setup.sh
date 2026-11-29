#!/usr/bin/env bash
# One-shot setup for a rented Vast.ai instance.
# Expects: /workspace/crpucocr/{code.tgz,data.tgz,best.pth} already uploaded.
set -euo pipefail

ROOT=/workspace/crpucocr
cd "$ROOT"

echo "== unpacking code"
mkdir -p work && tar xzf code.tgz -C work
cd work

echo "== unpacking images"
mkdir -p data-img && tar xf ../data.tgz -C data-img
IMGROOT="$ROOT/work/data-img/crpuocr-data"
echo "   images: $(find "$IMGROOT" -type f | wc -l)"

echo "== rewriting manifests to this instance's paths"
mkdir -p data
for f in train_mix_local.tsv dev_local.tsv; do
  sed "s#/home/soeng/crpuocr-data#$IMGROOT#g" "data/$f" > "data/${f%.tsv}_inst.tsv"
  echo "   $f -> ${f%.tsv}_inst.tsv ($(wc -l < "data/${f%.tsv}_inst.tsv") rows)"
done

echo "== python env"
python -c "import torch, sys; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pip install --quiet --no-input pillow >/dev/null 2>&1 || true

mkdir -p runs logs
echo "== ready. decoder checkpoint: $(ls -la ../best.pth | awk '{print $5}') bytes"
