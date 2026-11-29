#!/usr/bin/env bash
# Shared per-instance preparation for the rented 5090s.
set -euo pipefail
cd /workspace/crpucocr
mkdir -p work
tar xzf code.tgz -C work
cd work
mkdir -p data-img logs runs
[ -f data-img/crpuocr-data/.unpacked ] || { tar xf ../data.tgz -C data-img; touch data-img/crpuocr-data/.unpacked; }
R=/workspace/crpucocr/work/data-img/crpuocr-data
sed "s#/mnt/d/khmer-datasets#$R#g" data/train_mix.tsv > data/train_inst.tsv
sed "s#/mnt/d/khmer-datasets#$R#g" data/dev_wsl.tsv > data/dev_inst.tsv
echo "images: $(find "$R" -type f -name '*.jp*g' | wc -l)"
echo "train rows: $(( $(wc -l < data/train_inst.tsv) - 1 ))"
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"
