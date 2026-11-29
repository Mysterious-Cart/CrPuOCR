#!/usr/bin/env bash
# Pull the published corpus from HuggingFace onto the instance and run the full-corpus
# P8 -> P16 arms at 30 epochs. Replaces the chunked-push path entirely.
set -uo pipefail
cd /workspace/crpucocr
echo "=== $(date -u +%FT%TZ) install hub"
python -m pip install -q --upgrade huggingface_hub 2>&1 | tail -1

echo "=== $(date -u +%FT%TZ) download data.tgz (public repo, no token)"
python - <<'PY'
from huggingface_hub import hf_hub_download
p = hf_hub_download("Mysterious-Cart/crpucocr-100k", "data.tgz",
                    repo_type="dataset", local_dir="/workspace/crpucocr/hf")
print("downloaded:", p)
PY
ls -l /workspace/crpucocr/hf/data.tgz

echo "=== $(date -u +%FT%TZ) extract"
rm -rf data-img && mkdir -p data-img
tar xf /workspace/crpucocr/hf/data.tgz -C data-img
R=/workspace/crpucocr/data-img/crpuocr-data
echo "images: $(find "$R" -type f | wc -l)"

echo "=== manifests"
cd work
{ printf 'image\ttext\n'; sed "s#/mnt/d/khmer-datasets#$R#g" data/train_mix.tsv | tail -n +2; } > data/train_inst.tsv
{ printf 'image\ttext\n'; sed "s#/mnt/d/khmer-datasets#$R#g" data/dev_wsl.tsv | tail -n +2; } > data/dev_inst.tsv
echo "train=$(wc -l < data/train_inst.tsv) dev=$(wc -l < data/dev_inst.tsv)"

echo "=== $(date -u +%FT%TZ) training P8 30ep then P16 30ep"
setsid nohup bash -c 'EPOCHS=30 PATCH=8 MAXI=128 MODE=arm bash deploy/vast/job.sh; EPOCHS=30 PATCH=16 MAXI=512 MODE=arm bash deploy/vast/job.sh' \
  > logs/full30.log 2>&1 < /dev/null &
sleep 5
echo "=== DISPATCHED $(date -u +%FT%TZ)"
