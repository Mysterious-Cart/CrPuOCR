#!/usr/bin/env bash
# stem-3 + patch 12 on the full 105,868-line corpus, 40 epochs, token-matched batches.
# Every stage asserts; a failure aborts instead of letting training start on bad data.
set -euo pipefail
ulimit -n 65536 2>/dev/null || true
cd /workspace/crpucocr
mkdir -p work logs

echo "=== [1/6] unpack code $(date -u +%FT%TZ)"
tar xzf code.tgz -C work
test -f work/scripts/train.py || { echo "FAIL: no train.py"; exit 11; }
grep -q "stem_layers" work/crpuc/model/patchify.py || { echo "FAIL: stem not in code"; exit 12; }

echo "=== [2/6] fetch data from HuggingFace"
python -m pip install -q --upgrade huggingface_hub
python - <<'PY'
from huggingface_hub import hf_hub_download
p = hf_hub_download("Mysterious-Cart/crpucocr-100k", "data.tgz",
                    repo_type="dataset", local_dir="/workspace/crpucocr/hf")
print("downloaded", p)
PY

echo "=== [3/6] extract"
if [ ! -d /workspace/crpucocr/data-img ]; then
  mkdir -p /workspace/crpucocr/data-img
  tar xf hf/data.tgz -C /workspace/crpucocr/data-img
fi
BASE=/workspace/crpucocr/data-img/crpuocr-data/extracted
[ -d "$BASE" ] || { echo "FAIL: no $BASE"; exit 13; }
NIMG=$(find "$BASE" -name "*.jpg" | wc -l)
echo "images=$NIMG at $BASE"
[ "$NIMG" -gt 100000 ] || { echo "FAIL: expected >100k images, got $NIMG"; exit 14; }

echo "=== [4/6] manifests"
cd work
{ printf 'image\ttext\n'; sed "s#^/mnt/d/khmer-datasets/extracted#$BASE#g" data/train_mix.tsv | tail -n +2; } > data/train_inst.tsv
{ printf 'image\ttext\n'; sed "s#^/mnt/d/khmer-datasets/extracted#$BASE#g" data/dev_wsl.tsv  | tail -n +2; } > data/dev_inst.tsv
NTR=$(wc -l < data/train_inst.tsv); NDV=$(wc -l < data/dev_inst.tsv)
echo "train=$NTR dev=$NDV"
[ "$NTR" -gt 100000 ] || { echo "FAIL: train manifest too small ($NTR)"; exit 15; }
MISS=0
while read -r f; do [ -f "$f" ] || MISS=$((MISS+1)); done < <(head -500 data/train_inst.tsv | tail -n +2 | cut -f1)
echo "missing in first 500: $MISS"
[ "$MISS" -lt 5 ] || { echo "FAIL: $MISS/500 sample images missing - wrong prefix"; exit 16; }

echo "=== [5/6] build model (patch12 + stem3) and forward one batch"
python - <<'PY'
import sys, torch
sys.path.insert(0, ".")
from crpuc.config import load_config
from crpuc.model.model import CrPuOCR
c = load_config(); c.model.stem_layers = 3; c.model.patch_size = 12
m = CrPuOCR(c.model)
x = torch.randn(1, 1, 200, 666)
with torch.no_grad():
    mem = m.encode_image(x)
print("params", f"{sum(p.numel() for p in m.parameters()):,}", "tokens", tuple(mem.shape))
assert mem.shape[-1] == c.model.d_model
PY

echo "=== [6/6] train $(date -u +%FT%TZ)"
python scripts/train.py \
  --train-manifest data/train_inst.tsv --dev-manifest data/dev_inst.tsv \
  --epochs 40 --warmup-epochs 0 \
  --batch-tokens 32768 --max-images 256 --attn-cap-elems 536870912 \
  --patch-size 12 --stem-layers 3 \
  --lr 2e-4 --decoder-lr-scale 0.1 --xattn-lr-scale 15 \
  --freeze-decoder-epochs 6 --token-dropout 0.15 \
  --num-workers 3 --device cuda:0 \
  --init-decoder /workspace/crpucocr/best.pth \
  --abort-on-xattn-drift 300 \
  --out-dir runs/STEM3_P12_40EP 2>&1 \
  | tee logs/stem3_p12.log | grep -aE "^epoch |lr groups|dropout|UNFROZEN|WARNING"
echo "=== done $(date -u +%FT%TZ)"
