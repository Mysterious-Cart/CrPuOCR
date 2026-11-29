#!/usr/bin/env bash
# Long-lived trainer host for WSL. Started from Windows via PowerShell Start-Process so
# the wsl.exe session stays alive when the agent's tool calls end (a plain background
# child dies with the VM): each attempt resumes from last.pth, so a crash costs <= 1 epoch.
set -uo pipefail
cd /home/soeng/crpuocr
source /home/soeng/crpuocr-venv/bin/activate
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800
export CRPUOCR_RESUME=/home/soeng/crpuocr/runs/MIX_QK50/last.pth
LOG=/home/soeng/crpuocr/runs/mix_qk50.log

for attempt in 1 2 3 4 5; do
  echo "===== supervisor attempt $attempt $(date -u +%FT%TZ) =====" >> "$LOG"
  torchrun --nproc_per_node=2 --master_port=$((29690 + attempt)) \
    scripts/train_ddp.py \
    --train-manifest data/train_mix_local.tsv \
    --dev-manifest data/dev_local.tsv \
    --epochs 50 --warmup-epochs 0 \
    --batch-tokens 32768 --attn-cap-elems 536870912 \
    --lr 7e-5 --num-workers 2 --device cuda:0 \
    --init-decoder /mnt/d/khmer-datasets/netra-runs/models/L10_5e5/best.pth \
    --decoder-lr-scale 0.1 --xattn-lr-scale 0.1 \
    --qk-norm --abort-on-xattn-drift 300 \
    --out-dir /home/soeng/crpuocr/runs/MIX_QK50 >> "$LOG" 2>&1
  rc=$?
  echo "===== attempt $attempt exited rc=$rc $(date -u +%FT%TZ) =====" >> "$LOG"
  # 0 = finished all epochs, 3 = deliberate abort on drift: do not restart either
  [ "$rc" -eq 0 ] && break
  [ "$rc" -eq 3 ] && break
  grep -q "best teacher-forced CER" "$LOG" && tail -1 "$LOG" | grep -q "epochs" && break
  sleep 20
done
