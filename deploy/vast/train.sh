#!/usr/bin/env bash
# Run CrPuOCR training on an already-provisioned Vast.ai instance.
# Usage: bash deploy/vast/train.sh <instance_id> [epochs=50] [nproc=all]
set -euo pipefail

ID="${1:?usage: train.sh <instance_id> [epochs] [nproc]}"
EPOCHS="${2:-50}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KEY="$HOME/.ssh/id_ed25519_vast"

export PATH="$HOME/.local/bin:$PATH"
VAST_API_KEY="$(awk -F= '/^VASTAI_API_KEY=/{print $2}' \
  "$HOME/AppData/Local/hermes/profiles/eli/.env")"
export VAST_API_KEY

SSHURL="$(vastai ssh-url "$ID" 2>/dev/null | tr -d '\r' | tail -1)"
case "$SSHURL" in ssh://*) ;; *) echo "no ssh url for $ID"; exit 1 ;; esac

HOST="$(printf '%s' "$SSHURL" | sed -E 's#ssh://([^@]+)@([^:]+):([0-9]+)#\2#')"
PORT="$(printf '%s' "$SSHURL" | sed -E 's#.*:([0-9]+)$#\1#')"
SSHOPT=(-i "$KEY" -p "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20)

GPUS=0
if [ "$3" != "" ]; then GPUS="$3"; else
  GPUS="$(ssh "${SSHOPT[@]}" "root@$HOST" 'python -c "import torch;print(torch.cuda.device_count())"' | tr -d '\r')"
fi

echo "==> $GPUS GPU(s); NCCL_P2P_DISABLE=1 (documented requirement), $EPOCHS epochs"
# -x ttys so the SSH session closing does not kill the run; log survives on the box.
ssh "${SSHOPT[@]}" "root@$HOST" \
  "cd /workspace && mkdir -p runs && NCCL_P2P_DISABLE=1 nohup torchrun --nproc_per_node=$GPUS scripts/train_ddp.py --epochs $EPOCHS > runs/\$(date +%Y%m%d-%H%M)_ddp.log 2>&1 & echo started pid \$!"

cat <<EOF

training launched detached. follow it with:

  ssh -i $KEY -p $PORT root@$HOST
  tail -f /workspace/runs/*_ddp.log

it stops when the watchdog destroys the box at the deadline, so copy
checkpoints off before then:

  scp -i $KEY -P $PORT -r root@$HOST:/workspace/runs ./runs-vast
EOF
