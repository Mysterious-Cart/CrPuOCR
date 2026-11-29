#!/usr/bin/env bash
# Rent a Vast.ai GPU, upload CrPuOCR, install deps, smoke-verify, arm the watchdog.
# Usage: bash deploy/vast/up.sh <offer_id> [hours=1] [disk_gb=64]
# THIS SPENDS MONEY.
set -euo pipefail

OFFER_ID="${1:?usage: up.sh <offer_id> [hours] [disk_gb]}"
HOURS="${2:-1}"
DISK="${3:-64}"

IMAGE="pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
LEDGER="$HERE/ledger.tsv"
KEY="$HOME/.ssh/id_ed25519_vast"

export PATH="$HOME/.local/bin:$PATH"
VAST_API_KEY="$(awk -F= '/^VASTAI_API_KEY=/{print $2}' \
  "$HOME/AppData/Local/hermes/profiles/eli/.env")"
export VAST_API_KEY

[ -f "$KEY" ] || { echo "missing $KEY (passphrase-free key required)"; exit 1; }
[ -f "$LEDGER" ] || printf 'instance_id\toffer_id\tstarted_epoch\tdeadline_epoch\tstate\n' > "$LEDGER"

# Refuse to rent while another instance is still live.
if awk -F'\t' 'NR>1 && $5=="live"{found=1} END{exit !found}' "$LEDGER"; then
  echo "refusing to rent: a live instance is already in the ledger"
  awk -F'\t' 'NR>1 && $5=="live"{printf "  id=%s deadline=%s\n",$1,$4}' "$LEDGER"
  exit 1
fi

echo "==> creating instance from offer $OFFER_ID (\$${HOURS}h cap, ${DISK}GB disk)"
RESP="$(vastai create instance "$OFFER_ID" \
  --image "$IMAGE" --disk "$DISK" --ssh --direct \
  --label "crpucocr-$(date +%Y%m%d-%H%M)" --raw 2>&1)"

ID="$(printf '%s' "$RESP" | python -c "
import json,sys,re
raw=sys.stdin.read()
try:
    d=json.loads(raw); print(d.get('new_contract') or d.get('instance_id') or '')
except Exception:
    m=re.search(r'(?:new_contract|instance_id)[\"\\s:]+(\d+)',raw)
    print(m.group(1) if m else '')
" 2>/dev/null)"

if [ -z "$ID" ]; then
  echo "could not parse instance id. raw response:"; echo "$RESP"; exit 1
fi

NOW="$(date +%s)"
DEADLINE=$(( NOW + HOURS*3600 ))
printf '%s\t%s\t%s\t%s\t%s\n' "$ID" "$OFFER_ID" "$NOW" "$DEADLINE" live >> "$LEDGER"
echo "==> instance $ID  deadline $(date -d "@$DEADLINE" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "+${HOURS}h")"

echo "==> arming watchdog (destroys at deadline, independent of this shell)"
powershell -NoProfile -Command "Start-Process -WindowStyle Hidden bash -ArgumentList '\"$HERE/guard.sh\" $ID $DEADLINE'" >/dev/null 2>&1 || \
  nohup bash "$HERE/guard.sh" "$ID" "$DEADLINE" >/dev/null 2>&1 &
echo "    watchdog started"

echo "==> waiting for ssh"
SSHURL=""
for i in $(seq 1 90); do
  SSHURL="$(vastai ssh-url "$ID" 2>/dev/null | tr -d '\r' | tail -1 || true)"
  case "$SSHURL" in
    ssh://*) break ;;
    *) SSHURL=""; sleep 10 ;;
  esac
done
[ -n "$SSHURL" ] || { echo "instance never became ssh-reachable; it is still billing — run down.sh $ID"; exit 1; }
echo "    $SSHURL"

HOST="$(printf '%s' "$SSHURL" | sed -E 's#ssh://([^@]+)@([^:]+):([0-9]+)#\2#')"
PORT="$(printf '%s' "$SSHURL" | sed -E 's#.*:([0-9]+)$#\1#')"
SSHOPT=(-i "$KEY" -p "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20)

echo "==> uploading payload"
TAR="$HERE/crpucocr.tar.gz"
tar -czf "$TAR" -C "$REPO" \
  --exclude=runs --exclude=__pycache__ --exclude='*.pyc' --exclude=.git \
  crpuc data scripts configs docs
# scp needs -P for port; the -p in SSHOPT is ssh's "preserve times" and made scp
# treat the port number as a source file.
scp -i "$KEY" -P "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  "$TAR" "root@$HOST:/workspace/" 
ssh "${SSHOPT[@]}" "root@$HOST" 'cd /workspace && tar -xzf crpucocr.tar.gz && rm crpucocr.tar.gz && echo extracted'

echo "==> installing deps (torch already in image; requirements must not reinstall it)"
ssh "${SSHOPT[@]}" "root@$HOST" \
  'cd /workspace && python -c "import torch;print(torch.__version__, torch.cuda.device_count(),\"GPUs\")" && pip install -q -r requirements.txt && echo deps-ok'

echo "==> smoke verify"
ssh "${SSHOPT[@]}" "root@$HOST" 'cd /workspace && python scripts/smoke_verify.py' || \
  echo "    (smoke_verify returned non-zero — inspect before training)"

cat <<EOF

instance : $ID
ssh      : ssh -i $KEY -p $PORT root@$HOST
deadline : +${HOURS}h (watchdog armed)
next     : bash deploy/vast/train.sh $ID
destroy  : bash deploy/vast/down.sh $ID
EOF
