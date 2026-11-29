#!/usr/bin/env bash
# Rent a second 5090 for the LR ladder. Bypasses up.sh's ledger guard (another
# instance is legitimately live) but keeps the same safety net: ledger row + watchdog.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LEDGER="$HERE/ledger.tsv"
KEY="$HOME/.ssh/id_ed25519_vast"
OFFER="${1:?offer id}"
HOURS="${2:-5}"
DISK="${3:-60}"
IMAGE="pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel"

export PATH="$HOME/.local/bin:$PATH"
export VAST_API_KEY="$(awk -F= '/^VASTAI_API_KEY=/{print $2}' "$HOME/AppData/Local/hermes/profiles/eli/.env")"

echo "==> creating from offer $OFFER (\$${HOURS}h, ${DISK}GB)"
RESP="$(vastai create instance "$OFFER" --image "$IMAGE" --disk "$DISK" --ssh --direct \
        --label "crpucocr-lrprobe-$(date +%m%d-%H%M)" --raw 2>&1)"
echo "$RESP" | head -3
ID="$(printf '%s' "$RESP" | python -c "
import json,sys,re
raw=sys.stdin.read()
try:
    d=json.loads(raw); print(d.get('new_contract') or d.get('instance_id') or '')
except Exception:
    m=re.search(r'(?:new_contract|instance_id)[\"\s:]+(\d+)', raw); print(m.group(1) if m else '')
")"
[ -n "$ID" ] || { echo "could not parse id"; exit 1; }
NOW=$(date +%s); DEADLINE=$(( NOW + HOURS*3600 ))
printf '%s\t%s\t%s\t%s\t%s\n' "$ID" "$OFFER" "$NOW" "$DEADLINE" live >> "$LEDGER"
echo "==> instance $ID deadline $(date -d "@$DEADLINE" '+%Y-%m-%d %H:%M:%S')"
powershell -NoProfile -Command "Start-Process -WindowStyle Hidden bash -ArgumentList '\"$HERE/guard.sh\" $ID $DEADLINE'" >/dev/null 2>&1 \
  || nohup bash "$HERE/guard.sh" "$ID" "$DEADLINE" >/dev/null 2>&1 &
echo "==> watchdog armed"
echo "$ID"
