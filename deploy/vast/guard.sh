#!/usr/bin/env bash
# Watchdog: destroy one instance at its deadline. Survives this shell/session.
# Usage: bash deploy/vast/guard.sh <instance_id> <deadline_epoch>
set -uo pipefail

ID="${1:?usage: guard.sh <instance_id> <deadline_epoch>}"
DEADLINE="${2:?usage: guard.sh <instance_id> <deadline_epoch>}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LEDGER="$HERE/ledger.tsv"
LOG="$HERE/guard.log"

export PATH="$HOME/.local/bin:$PATH"
VAST_API_KEY="$(awk -F= '/^VASTAI_API_KEY=/{print $2}' \
  "$HOME/AppData/Local/hermes/profiles/eli/.env")"
export VAST_API_KEY

log() { printf '%s guard[%s] %s\n' "$(date -u +%FT%TZ)" "$ID" "$*" >> "$LOG"; }

log "armed, deadline=$DEADLINE"

while :; do
  NOW="$(date +%s)"
  LEFT=$(( DEADLINE - NOW ))
  if [ "$LEFT" -le 0 ]; then break; fi
  # if the instance is already gone, stop watching
  STATE="$(vastai show instances --raw 2>/dev/null | python -c "
import json,sys
try: d=json.load(sys.stdin)
except Exception: sys.exit(2)
print(next((str(i.get('actual_status') or i.get('cur_state') or 'unknown') for i in d if str(i.get('id'))=='$ID'), 'gone'))
" 2>/dev/null)" || STATE="unknown"
  if [ "$STATE" = "gone" ]; then
    log "instance no longer present, exiting"
    awk -F'\t' -v id="$ID" 'BEGIN{OFS="\t"} $1==id{$5="gone"} {print}' "$LEDGER" > "$LEDGER.tmp" && mv "$LEDGER.tmp" "$LEDGER"
    exit 0
  fi
  log "alive (status=$STATE) ${LEFT}s left"
  sleep 60
done

log "deadline reached — destroying"
vastai destroy instance "$ID" 2>&1 | tail -3 >> "$LOG"
sleep 15
if vastai show instances --raw 2>/dev/null | grep -q "\"id\": *$ID\b"; then
  log "DESTROY FAILED — still listed. RETRY MANUALLY: vastai destroy instance $ID"
else
  log "verified gone"
  awk -F'\t' -v id="$ID" 'BEGIN{OFS="\t"} $1==id{$5="destroyed"} {print}' "$LEDGER" > "$LEDGER.tmp" && mv "$LEDGER.tmp" "$LEDGER"
fi
