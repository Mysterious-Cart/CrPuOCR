#!/usr/bin/env bash
# Resume the corpus upload from whatever byte the instance already has.
# Uses tail+ssh cat instead of scp because scp cannot append; this also survives
# the remote file being partially written.
set -uo pipefail
F=/c/Users/soeng/crpucocr-bundle/data_subset.tgz
H=ssh7.vast.ai
P=39354
K=$HOME/.ssh/id_ed25519_vast
TOTAL=2859294720
LOG=/c/Users/soeng/crpucocr-bundle/resume_upload.log

log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*" >> "$LOG"; }

CUR=$(ssh -i "$K" -p "$P" -o StrictHostKeyChecking=no -o ConnectTimeout=15 root@$H \
      "stat -c %s /workspace/crpucocr/data_subset.tgz 2>/dev/null || echo 0" 2>/dev/null | tr -d '\r')
CUR=${CUR:-0}
log "resuming from $CUR of $TOTAL"

if [ "$CUR" -ge "$TOTAL" ]; then
    log "already complete"
    exit 0
fi

tail -c +$((CUR + 1)) "$F" | ssh -i "$K" -p "$P" -o StrictHostKeyChecking=no \
    -o ServerAliveInterval=15 -o ServerAliveCountMax=6 root@$H \
    "cat >> /workspace/crpucocr/data_subset.tgz" 2>>"$LOG"
rc=$?
NEW=$(ssh -i "$K" -p "$P" -o StrictHostKeyChecking=no root@$H \
      "stat -c %s /workspace/crpucocr/data_subset.tgz" 2>/dev/null | tr -d '\r')
log "pipe rc=$rc, remote now $NEW / $TOTAL"
