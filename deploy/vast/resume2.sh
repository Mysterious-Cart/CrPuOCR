#!/usr/bin/env bash
# Self-healing upload: each pass re-reads the remote byte count, appends from there,
# and repeats until the file matches. Survives connection resets without restarting.
set -uo pipefail
F=/c/Users/soeng/crpucocr-bundle/data_subset.tgz
K=$HOME/.ssh/id_ed25519_vast
H=ssh7.vast.ai
P=39354
T=2859294720
LOG=/c/Users/soeng/crpucocr-bundle/resume2.log

log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*" >> "$LOG"; }

sign() { ssh -i "$K" -p "$P" -o StrictHostKeyChecking=no -o ConnectTimeout=20 \
        -o ServerAliveInterval=20 root@$H "stat -c %s /workspace/crpucocr/data_subset.tgz 2>/dev/null || echo 0" \
        2>/dev/null | tr -d '\r' | tail -1; }

for pass in 1 2 3 4 5 6 7 8; do
    CUR=$(sign); CUR=${CUR:-0}
    log "pass $pass: have $CUR / $T ($(( CUR * 100 / T ))%)"
    if [ "$CUR" -ge "$T" ]; then log "COMPLETE"; exit 0; fi
    tail -c +$((CUR + 1)) "$F" | ssh -i "$K" -p "$P" -o StrictHostKeyChecking=no \
        -o ServerAliveInterval=20 -o ServerAliveCountMax=4 root@$H \
        "cat >> /workspace/crpucocr/data_subset.tgz"
    log "pass $pass: pipe ended rc=$?"
    sleep 5
done
log "gave up after 8 passes"
exit 1
