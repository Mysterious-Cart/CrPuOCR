#!/usr/bin/env bash
# Container entrypoint: clone/refresh the code, warm the compile cache once, then run.
#
# Commands:
#   train     build manifests if needed, warm the cache, exec the trainer
#   warm      only warm the torch.compile cache (used to preload it on a fresh box)
#   shell     drop into bash for debugging
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/Mysterious-Cart/CrPuOCR.git}"
WORK="${WORK:-/workspace/crpucocr}"
CACHE="${TORCHINDUCTOR_CACHE_DIR:-/opt/torch-cache}"
STAMP="$CACHE/.warm-stamp"

log() { printf '[entrypoint] %s\n' "$*"; }

fetch_code() {
    if [ -d "$WORK/.git" ]; then
        log "updating code in $WORK"
        git -C "$WORK" fetch --depth 1 origin main
        git -C "$WORK" reset --hard origin/main
    else
        log "cloning $REPO_URL"
        mkdir -p "$(dirname "$WORK")"
        git clone --depth 1 "$REPO_URL" "$WORK"
    fi
    log "commit: $(git -C "$WORK" rev-parse --short HEAD)"
}

# Inductor compiles the graph on first use; on this model that is minutes, and doing it
# mid-epoch would distort the first epoch's timing. Warm with the real training shapes
# and stamp the cache so subsequent containers skip it.
warm_cache() {
    if [ -f "$STAMP" ]; then
        log "compile cache already warm ($(cat "$STAMP"))"
        return 0
    fi
    log "warming torch.compile cache (this happens once per image)"
    python "$WORK/scripts/warm_compile.py" --out "$STAMP"
}

case "${1:-train}" in
    warm)
        fetch_code
        warm_cache
        ;;
    shell)
        exec bash
        ;;
    train)
        fetch_code
        warm_cache
        shift || true
        # The image carries the run's checkpoint, so a fresh box continues exactly where
        # this one stopped (weights + Adam moments + epoch + batch step). An explicit
        # --resume from the caller always wins.
        if [ -f /opt/checkpoints/last.pth ] && ! printf '%s ' "$@" | grep -q -- '--resume'; then
            log "resuming from baked checkpoint /opt/checkpoints/last.pth"
            set -- "$@" --resume /opt/checkpoints/last.pth
        fi
        log "starting trainer: $*"
        exec python "$WORK/scripts/train.py" "$@"
        ;;
    *)
        exec "$@"
        ;;
esac
