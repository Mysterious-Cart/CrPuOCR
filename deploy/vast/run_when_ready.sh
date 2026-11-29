#!/usr/bin/env bash
# Runs ON the instance: wait for the corpus tarball to finish uploading, verify it
# byte-for-byte, extract, write instance manifests, then launch arm F.
# Started with nohup so the local uploader can die without killing the job.
set -uo pipefail
ulimit -n 65536 2>/dev/null || true
cd /workspace/crpucocr || exit 1
mkdir -p logs runs work

WANT_SIZE=2859294720
WANT_MD5="0a94db85f616d69173baef160864ae7b"
LOG=logs/wait.log
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" >> "$LOG"; }

log "watcher up: want $WANT_SIZE bytes"
for i in $(seq 1 300); do
    SZ=$(stat -c %s data_subset.tgz 2>/dev/null || echo 0)
    log "size=$SZ"
    if [ "$SZ" -ge "$WANT_SIZE" ]; then
        for t in 1 2 3 4 5; do
            GOT=$(md5sum data_subset.tgz | cut -d' ' -f1)
            if [ "$GOT" = "$WANT_MD5" ]; then log "md5 OK on try $t"; break; fi
            log "md5 mismatch (try $t): $GOT"
            sleep 20
        done
        GOT=$(md5sum data_subset.tgz | cut -d' ' -f1)
        [ "$GOT" = "$WANT_MD5" ] || { log "ABORT md5 $GOT"; exit 1; }
        break
    fi
    sleep 30
done

mask_size=$(stat -c %s data_subset.tgz 2>/dev/null || echo 0)
[ "$mask_size" -eq "$WANT_SIZE" ] || { log "ABORT size $mask_size"; exit 1; }

log "extracting corpus"
rm -rf subset
tar xf data_subset.tgz || { log "ABORT untar"; exit 1; }
log "images: $(find subset/img -type f | wc -l)"

log "unpacking code"
rm -rf work && mkdir -p work
tar xzf code.tgz -C work || { log "ABORT code untar"; exit 1; }

cd work || exit 1
mkdir -p data logs runs
{ printf 'image\ttext\n'; awk -F'\t' -v OFS='\t' 'NR>1{print "/workspace/crpucocr/subset/" $1, $2}' ../subset/train.tsv; } > data/train_inst.tsv
{ printf 'image\ttext\n'; awk -F'\t' -v OFS='\t' 'NR>1{print "/workspace/crpucocr/subset/" $1, $2}' ../subset/dev.tsv; } > data/dev_inst.tsv
log "manifests: train=$(wc -l < data/train_inst.tsv) dev=$(wc -l < data/dev_inst.tsv)"

python -m pip install -q --no-input pillow 2>&1 | tail -1
log "launching arm F"
bash deploy/vast/exp_a2_xattn03_adamw05.sh > logs/F.log 2>&1
log "job exited rc=$?"
