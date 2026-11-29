#!/usr/bin/env bash
# Resumable upload to Vast instances.
#
# scp cannot resume and the uplink to Vast drops repeatedly mid-transfer, so this
# pushes only the missing tail with `tail -c +N | ssh 'cat >> file'` and loops until
# the remote size matches the local size. Cheap and exact; no rsync dependency.
set -uo pipefail
B=/c/Users/soeng/crpucocr-bundle
KEY=~/.ssh/id_ed25519_vast
SSHO="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=15 -o ConnectTimeout=15"

rsize() { ssh -i "$KEY" -p "$2" $SSHO root@"$1" "stat -c %s '$3' 2>/dev/null || echo 0" 2>/dev/null | tail -1; }

push() {  # host port local remote
  local h=$1 p=$2 lf=$3 rf=$4 sz cur
  sz=$(stat -c %s "$lf")
  for i in $(seq 1 60); do
    cur=$(rsize "$h" "$p" "$rf"); cur=${cur:-0}
    if [ "$cur" -ge "$sz" ]; then echo "   ok $(basename "$rf") $cur/$sz"; return 0; fi
    echo "   attempt $i: $(basename "$rf") $cur/$sz"
    tail -c +$((cur + 1)) "$lf" | ssh -i "$KEY" -p "$p" $SSHO root@"$h" "cat >> '$rf'" || sleep 3
  done
  echo "   FAILED $(basename "$rf")"; return 1
}

launch_arm() {  # host port patch maxi
  local h=$1 p=$2 patch=$3 maxi=$4
  ssh -i "$KEY" -p "$p" $SSHO root@"$h" "cd /workspace/crpucocr && rm -rf subset work && tar xzf data_subset.tgz && mkdir -p work && tar xzf code.tgz -C work && cd work && mkdir -p data logs runs && awk -F'\t' -v OFS='\t' 'NR>1{print \"/workspace/crpucocr/subset/\"\$1, \$2}' ../subset/train.tsv > data/train_inst.tsv && awk -F'\t' -v OFS='\t' 'NR>1{print \"/workspace/crpucocr/subset/\"\$1, \$2}' ../subset/dev.tsv > data/dev_inst.tsv && echo \"train=\$(wc -l < data/train_inst.tsv) dev=\$(wc -l < data/dev_inst.tsv) img=\$(ls ../subset/img | wc -l)\" && setsid nohup env MODE=arm PATCH=$patch MAXI=$maxi bash deploy/vast/job.sh > logs/job.log 2>&1 < /dev/null & sleep 10; tail -3 logs/job.log 2>/dev/null"
}

echo "=== ssh9 (P8) $(date +%H:%M)"
push ssh9.vast.ai 18250 "$B/data_subset.tgz" /workspace/crpucocr/data_subset.tgz && launch_arm ssh9.vast.ai 18250 8 128

echo "=== ssh3 (P16) $(date +%H:%M)"
ssh -i "$KEY" -p 22816 $SSHO root@ssh3.vast.ai 'rm -f /workspace/crpucocr/data.tgz /workspace/crpucocr/data_subset.tgz'
push ssh3.vast.ai 22816 "$B/data_subset.tgz" /workspace/crpucocr/data_subset.tgz && launch_arm ssh3.vast.ai 22816 16 512

echo "=== DONE $(date +%H:%M)"
