# Arm G = E's exact recipe, 15 epochs, with a WIDER ENCODER + memory adapter.
#
#   E  (runs/E_h64_C_recipe): 106k h>=64 corpus, lr 7e-5, decoder x0.1,
#      cross-attn x0.1, warmup 0, dropout 0.1, token-dropout 0, pos table,
#      encoder 6L d384 (8,285,184) -> total 16,849,333
#   G  : same corpus, same optimiser/schedule/batching, same encoder DEPTH
#      (6 layers) — only the width changes: d384 -> d448, plus a Linear(448->384)
#      memory adapter. Encoder 10,353,152 + adapter 172,416 -> total 19,655,541,
#      i.e. within 2.4% of Netra L10_5e5's 19,203,084 (single variable vs E:
#      encoder width). 15 epochs instead of 10. Decoder warm start unchanged.
#
# Both cards are busy with E and F, so this waits for one to drop below 3 GB,
# polls every 60 s and records where it landed.

$root = "C:\Users\soeng\Documents\Projects\CrPuOCR"
$py   = "$root\.venv\Scripts\python.exe"
$log  = "$root\runs\G_queue.log"

while ($true) {
    $mem = @(& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    for ($i = 0; $i -lt $mem.Count; $i++) {
        $used = [int]($mem[$i] -replace '[^0-9]', '')
        if ($used -lt 3000) {
            $dev = "cuda:$i"
            $trainArgs = @(
              "$root\scripts\train.py",
              "--train-manifest", "D:/khmer-datasets/bilingual-filtered/train_106k_h64.tsv",
              "--dev-manifest",   "D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv",
              "--epochs", "15", "--warmup-epochs", "0",
              "--batch-tokens", "32768", "--max-images", "128", "--attn-cap-elems", "536870912",
              "--lr", "7e-5", "--decoder-lr-scale", "0.1", "--xattn-lr-scale", "0.1",
              "--token-dropout", "0", "--dropout", "0.1", "--pos-mode", "table",
              "--num-workers", "2", "--train-probe", "384",
              "--enc-d-model", "448", "--enc-layers", "6",
              "--init-decoder", "D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth",
              "--device", $dev, "--out-dir", "$root\runs\G_enc448_adapter_15ep"
            )
            Start-Process -FilePath $py -ArgumentList $trainArgs -WorkingDirectory $root `
                -RedirectStandardOutput "$root\runs\G.log" -RedirectStandardError "$root\runs\G.err" -WindowStyle Hidden
            "$(Get-Date -Format o) launched G on $dev (gpu used=$used MiB)" | Out-File $log -Append
            exit 0
        }
    }
    "$(Get-Date -Format o) both GPUs busy: $($mem -join ' / ') MiB" | Out-File $log -Append
    Start-Sleep -Seconds 60
}
