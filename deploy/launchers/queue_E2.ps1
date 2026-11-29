# Queue arm A2 = A's recipe with cross-attention at x0.1 (instead of x15).
#
# A  : lr 7e-5, dec x0.1, xattn x15, warmup 2, dropout 0.1, token-dropout 0.15
# A2 : lr 7e-5, dec x0.1, xattn x0.1, warmup 2, dropout 0.1, token-dropout 0.15
# C  : lr 7e-5, dec x0.1, xattn x0.1, warmup 0, dropout 0.1, token-dropout 0
#
# So A2 vs C isolates exactly (warmup + token dropout); A2 vs A isolates the
# cross-attention rate at the pipeline's other settings.
#
# Both cards are busy with C and E, so this waits for one to drop below 3 GB
# before starting - polling every 60 s, and recording where it landed.

$py = ".venv\Scripts\python.exe"
$log = "runs/E2_queue.log"

while ($true) {
    $mem = @(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    for ($i = 0; $i -lt $mem.Count; $i++) {
        $used = [int]($mem[$i] -replace '[^0-9]', '')
        if ($used -lt 3000) {
            $dev = "cuda:$i"
            $a = @(
              "scripts/train.py",
              "--train-manifest", "D:/khmer-datasets/bilingual-filtered/train_106k_h64.tsv",
              "--dev-manifest",   "D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv",
              "--epochs", "10", "--warmup-epochs", "2",
              "--batch-tokens", "32768", "--max-images", "128", "--attn-cap-elems", "536870912",
              "--lr", "7e-5", "--decoder-lr-scale", "0.1", "--xattn-lr-scale", "0.1",
              "--token-dropout", "0.15", "--dropout", "0.1", "--pos-mode", "table",
              "--num-workers", "2", "--train-probe", "384",
              "--init-decoder", "D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth",
              "--device", $dev, "--out-dir", "runs/E_h64_C_recipe"
            )
            Start-Process -FilePath $py -ArgumentList $a -RedirectStandardOutput "runs/E2.log" -RedirectStandardError "runs/E2.err" -WindowStyle Hidden
            "$(Get-Date -Format o) launched E on $dev (gpu used=$used MiB)" | Out-File $log -Append
            exit 0
        }
    }
    "$(Get-Date -Format o) both GPUs busy: $($mem -join ' / ') MiB" | Out-File $log -Append
    Start-Sleep -Seconds 60
}
