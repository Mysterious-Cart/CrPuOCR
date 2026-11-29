$root = "C:\Users\soeng\Documents\Projects\CrPuOCR"
$py   = "$root\.venv\Scripts\python.exe"

$trainArgs = @(
  "$root\scripts\train.py",
  "--train-manifest", "D:/khmer-datasets/bilingual-filtered/train_106k_h64.tsv",
  "--dev-manifest",   "D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv",
  "--epochs", "15", "--warmup-epochs", "0",
  "--batch-tokens", "32768", "--max-images", "128", "--attn-cap-elems", "536870912",
  "--lr", "7e-5", "--decoder-lr-scale", "0.1", "--xattn-lr-scale", "3",
  "--mem-proj-lr-scale", "1",
  "--token-dropout", "0", "--dropout", "0.1", "--pos-mode", "table",
  "--num-workers", "2", "--train-probe", "384",
  "--enc-d-model", "448", "--enc-layers", "6",
  "--init-decoder", "D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth",
  "--device", "cuda:1", "--out-dir", "$root\runs\G_enc448_adapter_15ep"
)
Start-Process -FilePath $py -ArgumentList $trainArgs -WorkingDirectory $root `
    -RedirectStandardOutput "$root\runs\G.log" -RedirectStandardError "$root\runs\G.err" -WindowStyle Hidden
"$(Get-Date -Format o) launched G on cuda:1" | Out-File "$root\runs\G_queue.log" -Append
Write-Output "launched"
