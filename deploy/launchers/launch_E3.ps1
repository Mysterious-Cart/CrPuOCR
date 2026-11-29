# Arm E: C's recipe on the h>=64 corpus, now that C has freed cuda:1.
$py = ".venv\Scripts\python.exe"
$E = @(
  "scripts/train.py",
  "--train-manifest", "D:/khmer-datasets/bilingual-filtered/train_106k_h64.tsv",
  "--dev-manifest",   "D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv",
  "--epochs", "10", "--warmup-epochs", "0",
  "--batch-tokens", "32768", "--max-images", "128", "--attn-cap-elems", "536870912",
  "--lr", "7e-5", "--decoder-lr-scale", "0.1", "--xattn-lr-scale", "0.1",
  "--token-dropout", "0", "--dropout", "0.1", "--pos-mode", "table",
  "--num-workers", "2", "--train-probe", "384",
  "--init-decoder", "D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth",
  "--device", "cuda:1", "--out-dir", "runs/E_h64_C_recipe"
)
Start-Process -FilePath $py -ArgumentList $E -RedirectStandardOutput "runs/E3.log" -RedirectStandardError "runs/E3.err" -WindowStyle Hidden
"launched E on cuda:1"
