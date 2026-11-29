# Arm E = C's recipe on the resolution-filtered corpus.
# C: 106,000 lines sampled from ALL Khmer rows (37% of them <64 px tall)
# E: 106,000 lines sampled only from rows with height >= 64 px
# Same count, same recipe -> isolates the resolution hypothesis (M1).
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
  "--device", "cuda:0", "--out-dir", "runs/E_h64_C_recipe"
)
Start-Process -FilePath $py -ArgumentList $E -RedirectStandardOutput "runs/E.log" -RedirectStandardError "runs/E.err" -WindowStyle Hidden
"launched E (h>=64 corpus, C recipe)"
