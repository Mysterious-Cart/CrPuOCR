# Arm F = A2 + two changes: cross-attn LR scale 0.1 -> 0.3, and AdamW with wd 0.05.
# Also decodes greedy with a repetition penalty of 1.2 so looping is measured.
$py = ".venv\Scripts\python.exe"
$F = @(
  "scripts/train.py",
  "--train-manifest", "D:/khmer-datasets/bilingual-filtered/train_106k_khmer.tsv",
  "--dev-manifest",   "D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv",
  "--epochs", "10", "--warmup-epochs", "2",
  "--batch-tokens", "32768", "--max-images", "128", "--attn-cap-elems", "536870912",
  "--lr", "7e-5", "--decoder-lr-scale", "0.1", "--xattn-lr-scale", "0.3",
  "--optimizer", "adamw", "--weight-decay", "0.05",
  "--token-dropout", "0.15", "--dropout", "0.1", "--pos-mode", "table",
  "--num-workers", "2", "--train-probe", "384",
  "--repetition-penalty", "1.2",
  "--init-decoder", "D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth",
  "--device", "cuda:0", "--out-dir", "runs/F_xattn03_adamw05"
)
Start-Process -FilePath $py -ArgumentList $F -RedirectStandardOutput "runs/F.log" -RedirectStandardError "runs/F.err" -WindowStyle Hidden
"launched F on cuda:0"
