# Arm D = C's LR structure + the opt-floor regularisation knobs.
# C : lr 7e-5, dec x0.1, xattn x0.1, warmup 0, dropout 0.1, token-dropout 0.15, wd 0
# D : lr 7e-5, dec x0.1, xattn x0.1, warmup 0, dropout 0.05, token-dropout 0,    wd 0.01
# Only the regularisation/optimiser knobs differ, so D vs C isolates them cleanly.
$py = ".venv\Scripts\python.exe"
$D = @(
  "scripts/train.py",
  "--train-manifest", "D:/khmer-datasets/bilingual-filtered/train_106k_khmer.tsv",
  "--dev-manifest",   "D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv",
  "--epochs", "10", "--warmup-epochs", "0",
  "--batch-tokens", "32768", "--max-images", "128", "--attn-cap-elems", "536870912",
  "--lr", "7e-5", "--decoder-lr-scale", "0.1", "--xattn-lr-scale", "0.1",
  "--token-dropout", "0", "--dropout", "0.05", "--weight-decay", "0.01",
  "--pos-mode", "table", "--num-workers", "2", "--train-probe", "384",
  "--init-decoder", "D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth",
  "--device", "cuda:0", "--out-dir", "runs/D_optfloor_C_lr"
)
Start-Process -FilePath $py -ArgumentList $D -RedirectStandardOutput "runs/D.log" -RedirectStandardError "runs/D.err" -WindowStyle Hidden
"launched D (opt-floor at C's LR)"
