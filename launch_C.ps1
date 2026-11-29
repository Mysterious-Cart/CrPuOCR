# Arm C = faithful MIX_QK50 replica (the 57.18% recipe) on the new 106k corpus.
# Reproduces: lr 7e-5, decoder x0.1, cross-attn x0.1, warmup 0, NO token dropout,
# dropout 0.1, patch 8, 32k budget. Single-GPU (the original was DDP x2, noted as a
# documented difference rather than hidden).
$py = ".venv\Scripts\python.exe"
$C = @(
  "scripts/train.py",
  "--train-manifest", "D:/khmer-datasets/bilingual-filtered/train_106k_khmer.tsv",
  "--dev-manifest",   "D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv",
  "--epochs", "10", "--warmup-epochs", "0",
  "--batch-tokens", "32768", "--max-images", "128", "--attn-cap-elems", "536870912",
  "--lr", "7e-5", "--decoder-lr-scale", "0.1", "--xattn-lr-scale", "0.1",
  "--token-dropout", "0", "--dropout", "0.1", "--pos-mode", "table",
  "--num-workers", "2", "--train-probe", "384",
  "--init-decoder", "D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth",
  "--device", "cuda:1", "--out-dir", "runs/C_mixqk50_replica"
)
Start-Process -FilePath $py -ArgumentList $C -RedirectStandardOutput "runs/C.log" -RedirectStandardError "runs/C.err" -WindowStyle Hidden
"launched C (MIX_QK50 replica)"
