# Round 2: the round-1 arms diverged because base LR 2e-4 is too hot for this
# 106k corpus (loss rose monotonically; T3 only looked good while its warmup was
# still ramping). Both arms now use the rate that produced the best model (7e-5)
# and the same 2-epoch warmup, so the only differences are the variables under test.
#
# Arm A = control      : historical recipe (dropout 0.1, token-dropout 0.15, wd 0)
# Arm B = opt-floor    : dropout 0.05, token-dropout 0, wd 0.01
# pos-mode xy is deferred: it showed no epoch-1 benefit and one flag relaunches it
# later on whichever recipe wins.

$py = ".venv\Scripts\python.exe"
$common = @(
  "scripts/train.py",
  "--train-manifest", "D:/khmer-datasets/bilingual-filtered/train_106k_khmer.tsv",
  "--dev-manifest",   "D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv",
  "--epochs", "10", "--warmup-epochs", "2",
  "--batch-tokens", "32768", "--max-images", "128", "--attn-cap-elems", "536870912",
  "--lr", "7e-5", "--decoder-lr-scale", "0.1", "--xattn-lr-scale", "15",
  "--num-workers", "2", "--train-probe", "384", "--pos-mode", "table",
  "--init-decoder", "D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth"
)
$A = $common + @("--token-dropout", "0.15", "--dropout", "0.1",
                 "--device", "cuda:0", "--out-dir", "runs/A_control_7e5")
$B = $common + @("--token-dropout", "0", "--dropout", "0.05", "--weight-decay", "0.01",
                 "--device", "cuda:1", "--out-dir", "runs/B_optfloor_7e5")

Start-Process -FilePath $py -ArgumentList $A -RedirectStandardOutput "runs/A.log" -RedirectStandardError "runs/A.err" -WindowStyle Hidden
Start-Sleep -Seconds 2
Start-Process -FilePath $py -ArgumentList $B -RedirectStandardOutput "runs/B.log" -RedirectStandardError "runs/B.err" -WindowStyle Hidden
"launched A(control) + B(opt-floor) at lr 7e-5"
