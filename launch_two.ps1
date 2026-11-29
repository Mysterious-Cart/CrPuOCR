$py = ".venv\Scripts\python.exe"
$common = @("--train-manifest","D:/khmer-datasets/bilingual-filtered/train_106k_khmer.tsv",
            "--dev-manifest","D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv",
            "--epochs","10","--batch-tokens","32768","--max-images","128",
            "--attn-cap-elems","536870912","--lr","2e-4","--decoder-lr-scale","0.1",
            "--xattn-lr-scale","15","--num-workers","2",
            "--init-decoder","D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth",
            "--train-probe","384")
$a = @("scripts/train.py") + $common + @("--warmup-epochs","0","--token-dropout","0.15","--pos-mode","xy",
                 "--device","cuda:0","--out-dir","runs/T1_posxy_10ep")
$b = @("scripts/train.py") + $common + @("--warmup-epochs","2","--token-dropout","0","--dropout","0.05",
                 "--weight-decay","0.01","--pos-mode","table",
                 "--device","cuda:1","--out-dir","runs/T3_optfloor_10ep")
Start-Process -FilePath $py -ArgumentList $a -RedirectStandardOutput "runs/T1.log" -RedirectStandardError "runs/T1.err" -WindowStyle Hidden
Start-Sleep -Seconds 2
Start-Process -FilePath $py -ArgumentList $b -RedirectStandardOutput "runs/T3.log" -RedirectStandardError "runs/T3.err" -WindowStyle Hidden
"launched"
