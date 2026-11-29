# Resuming training on another machine

Everything needed to continue the patch-16 / 1.24 M-line run (`F_p16_1p24m_local`)
from a checkpoint. No cache, venv, or dataset tarball is in git — they are artefacts.

## 1. What to fetch

| artefact | where | size |
|---|---|---|
| this code | `git clone <repo>` | ~5 MB |
| checkpoints | release asset `checkpoints-<run>.tar` | ~200 MB each (`best.pth`, `last.pth`, `final.pth`) |
| image size cache | release asset `image_sizes_cache.json` **or** regenerate (step 3) | 44–120 MB |
| 1.24 M corpus | `Mysterious-Cart/crpucocr-khmer-1p5m` on HF (private) | 36.9 GB |
| Netra decoder warm start | `netra-runs/models/L10_5e5/best.pth` | 74 MB |

## 2. Environment

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install pillow pyyaml huggingface_hub
```

Check `train.py --help` shows `--resume` and `--ckpt-every-steps`; if not, the clone is old.

## 3. Data

```bat
:: corpus (private HF repo)
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download as s; print(s(repo_id='Mysterious-Cart/crpucocr-khmer-1p5m', repo_type='dataset', local_dir='work/data', allow_patterns=['corpus.tar.part-*','train.tsv','eval_real.tsv','SHA256SUMS']))"

:: verify every part before unpacking (HF serves truncated blobs occasionally)
.venv\Scripts\python.exe deploy\verify_corpus.py work/data --repo Mysterious-Cart/crpucocr-khmer-1p5m

:: unpack
cd work\data && type corpus.tar.part-* | tar -xf - && cd ..\..

:: token-bounded manifests (decoder positional table is fixed at 512)
.venv\Scripts\python.exe scripts\build_token_bounded_manifest.py --source work\data\train.tsv --out work\data\train_b.tsv --n 1240000 --max-tokens 500 --root work\data --no-header --candidates 1240000
.venv\Scripts\python.exe scripts\build_token_bounded_manifest.py --source work\data\eval_real.tsv --out work\data\dev_b.tsv --n 2400 --max-tokens 500 --root work\data --no-header --candidates 9600

:: image sizes: 1.24M opens. Parallel version takes ~5 min instead of ~30.
.venv\Scripts\python.exe scripts\prewarm_sizes.py --manifest work\data\train_b.tsv --workers 16
```

Override `train_manifest` / `dev_manifest` in the arm dict if your paths differ.

## 4. Resume

```bat
:: put the checkpoint where the run expects it
mkdir runs\F_p16_1p24m_local
copy /Y best.pth last.pth runs\F_p16_1p24m_local\

python deploy\resume_run.py --preset p16_local --epochs 20
```

`--resume` restores **weights + Adam moments + epoch counter + batch step + best dev
CER**, then continues the *remaining* epochs of the same cosine schedule. It does not
restart the LR at peak.

If it lands mid-epoch (`step > 0`), the loader skips forward to that batch, so an
interrupted epoch costs minutes, not the whole epoch.

### Arm geometry (must match the checkpoint)

| | |
|---|---|
| model | 16,923,061 params, encoder d384 ×6L, decoder d384 (Netra warm start), **patch 16** |
| batch | `batch_tokens=16384`, `max_images=96` (a 16 GB card caps this, not the token budget) |
| optimiser | AdamW fused, wd 0.05, LR 7e-5 / 7e-6 / 2.1e-6, warmup 2 + cosine → 1e-6 |
| regularisation | dropout 0.1, memory-token dropout 0.15 |
| schedule | 20 epochs |

Changing batch geometry on resume is legitimate but changes the step numbering — the
resume then restarts the epoch rather than skipping.

## 5. What the run had achieved at the handoff

| ep | loss | train TF | dev TF (real-world) | greedy |
|---|---|---|---|---|
| 1 | 2.4570 | 59.66% | 70.92% | 137.8% |
| 2 | 2.3395 | 58.35% | 71.59% | 105.1% |
| 3 | 2.2464 | 56.70% | 71.39% | 104.0% |

Train/dev gap ≈ 15 pt because dev is `eval_real` (real-world crops) while training is
~80% synthetic. That gap, not the LR, is the open question.
