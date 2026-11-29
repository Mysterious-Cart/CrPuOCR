# CrPuOCR training log (native-resolution model)

Chronological record of the first training attempts. Numbers are from real runs;
every figure here was read back from a log or metrics.csv, never estimated.

## Setup

- Model: 16,849,333 params (6-layer encoder d=384/8 heads/FF 1024, 2-layer AR decoder),
  patch 8x8, width-only learned merge x1/2/4/8/16, `max_tokens_per_line=2048`.
- Pre-fix geometry: 16,553,653 params, budget 1024, factors to x8.
- Data: `data/train.tsv` 21,037 real lines, `data/dev.tsv` 3,004, `real_test.tsv` 6,013.
  Built by `scripts/prepare_data.py` (the shipped `build_manifests.py` cannot read the
  headerless source TSVs).
- Batching: `TokenBudgetBatchSampler`, `batch_tokens=12288` (~11 native lines per batch).
- bf16 autocast, Adam, warmup 5 epochs then cosine to 1e-6, grad clip 1.0.

## Bugs fixed before training (found by the implementing subagent, fixed in crpuc/)

1. `crpuc/data/collate.py:pad_tokens` — read `shape[-1]` as feature width, so 1-D label-id
   tensors produced a `(B, max_len, len)` tensor and raised. `collate_lines` could never
   pad labels. Now branches on `dim() == 1`.
2. `crpuc/model/model.py:encode_batch` — built `lengths` on CPU, so the padding mask was
   CPU and SDPA raised `attn_bias is on cpu` for CUDA images. This also made `eval.py`
   unusable on GPU. Lengths now follow the image device.
3. Token budget: the spec's arithmetic assumed H=48 (6 token rows). Real crops are ~28
   token rows, so 1024/x8 truncated 35% of lines. Now 2048/x16 → **0.8%** over all
   30,054 cached images (train 0.8%, dev 0.9%, test 0.8%).
4. `TokenBudgetBatchSampler` estimates cost with `max_factor=8` while the model uses 16 —
   conservative (batches slightly smaller than budget). Not fixed, harmless.

## Run 1 — 100-line overfit smoke (VERIFY_SMOKE)

60 epochs, `--smoke`, `--val-decode-lines 100`, workers 0.

| | teacher-forced CER | greedy CER |
|---|---|---|
| final (epoch 60) | **1.13%** | 8.26% |
| best | 1.13% | — |

9.3 s/epoch. An independent re-run of the subagent's command reached 0.85% (different
sampling), so the "gradients + masks + cross-attention are wired correctly" gate passes.
Note: this 100-line subset shows 10.5% truncation (atypical lines); corpus-wide is 0.8%.

## Run 2 — 6,000-line pilot (PILOT_6K)

15 epochs, 6,000 lines sampled randomly from the 21,037 (seed 20261124), 4 workers.

| epoch | lr | train loss | te_cer | greedy CER | s/epoch |
|---:|---|---:|---:|---:|---:|
| 0 | 2.0e-05 | 5.702 | 95.0% | 95.1% | 98.3 |
| 5 | 1.0e-04 | 3.169 | 78.2% | 96.5% | 79.3 |
| 10 | 5.1e-05 | 2.337 | 71.8% | 109.4% | 79.6 |
| 14 | 3.4e-06 | 2.045 | **70.4%** | 103.5% | 78.5 |

Reading: monotone decline, no instability, 1.16% truncation, 76 lines/s.
**This is a machinery gate, not a result** — ~4,400 optimizer steps is 1-2 orders of
magnitude short of what from-scratch OCR needs, and greedy CER above 100% means the
decoder still loops rather than emitting reference-length strings.

## Run 3 — full run (FULL_21K, launched 2026-11-24)

All 21,037 lines, 100 epochs, same schedule, `--device cuda:0`.
Projected from the pilot: ~3.5 min/epoch → ~6 h. Early-stop patience 8.

Decision rule recorded in advance: judge on **teacher-forced CER on dev** during training,
then confirm with **real_test CER** using `scripts/eval.py` — and never promote on the
1,000-line dev slice alone (in the chunked-model experiments every fine-tune looked fine on
dev while losing on test; promote on the 6,013-line test set).

## Run 4 — WSL2 + NCCL DDP on the 106k mix (2026-11-24)

Windows cannot do this: `torch.distributed.is_nccl_available()` is False (NCCL ships
Linux-only) and gloo's CUDA path segfaults. Under WSL2 the Linux wheel gives NCCL 2.27.3,
so real DDP works.

| setup | measured |
|---|---|
| torch in WSL | 2.8.0+cu128 (installed offline from a partially-downloaded uv cache) |
| DDP scaling, 6,000 lines | 1 GPU 107.9 s -> 2 GPU 62 s = **1.74x** |
| Windows `nn.DataParallel` (for comparison) | 1.64-1.89x |
| epoch on 105,868 lines, local ext4 + 16k tokens/rank | **409 s (259 lines/s)** |
| epoch on 105,868 lines, /mnt/d + 12k tokens/rank | 413 s (257 lines/s) |

### Bugs this surfaced (all fixed)

1. `Path(...).resolve()` on 108k paths under `/mnt/d` — 9p costs a syscall per component;
   loader construction stalled for minutes. Cache is now keyed on the manifest string.
2. `csv.DictReader` silently dropped **12,434 rows**: Khmer text containing a double quote
   opened a quoted field that swallowed following records, which also produced a
   39,468-character label and the crash `tensor a (1726) vs b (512)`. Manifests are now
   written with `csv.writer`; verified 105,868 rows, max label 78 tokens.
3. DDP aborted with "parameters that were not used in producing loss": the width-merge
   stages are conditional (factor 1 uses none, 16 uses all four). `find_unused_parameters=True`.
4. **Duplicate concurrent runs leaked CUDA contexts.** Two DDP jobs were alive at once;
   killing one left `[Not Found]` PIDs holding 6.4 GB per card, unreleasable without
   `wsl --shutdown`. Added a single-flight `.running` pidfile in train_ddp.py.

### The IO hypothesis was wrong

GPU utilisation was low (44-77%) with images on `/mnt/d`, so IO looked like the bottleneck.
Cloning 1.34 GB to ext4 and doubling the token budget changed the epoch from 413 s to 409 s.
The low utilisation was GPU **contention from the duplicate runs**, not disk. Training is
compute-bound at ~62k tokens/s per GPU; the real levers are kernel efficiency
(`torch.compile`) or fewer tokens per line, not IO.

## Run 5 — diagnosing the teacher-forced vs greedy gap (2026-11-24)

At epoch 18/40 the DDP run reported teacher-forced (TF) CER 56.9% but greedy CER
103.4% -- a 46-point gap. The chunked model's equivalent gap is ~6 points, so three
tests were run before blaming the schedule.

| test | result | what it rules out |
|---|---|---|
| decode with an all-zero memory | output changes completely (0/6 identical, mean max logit delta 9.27) | cross-attention is dead |
| TF with images rotated by one position | CER 0.510 -> 0.808 (**+30 points**) | decoder ignores the image / copy shortcut |
| greedy on clean synthetic lines | CER 0.937, e.g. "PUPIN MEDAL ( 1991 )" -> "the conting the was the" | this is a real-photograph domain problem |
| greedy on lines seen 18 times in training | same failure as unseen lines | decode-path bug (a memorised line cannot be reproduced) |
| TF CER on train lines vs dev lines | 0.579 vs 0.510 | overfitting |

**Verdict: underfitting, not a bug.** No train/val gap (0.58 vs 0.51) while training
loss sits at 1.2 (the chunked model reached 0.10), and the same architecture memorises
100 lines to 1.13% CER in 60 epochs. Capacity is fine; the model has not had the steps
to learn to read native-resolution lines, so free-running output is dominated by the
language prior (greedy emits frequent corpus phrases such as
"បាន បង្កើតឡើងវិញ" regardless of the image).

Two secondary causes are worth testing later: the effective token scale varies 16x
across samples (synth 8 px/token at factor 1, long real lines 32-128 px/token at
factor 4-16), and the conditional merge stages receive inconsistent gradients.

**What this means:** the native-resolution architecture is ~2x slower to converge than
the chunked model on the same 106k corpus (50k steps -> TF 51% vs the chunked model's
24% greedy at 66k steps). It is not competitive at 40 epochs; closing the gap needs a
much longer schedule or a different token-scale strategy. The one metric where it
already wins is coeng survival (85.9% at a 103% CER checkpoint, vs 13.7% for the
chunked model on synthetic-219).
