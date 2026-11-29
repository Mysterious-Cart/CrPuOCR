# CrPuOCR — architecture explainer

A native-resolution Khmer text-line recogniser, built as a replacement candidate for the
chunk-and-merge SE-Transformer currently in production.

Every number in this document was read from the live model, the training logs, or the
evaluation runs — none are estimates. Where something is unknown, it says so.

**Status at time of writing:** architecture implemented, trained for 20 epochs on 105,868
lines, **not competitive yet** (see §6). The training is useful as a diagnostic, not as a
result.

---

## 1. Why this architecture exists

The production model resizes every line crop to 48 px tall and slices it into 100 px wide
chunks with 16 px overlap. Two measured failures follow from that:

| failure | cause | measured |
|---|---|---|
| coeng subscripts destroyed | a chunk boundary cuts a glyph every 84 px | only **13.7%** of coeng subscripts survive (`synthetic-219` run) |
| small text blurred, thin strokes lost | 48 px height gives a coeng subscript ~5 px | — |

CrPuOCR removes both by never resizing and never chunking: the whole line is encoded as a
single transformer sequence at native pixel resolution.

![pipeline](figures/fig1_pipeline.png)

---

## 2. The pipeline, stage by stage

A line crop is grayscale, normalised `(x − 0.5) / 0.5`, and fed in at its native size.
The median crop in our corpus is **224 × 1503 px**.

### 2.1 PatchTokenizer — 7.2% of parameters

`Conv2d(1 → 384, kernel 8×8, stride 8)` turns the image into a grid of patch embeddings.
For the median line that grid is `ceil(224/8) × ceil(1503/8)` = **28 × 188 = 5,264 tokens**,
far too many to attend over, so the patchifier compresses — but only horizontally.

![patchify](figures/fig2_patchify.png)

Four learned merge stages, each `Conv2d(384 → 384, kernel (1,2), stride (1,2))` followed by
`GroupNorm(1, 384)` and `GELU`:

| factor | tokens for the median line | horizontal scale |
|---:|---:|---|
| ×1 | 5,264 | 8 px per token |
| ×2 | 2,632 | 16 px |
| ×4 | 1,316 | 32 px |
| ×8 | 658 | 64 px |
| ×16 | 329 | 128 px |

Three design decisions worth calling out:

- **Width only, never height.** Khmer stacks information vertically — superscript vowel
  signs above the base consonant, coeng subscripts below, roughly 2.5–3× x-height. Vertical
  subsampling destroys exactly what the model needs; horizontal subsampling costs far less.
- **A strided conv, not `interpolate`.** Bilinear resampling can only report values on its
  sampling grid — a thin stroke or small subscript falling between grid points is simply
  lost. A convolution has learnable filters and can aggregate neighbouring evidence.
- **Box-filter initialisation.** Each merge conv is initialised as a per-channel 0.5/0.5
  average, so an untrained downsample averages adjacent evidence instead of scrambling it.

**The budget rule at inference** is deterministic: pick the smallest factor in
`{1, 2, 4, 8, 16}` such that `ceil(H/8) × ceil(W/(8·f)) ≤ 2,048`. Measured over all
**30,054** images in the corpus: median **1,054 tokens/line**, p95 **1,922**, and **0.8%** of
lines exceed the budget (those are whole sign/poster crops, dropped from training rather than
truncated, so the label always matches the pixels).

> Honest caveat: `GroupNorm` is used rather than `BatchNorm` because batches are ragged and
> batch statistics would be meaningless — this is a real bug class, caught during
> implementation.

### 2.2 PositionalEmbed2D — 4.8% of parameters

A learned table per axis — `(1, 384, 64)` for height, `(1, 384, 2048)` for width — each
bilinearly resized to the current token grid and **added**:

```
pos[h, w] = table_h(h) + table_w(w)
```

This is the NaViT / SigLIP-2 NaFlex decomposition. A flat learned table indexed by token
number breaks the moment sequence length varies, and a learned 2-D absolute table does not
extrapolate past its training grid. Separable tables plus resizing handle arbitrary
`(h_tokens, w_tokens)` without retraining, and they keep the horizontal axis (reading order)
distinct from the vertical (subscripts sit low, vowel signs sit high).

### 2.3 Encoder — 49.2% of parameters (8.29 M)

Six pre-LN transformer layers, `d_model = 384`, 8 heads (head_dim 48), FF 1024, dropout 0.1,
bidirectional self-attention with a key-padding mask so ragged batches can share a tensor.

Six layers is a deliberate increase over the production model's two: a native-resolution line
is 1,000+ tokens with long-range dependencies, where a chunk was only 64 tokens.

### 2.4 Decoder — 38.8% of parameters (6.55 M)

Two layers, ported **verbatim** from Netra so weights, ids and conventions match:

- token embedding 2,101 → 384, learned positional embedding as an `nn.Parameter` (max_len 512)
- causal self-attention, then cross-attention over the encoder memory, then FFN 384 → 1536 → 384
- post-norm, embeddings *not* scaled by `√d_model`, sequence-first tensors internally
- `Linear(384 → 2,101)` to logits; teacher forcing during training, greedy (beam 1) at inference, cap 512 tokens

Keeping the port byte-compatible matters: the same decoder works in the production model, so
a decoder-caused regression would be obvious rather than ambiguous.

### 2.5 No BiLSTM

The production model carries a BiLSTM whose only job is to smooth over chunk seams. With no
chunks there are no seams, so it is removed. That is 16.85 M parameters total instead of 19.59 M.

### Parameter budget

| module | parameters | share |
|---|---:|---:|
| PatchTokenizer | 1,207,680 | 7.2% |
| PositionalEmbed2D | 811,008 | 4.8% |
| Encoder (6 layers) | 8,285,184 | 49.2% |
| Decoder (2 layers) | 6,545,461 | 38.8% |
| **total** | **16,849,333** | 100% |

---

## 3. Tokenizer and output

Khmer cluster segmentation (KCC) with Netra's shipped 2,101-token vocabulary, so text
comparisons against the production model stay apples-to-apples:

| token | id |
|---|---:|
| `<pad>` | 0 |
| `<unk>` | 1 |
| `<sos>` | 2 |
| `<eos>` | 3 |
| `<mask>` | 2100 |

Corpus labels run from **14 tokens (median) to 78 (max)**, with p99 at 33 — well inside the
decoder's 512-token cap. A single-character error rate on clusters is the training metric;
CER is computed on decoded strings.

---

## 4. Training data

![data composition](figures/fig3_data.png)

**105,868 lines, 55.6 M tokens per epoch.**

| dataset | lines | % lines | % tokens | median crop | type | licence |
|---|---:|---:|---:|---|---|---|
| KhmerSynthetic1M | 50,967 | 48.1% | 47.4% | 68 × 324 | rendered | research-only |
| WildKhmerST | 16,994 | 16.1% | 26.4% | 121 × 417 | photo | non-commercial |
| 62k printed (SoyVitou) | 11,009 | 10.4% | 4.3% | 64 × 179 | rendered | unclear |
| Netra scene-synth contrast | 8,637 | 8.2% | 3.9% | 49 × 284 | rendered | unclear |
| Netra doc-synth low-res | 7,809 | 7.4% | 1.4% | 30 × 178 | rendered | unclear |
| hanuman-100k (seanghay) | 6,578 | 6.2% | 8.0% | 90 × 470 | rendered | none |
| KhmerST cropped | 2,418 | 2.3% | 5.1% | 264 × 713 | photo | Apache-2.0 |
| KHOB-L2 | 1,456 | 1.4% | 3.6% | 213 × 1312 | photo | MIT |

| split | | lines | composition |
|---|---|---:|---|
| train | photographic | **20,868** | 19.7% of lines / 35.1% of tokens |
| train | rendered | **85,000** | 80.3% of lines / 64.9% of tokens |
| dev (checkpointing) | real only | 2,977 | WildKhmerST 81.5%, SoyVitou 18.5% |
| test (held out) | real only | 6,013 | deduplicated |

Also dropped from training: **169 sign/poster crops (0.8%)** whose token count exceeded the
budget — removed rather than truncated, because a truncated image with a full label teaches
the model to invent characters that have no pixels behind them.

**Licence exposure:** 48.1% research-only, 16.1% non-commercial, 32.1% unclear or unlicensed,
and only **3.7%** permissive (Apache-2.0 + MIT). Anything shippable would have to be rebuilt
around KhmerST + KHOB.

---

## 5. Accuracy

![results](figures/fig4_results.png)

All CrPuOCR numbers are greedy-decode CER on a checkpoint at **epoch 20** of a 50-epoch run:

| benchmark | lines | CER | exact | coeng survival |
|---|---:|---:|---:|---:|
| KHOB-325 | 325 (all) | **93.9%** | 0.0% | 44.5% |
| KhmerST cropped | 300 sample | **65.0%** | **28.0%** | **87.8%** |
| printed short words | 300 sample | **99.1%** | 0.0% | 44.9% |
| KEPTA (scene) | 300 sample | **117.7%** | 0.0% | 78.8% |
| dev, real | 40 sample | 91.3% | — | — |

Production reference (chunked, H=64, 106k corpus): **KHOB 4.6%**, **real_test 23.3%**.

Two observations that are independent of the model being weak:

- **coeng survival tracks crop height, not accuracy** — 87.8% on tall KhmerST crops, 78.8% on
  scene, 44.5% on KHOB. The architectural claim (native height preserves subscripts) holds
  even in a bad checkpoint; the production model managed 13.7%.
- **CER above 100% on KEPTA and short words** means the decoder emits more characters than
  exist — it rambles when the image does not constrain it.

---

## 6. Why it is not competitive yet (measured, not guessed)

Three independent tests were run on the epoch-20 checkpoint:

| test | result | conclusion |
|---|---|---|
| decode with an all-zero encoder memory | output changes completely (0/6 identical, mean max logit Δ 9.27) | cross-attention is alive |
| teacher-forced decode with images rotated by one position | CER 0.122 → 0.731 on train lines (+61 pts) | the image is genuinely used |
| teacher-forced CER, train lines vs dev lines | **12.2% vs 49.8%** | **overfitting: a 37-point gap** |

So the failure is not a broken wiring bug — it is an optimisation/data problem:

1. **80% of training lines are rendered, 100% of validation is photographed.** The model
   learns the rendered distribution and does not transfer. Dev CER *rose* from 57.4% to 59.5%
   over 16 epochs while training loss fell 1.16 → 0.995 — rising validation error with falling
   training loss is the definition of overfitting.
2. **Effective token scale varies ~9× across datasets** (30 px tall document-synth crops at
   8 px/token, versus 264 px KhmerST crops needing factor 4+). The budget rule decides
   compression only from "fit within 2,048", so nothing normalises scale between domains.
3. **Capacity is not the constraint:** the same architecture memorises a 100-line sample to
   1.13% CER in 60 epochs, and fits 105k training lines to 12.2%. It has the parameters; it
   lacks the right signal.

Also encountered and mitigated: two `SIGABRT`s from the NCCL watchdog during 2-GPU training on
these consumer cards (no P2P), fixed by `NCCL_P2P_DISABLE=1` and a longer heartbeat — the DDP
path is workable but not yet trustworthy for multi-hour runs.

### What would need to change before another long run

| priority | change | why |
|---|---|---|
| 1 | normalise effective px/token (choose the merge factor from a target scale, not from the budget) | removes the 9–16× scale spread between domains |
| 2 | rebalance toward real crops (oversample the 21k, cap synthetic roughly 1:1) | the current 80/20 skew is what it memorised |
| 3 | add augmentation (erosion, blur, scale jitter — specified but not implemented) | cheapest generalisation lever for 21k unique real lines |
| 4 | train single-GPU, or fix the NCCL path properly | two watchdog aborts in 20 epochs |

---

## 7. Reproducing any of this

```bash
# install (Linux/WSL gives NCCL for multi-GPU; Windows cannot)
uv venv ~/crpuocr-venv --python 3.12
uv pip install torch --index-url https://download.pytorch.org/whl/cu128

# unit tests
python tests/run_tests.py                     # 45 passing

# 100-line overfit gate (should reach ~1% teacher-forced CER)
python scripts/train.py --smoke --limit 100 --epochs 60

# single GPU
python scripts/train.py --epochs 50

# two GPUs under WSL (NCCL)
NCCL_P2P_DISABLE=1 torchrun --nproc_per_node=2 scripts/train_ddp.py --epochs 50

# resume from any epoch checkpoint
CRPUOCR_RESUME=runs/MIX_50EP/epoch_020.pth torchrun --nproc_per_node=2 scripts/train_ddp.py

# evaluate on a benchmark
python scripts/eval.py --checkpoint runs/MIX_50EP/epoch_020.pth --manifest data/eval_khob_wsl.tsv
```

### Where things live

| path | contents |
|---|---|
| `crpuc/model/patchify.py` | PatchTokenizer, budget rule, truncation counter |
| `crpuc/model/pos.py` | separable 2-D positional embeddings |
| `crpuc/model/encoder.py`, `decoder.py` | transformer stacks (decoder ported from Netra) |
| `crpuc/model/model.py` | top-level module, ragged batching, greedy decode |
| `crpuc/data/collate.py` | token-budget and length-bucketed samplers |
| `scripts/train.py`, `train_ddp.py` | single-GPU and NCCL trainers |
| `scripts/diagnose_*.py` | the three diagnostics in §6 |
| `docs/training-log.md` | every run, every failure, with numbers |
| `docs/architecture-context-2026-11-24.md` | repo audit (defects found and fixed) |
