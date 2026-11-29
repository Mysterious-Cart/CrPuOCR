# CrPuOCR — architecture context & measured audit

**Date:** 2026-11-24 · measured on the real 9709/Khmer test corpus, not assumptions.

## 1. What it is

A **native-resolution** Khmer line recognizer: no height resize, no chunking, no BiLSTM.
It exists to remove two measured failures of the chunk-and-merge SE-Transformer that we
currently serve:

| Old failure | Cause | CrPuOCR |
|---|---|---|
| only ~13.7% of coeng subscripts survived | 100 px windows cut glyphs every 84 px | no chunks, no seams |
| small text blurred, thin strokes lost | every line squashed to 48 px | native pixels |

## 2. Pipeline

```
line crop (native H x W, grayscale, (x-0.5)/0.5)
  -> PatchTokenizer     8x8 conv -> 384-d tokens; WIDTH-ONLY learned merge x1/2/4/8
  -> PositionalEmbed2D  additive separable learned H-table + W-table, bilinear resize
  -> 6-layer pre-LN encoder, d=384, 8 heads, FF 1024
  -> 2-layer AR decoder (ported verbatim from Netra, FF 1536)
  -> 2,101-token KCC cluster vocab
```

**Parameters: 16,553,653** (config.yaml path, 3 merge stages) — vs 19.2 M for the chunked
model. Direct `CrPuOCRConfig()` construction gives 16,257,973 (2 stages, see defect D2).

Design notes that carry weight:
- **Width-only merging.** Khmer information is vertical (vowel signs above, coeng below);
  horizontal subsampling is cheap, vertical is destructive.
- **Learned strided conv, not interpolation.** Bilinear resampling can only report values
  on its grid; a thin stroke between grid points is lost. Merge convs are initialised as
  per-channel 0.5/0.5 box filters so an untrained downsample averages evidence instead of
  scrambling it.
- **`GroupNorm`, never `BatchNorm`** — batches are ragged.
- **No BiLSTM.** It only existed to smooth chunk seams.
- Position encoding is NaViT/SigLIP-2-NaFlex style (additive separable tables + resize),
  because learned 2-D absolute tables don't extrapolate.

## 3. Measured on our data (300 real_test lines)

| property | value |
|---|---|
| native height | median **224 px** (p90 601, max 1404) |
| native width | median **1503 px** (p90 2656, max 4008) |
| token rows (H/8) | median **28**, max 175 |
| tokens/line @ budget 1024 | median **864**, p90 **1024** |
| encode only (median) | **3.0 ms/line**, 0.34 GB VRAM |

## 4. Defect D1 (FIXED 2026-11-24): the token budget truncated 35% of the corpus

The spec's arithmetic assumes H=48 (6 token rows) — "even a 10,000 px line needs only 942
tokens". Real crops are 28 rows tall, so the budget binds:

| budget | max factor | truncated |
|---:|---:|---:|
| 1024 | 8 (as specified) | **105/300 = 35%** |
| 1024 | 16 | 47/300 = 16% |
| 1024 | 32 | 12/300 = 4% |
| 2048 | 8 | 44/300 = 15% |
| 2048 | 16 | 10/300 = 3% |
| 2048 | 32 | 1/300 = 0% |
| 4096 | 16 | 0/300 = 0% |

Worst observed case: 1273×2392 px → 6,080 tokens → **keeps 17% of the line**. Truncation
silently drops the tail (`patchify.py:181-183`), with no counter or warning, although the
design spec §7 requires it.

Tight-cropping to the ink bounding box does not rescue this (median height 224→197 px,
truncation 35%→32%) — the lines are genuinely tall native crops.

**Applied:** `max_tokens_per_line: 2048`, `downsample_factors [1,2,4,8,16]` (4th merge
stage), `CrPuOCRConfig` defaults updated to match, truncation now counted on
`PatchTokenizer.truncated` and warned above 2%. Measured after the fix: **10/300 = 3%**
truncated, 16,849,333 params, 45 tests passing. Aggressive width merging was rejected as
an alternative: factor 32 puts 256 px in one token, coarser than a word.

## 5. Defect D2 (FIXED): `max_factor` default mismatch

`CrPuOCRConfig.max_factor = 4` (dataclass default) vs `config.yaml: downsample_factors
[1,2,4,8]`. `load_config()` corrects it via `max(downsample_factors)`, so YAML-built models
are right — but anything constructing `CrPuOCRConfig()` directly (tests, smoke scripts)
silently builds a 2-stage/16.26 M model. This is the same class of silent mismatch the
config file was introduced to prevent.

## 6. Defect D3 (FIXED): dead code in `encode_image`

`model.py:101-116` is unreachable after the `return` at line 100 (a leftover of the
position/token misalignment fix). Harmless but it makes the function look like it has two
implementations.

## 7. Batches were tiny (FIXED)

`train.batch_tokens: 4096` with ~860-1400 tokens per native line = **3 images per batch**,
too noisy for Adam. Raised to **12,288** (~9 images at 1378 tokens/line); attention over
that stays well inside 16 GB.

## 8. Status

- Implemented: model, data pipeline (length- and token-budget samplers), tokenizer,
  decoding, metrics (incl. coeng survival), config, eval + smoke scripts.
- Tests: **45 passing** (README says 46).
- **Not implemented: training.** `scripts/` has build_manifests, eval, smoke_verify — no
  train script. Phase 2 (handwriting) and Phase 3 (ONNX/serving) deferred by design.

## 9. Honest comparison with what we serve today

| | chunked SE-Transformer (H64_PH4) | CrPuOCR |
|---|---|---|
| input | every line resized to 48/64 px | native (median 224 px) |
| tokens/line | 317 (5 chunks × 64) | 864 median, 1024 cap |
| seams | every 84 px, 16 px overlap | none |
| encoder | 2 layers + BiLSTM | 6 layers, no BiLSTM |
| params | 19.59 M | 16.55 M |
| trained? | **yes — 23.33% real_test CER, 36 ms/line** | **no — training not implemented** |
| risk | geometry-locked (proven: overlap ablation 16→8 = 47→29% CER) | budget/packing/throughput untested at scale |

The architecture is better aligned with the failure modes we measured (height detail,
coeng survival). The cost is ~3x more encoder tokens per line and a training pipeline that
has never run. The H64 result (23.33%, +2.07 from vertical detail) is evidence that the
native-resolution bet is directionally right.
