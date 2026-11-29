# CrPuOCR

Native-resolution Khmer OCR recognizer.

CrPuOCR reads a **whole text line at its native resolution** as a single transformer
sequence. It exists to remove two structural failures of the previous
chunk-and-merge SE-Transformer:

| Old failure | Cause | CrPuOCR |
|---|---|---|
| Only ~13.7% of coeng subscripts survived | 100 px chunks cut glyphs every 84 px | no chunks, no seams |
| Small text blurred, thin strokes lost | every line squashed to 48 px height | no resize; native pixels |
| Thin handwriting destroyed | upscaling tiny crops into blur | native resolution keeps the pixels |

## Architecture

```
line crop (native H x W, grayscale)
  -> PatchTokenizer   8x8 patches -> 384-d tokens; width-only learned merge (x1/2/4/8)
  -> PositionalEmbed2D  separable learned H-table + W-table, bilinearly resized
  -> NativeResEncoder  6-layer pre-LN transformer, d=384, 8 heads, FF 1024
  -> AutoregressiveDecoder  2 layers, causal + cross-attention (ported from Netra)
  -> 2101-token KCC cluster vocabulary -> Khmer string
```

No BiLSTM: it existed only to smooth chunk seams, and there are no seams.

### Token budget

A line can be 10,000 px wide. Rather than resizing (which destroys strokes), the
patchifier merges tokens **along the width axis only** using a learned strided
convolution, choosing the smallest factor in `{1, 2, 4, 8}` that keeps the line
within `max_tokens_per_line` (default 1024). Height is never subsampled — Khmer
information (coeng subscripts, stacked vowel signs) is vertical.

Merge convolutions are initialised as per-channel box filters so an untrained
downsample averages adjacent evidence rather than scrambling it. `GroupNorm` is
used, never `BatchNorm`: batches are ragged.

## Quick start

```bash
# tests (no pytest needed; torch-only runner)
python tests/run_tests.py

# build manifests from D:\khmer-datasets
python scripts/build_manifests.py

# evaluate a checkpoint
python scripts/eval.py --checkpoint runs/best.pth --manifest data/eval_khob.tsv
```

## Layout

```
crpuc/
  model/        patchify.py pos.py encoder.py decoder.py model.py
  data/         manifest.py collate.py       (bucketing + token-budget batching)
  tokenization/ KCC multi-script segmenter   (vendored from Netra)
  assets/       char2idx_cluster.json (2101)
  tokenizer.py predictor.py metrics.py preprocess.py config.py postprocess.py
configs/config.yaml    single source of truth (train/eval/infer)
scripts/               build_manifests.py eval.py
tests/                 zero-dependency runner + unit tests
docs/superpowers/specs/  design spec
```

## Status

Implemented: model, data pipeline, tokenizer, decoding, metrics, config, eval script.
Tests: 46 passing.

Not yet done (deliberately): training. Also deferred by design — handwriting
training (Phase 2) and ONNX export + serving (Phase 3).

## Environment

CrPuOCR has its own virtualenv at `.venv` in this repo (Python 3.12, torch
2.11.0+cu128 — the cu128 build is required for the RTX 5060 Ti GPUs, sm_120;
older CUDA builds will not run on them). Create it with:

```
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt --index-url https://download.pytorch.org/whl/cu128
```

**Do not run CrPuOCR from the Netra-OCR venv** (`Netra-OCR/.venv`). It carries
unrelated `netra_ocr` packages, couples the two projects, and its torch/dep
versions can drift away from what CrPuOCR is tested against. Always use
`.venv/Scripts/python.exe` (this repo) for training, tests, and scripts.
`requirements.txt` pins the exact verified versions; `huggingface_hub` is only
needed by `scripts/publish_dataset.py` / `scripts/flip_dataset_public.py`.

## Relation to Netra-OCR

The decoder, cluster tokenizer, KCC segmenter, post-processing and CER convention
are ported from Netra-OCR so results stay comparable. Special token ids follow the
shipped Netra vocab: `<pad>=0, <unk>=1, <sos>=2, <eos>=3`.
