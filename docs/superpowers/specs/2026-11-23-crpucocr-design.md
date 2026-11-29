# CrPuOCR — Native-Resolution Khmer OCR (Design Spec)

**Date:** 2026-11-23
**Status:** Approved design (Approach 1), implementation in progress
**Supersedes (eventually):** Netra-OCR SE-Transformer recognition model

---

## 1. Purpose

Build a Khmer text-line recognizer that removes the two structural failure modes of the
current chunk-and-merge SE-Transformer:

1. **Chunk seams** — a 100 px window with 16 px overlap cuts glyphs every 84 px. Empirically
   only 13.7% of coeng subscripts survived (`synthetic-219` run, Netra architecture doc §14).
2. **Height-resize blur** — every line is squashed to a 48 px height. Small source text is
   upscaled into blur; large source text is downscaled and loses thin strokes. Thin
   handwriting strokes are destroyed before the model ever sees them.

CrPuOCR consumes line crops at **native resolution**, patchifies them, and encodes the whole
line as **one transformer sequence**. No resize, no chunking, no BiLSTM seam-smoother.

**Success criteria (Phase 1, agreed):** KHOB-325 CER ≤ 0.94% (current best fine-tuned model)
**and** a clear improvement on coeng survival and long-line CER versus the current checkpoint.

---

## 2. Scope

### In scope (Phase 1)
- Native-resolution recognition model (patchify → encoder → decoder → cluster text).
- Port of Netra's cluster tokenizer, decoder, and decoding strategies.
- Variable-length training pipeline (bucketing, token-budget batching).
- Evaluation harness incl. two new stratification axes (source height, coeng survival).
- PyTorch-only inference (no ONNX yet).

### Out of scope (deferred, separate specs)
- Handwriting training program (Phase 2).
- ONNX split export + FastAPI service (Phase 3).
- Text-line detection — reused unchanged from Netra (`netra_ocr/detectors/`).
- Sequence packing of multiple images per sample (bucketing first; revisit only if profiling demands).
- BiLSTM (removed — it existed solely to smooth chunk seams).

### Explicit non-goal
Training is **not** part of this implementation step. Only the architecture, data pipeline,
evaluation harness and tests are built here.

---

## 3. Confirmed decisions

| Question | Decision |
|---|---|
| Relationship to existing model | **Full replacement** once it wins |
| Location | New project `C:\Users\soeng\Documents\Projects\CrPuOCR` |
| Data phases | **Print-first, handwriting-ready** (Phase 2 fine-tune) |
| Deployment | **PyTorch-only first**; ONNX later |
| Tokenizer | **Reuse Netra's 2,101-token KCC cluster vocab** |
| Success bar | **Match-then-beat**: KHOB ≤ 0.94% + failure-mode wins |

---

## 4. Architecture

### 4.1 Pipeline

```
document → [existing Netra detector, unchanged] → line crops (NATIVE size)
  → grayscale (RGB→L) → normalize (x-0.5)/0.5
  → PatchTokenizer      patch 8×8 → 384-d tokens, optional learned ×2/×4 downsample
  → PositionalEmbed2D   learned H-table + W-table, bilinear-resized per sample
  → Encoder             6-layer pre-LN transformer, d=384, 8 heads, FF 1024
  → pad / bucket → key_padding_mask
  → Decoder             2-layer causal self-attn + cross-attn, FF 1536 (ported)
  → cluster tokens → Khmer string
```

### 4.2 Token budget (replaces resizing as scale control)

Every line is patchified at 8×8. A **learned width-axis strided-conv merge** (factors
×1/×2/×4/×8) is applied so token count ≤ `max_tokens_per_line` (default 1024):

```
h = ceil(H / 8),  w = ceil(W / 8)
choose smallest f ∈ {1,2,4,8} with h * ceil(w / f) <= 1024
```

- **Width-only, never height.** Khmer information is vertical: a line spans
  superscript vowel signs, the base consonant and coeng subscripts stacked below
  (~2.5–3× x-height). Horizontal subsampling is therefore cheap; vertical
  subsampling destroys exactly the detail this project exists to preserve.
- Training: sample `f` randomly per sample (FlexiViT-style) so all scales are seen.
- Inference: deterministic rule above.
- **Truncation is not needed** for realistic lines: H=48 → 6 token rows, and even a
  10,000 px line needs only `ceil(1250/8)=157` columns → 942 tokens.
- Over-budget (f=8 still too large): truncate, count it, warn.

**Why a learned strided conv rather than interpolate:** bilinear resampling can only
report values on its sampling grid, so a thin stroke falling between grid points is
lost; a strided conv has learnable filters and can aggregate evidence. Each merge
stage is additionally **initialised as a per-channel box filter (0.5/0.5)** so an
untrained downsample averages neighbouring evidence instead of scrambling it.

**Norm choice:** `GroupNorm`, never `BatchNorm` — batches are ragged, so batch
statistics are unreliable (this was a real bug caught in implementation).

**The patchifier reports its actual token grid** rather than letting callers
recompute it: padding inside each merge stage can shift width slightly, and
recomputation caused position/token misalignment during development.

### 4.3 Encoder

- Pre-LN transformer, **6 layers**, `d_model=384`, `nhead=8` (head_dim 48 — matches Netra so
  the ported decoder is dimensionally identical), FF `1024`, dropout 0.1, GELU/ReLU per config.
- Unmasked bidirectional self-attention over the full line, key-padding mask for ragged batches.
- Replaces Netra's 2-layer encoder (native-resolution lines need longer-range reasoning).

### 4.4 Decoder (ported verbatim from Netra)

- Token embedding (2,101 → 384, `pad=0`) + **learned positional embedding as an
  `nn.Parameter`** (max_len 512, trunc-normal std 0.1).
- 2 layers: causal self-attention + cross-attention over encoder memory + FFN
  `384→1536→384`, dropout 0.1, post-norm.
- `generate_square_subsequent_mask` builds the −∞ upper-triangular causal mask, and
  is rebuilt each call — exactly as in the original.
- Token embeddings are **not** scaled by `sqrt(d_model)`; sequence-first tensors
  internally. These parity-critical details are preserved so Netra weights can be
  loaded and compared.
- Linear(384 → vocab) → logits. Teacher forcing at train, greedy/beam at inference.

### 4.5 Special token ids (shipped Netra vocabulary)

| token | id |
|---|---|
| `<pad>` | 0 |
| `<unk>` | 1 |
| `<sos>` | 2 |
| `<eos>` | 3 |
| `<mask>` | 2100 |

The fallback defaults in the original `ClusterTokenizer` are **wrong** for this
vocab; CrPuOCR hard-codes the real values and asserts them in tests.

### 4.5 Parameter budget

~17M total (encoder ~8.5M, patchifier ~0.3M, decoder ~8M) — same weight class as the current
19.2M model, comfortably within the RTX 5060 Ti (16 GB).

---

## 5. Data

All from `D:\khmer-datasets`. No new downloads.

| Purpose | Source |
|---|---|
| Train (real) | `D:\khmer-datasets\netra-runs\data\real_train.tsv` (21,037 lines) |
| Train (synthetic) | 62k-printed, Netra document+scene 100k+100k, hanuman-100k |
| Train (large, opt-in) | `KhmerSynthetic1M` — research-only licence flag |
| Eval (primary) | KHOB-325 (`Netra-Lab__khob-eval`) |
| Eval (held-out real) | `real_test` (6,009 duplicate-free lines) |
| Eval (extra) | KEPTA, KhmerST-cropped |
| Eval (handwriting baseline) | EKYC level-3 — measures the Phase 2 gap |

**Augmentations:** erosion, noise, thin/thicken, perspective, blur, plus **font/scale jitter**
so the k-sampler observes the full source-height distribution.

**New strata:** CER by source-line-height bucket; coeng-subscript survival rate.

---

## 6. Training (specified, not executed yet)

- Single GPU only (DDP is broken on Windows per `FAILED_ATTEMPTS.md`); bf16 autocast.
- **Token-budget batching:** batch ≈ 4,096 tokens (short lines ≈64/batch, long lines fewer).
- Adam. **LR schedule correction:** Netra retired staged-cyclic; the current code is
  linear warmup then cosine decay to `min_lr` (`training/.../scripts/train.py:lr_at`).
  CrPuOCR adopts warmup+cosine (`warmup_epochs: 5`, `base_lr 1e-4`, `min_lr 1e-6`).
- Loss: teacher-forced cross-entropy over the cluster vocabulary (`ignore_index=pad`).
- Ladder: 100-line overfit smoke → 6k-line pilot → full run, early-stop patience 8.

### 6.1 Batching strategy (deliberate)

Bucket by token cost and pad-to-max with `key_padding_mask`. **Do not** implement
sequence packing (`cu_seqlens` / block-diagonal masks) initially: its gain is
throughput, and at 19M params padding waste after bucketing is small. If profiling
shows >20% padding waste, packing is the documented next step — with the caveat that
positional coordinates must reset per line, otherwise the classic packing bug bites.

---

## 7. Error handling

- Unreadable/corrupt image → skip + log; never crash a run.
- Over-budget line → truncate + increment counter; report % truncated per epoch (>2% ⇒ raise budget).
- OOV character → `<unk>` (existing behaviour, same as the current run logs).
- **Config guard:** one `configs/config.yaml` is the single source of truth for train/eval/infer,
  eliminating the `KHMER_POOL_W`-style silent-mismatch failure.

---

## 8. Testing

1. **Unit** — patchify/downsample shape math; 2-D position resize shapes; bucketing collator
   padding + mask correctness; tokenizer round-trip on Khmer cluster strings.
2. **Overfit smoke** — 100 lines to CER ≈ 0 (proves gradients + masks + cross-attn wiring).
3. **Parity gate** — ported decoder logits vs Netra's on identical memory.
4. **Acceptance** — full train meets the success bar (§1) and beats the old model on the two
   failure-mode metrics.

---

## 9. Repository layout

```
CrPuOCR/
├─ crpuc/
│  ├─ tokenizer.py        # ported cluster tokenizer
│  ├─ preprocess.py       # grayscale + normalize only (no resize/chunk)
│  ├─ data/               # dataset, bucketing collator, manifests
│  ├─ model/
│  │  ├─ patchify.py      # PatchTokenizer + adaptive downsample
│  │  ├─ pos.py           # PositionalEmbed2D
│  │  ├─ encoder.py       # 6-layer transformer encoder
│  │  ├─ decoder.py       # ported autoregressive decoder
│  │  └─ model.py         # CrPuOCR top-level module (forward + generate)
│  ├─ predictor.py        # greedy / beam decode (ported, no chunk merge)
│  └─ metrics.py          # CER / WER / exact + coeng survival
├─ configs/config.yaml
├─ scripts/               # build_manifests, train, eval, eval_geometry
├─ tests/
├─ runs/
└─ docs/superpowers/specs/
```

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Native resolution converges slower | k-sampler curriculum starts coarse (≈ old behaviour), anneals finer |
| Long lines blow memory | 1024-token budget, length bucketing, config knob |
| Single-GPU wall-clock | smoke→pilot→full ladder, early stop |
| Decoder port drift | parity test in CI |
| `KhmerSynthetic1M` research-only licence | config flag; excluded from any production profile |
| Position-embedding extrapolation | H/W tables sized to max observed; resize (not index) at inference |

---

## 11. Research basis (verified during implementation)

Decisions below are grounded in the NaViT/NaFlex sources and recent OCR literature
checked at implementation time.

**Confirmed design choices**

- **NaViT (arXiv:2307.06304)** uses factorized per-axis positional embeddings, and
  its ablation finds **additive** combination generalises best; learned 2-D absolute
  index tables "struggle to generalize to higher resolution". CrPuOCR uses additive
  separable tables + bilinear resize.
- **SigLIP 2 NaFlex** (`big_vision/models/.../naflex_vit.py`) is the maintained
  reference implementation: learned 2-D table bilinearly resized per image, plus a
  pad mask. Crash risk noted in its source: the resize grid `l` caps resolution —
  exceeding `l × patch_size` yields NaNs. CrPuOCR avoids this by bilinearly
  resizing per axis to arbitrary sizes (tested for extrapolation).
- **Width-only or minimal-token downsampling**: Qwen2-VL uses `spatial_merge_size=2`
  with an MLP; InternVL uses `pixel_shuffle(0.5)` + MLP; LeViT/PVT use stride-2 conv
  patch merging. Strided-conv merging is the standard family.
- **OCR height evidence**: TrOCR resizes to 384², Donut to 2560×1920, PARSeq/ABINet
  default to 32 px height. Handwriting systems (HTR-VT 512×64, DRetHTR height 64,
  aspect preserved) confirm **height is the resolution-sensitive axis and width is
  the variable-length axis** — exactly the NaViT decomposition adopted here.
- **Khmer-specific**: KhmerST (arXiv:2410.18277) documents the failure of Latin-tailored
  pipelines on "character stacking, diacritics, and variable character widths".
  A 32 px line gives a coeng subscript ~5 px, hence 48–64 px native height minimum.
- **PaddleOCR-VL (arXiv:2510.14528)** uses a NaViT-style dynamic-resolution encoder —
  strong recent evidence that native-resolution encoding is correct for text.

**Explicitly rejected (known not to work)**

1. 32 px line height for Khmer (kills subscripts and diacritics).
2. Square-resize to 384² (TrOCR) or 2560×1920 (Donut) for long lines.
3. Learned 2-D absolute position tables extrapolated past the training grid.
4. ToMe / similarity-based token merging on glyph tokens — the official numbers show
   ~2 points of ImageNet loss even on natural images, and it merges "object parts",
   which for text means strokes and diacritics; it is also non-deterministic.
5. Uniform area-based compression to 64–400 tokens (DeepSeek-OCR scale) — PaddleOCR-VL
   CVPR'26 (arXiv:2603.24326) reports this "blurs dense text regions".
6. Any tiling / AnyRes scheme while "no chunk seams" is a hard requirement.
7. `BatchNorm` anywhere in a ragged-batch model (this bit us during implementation).
