# CrPuOCR notebooks

Self-service training/testing. Every run is configured by **one dict** at the top of
a notebook; nothing is hidden behind a shell script.

| notebook | does | needs GPU |
|---|---|---|
| `01_data_prep.ipynb` | pull the corpus, extract it, write `train_b.tsv` / `dev_b.tsv`, sanity-check images and label lengths | no |
| `02_train.ipynb` | build the `scripts/train.py` command from an `ARM` dict, dry-run it, launch it, plot curves | yes |
| `03_eval.ipynb` | teacher-forced CER, greedy CER + samples, collapse diagnostics, per-height breakdown | yes |
| `04_arms_registry.ipynb` | every arm measured so far with its numbers; copy one into `02` to re-run | no |

Support files:

- `nb_utils.py` — the shared logic (LR arithmetic, command builder, checkpoint
  loading, CER, table/plot fallbacks). Self-check: `python notebooks/nb_utils.py --selftest`
- `_build_notebooks.py` — regenerates the four `.ipynb` files from source cells
- `_exec_nb.py` — runs a notebook's code cells without Jupyter (used to verify them)
- `requirements.txt` — optional extras (pandas, matplotlib, jupyterlab)

## Setup

The project venv already has torch; add the notebook extras only if you want tables
and plots:

```bat
.venv\Scripts\python.exe -m pip install pandas matplotlib jupyterlab
.venv\Scripts\jupyter-lab.exe notebooks
```

Without pandas/matplotlib the notebooks still run — `U.table()` prints an aligned
text table and `U.plot_metrics()` prints the per-epoch numbers instead of a figure.

## The learning-rate contract

`train.py` resolves four groups; the multipliers are **relative to different bases**:

| group | resolved LR | knob |
|---|---|---|
| encoder / pixel (patchify, pos tables, encoder) | `base_lr` | `base_lr` |
| decoder (self-attn, FFN, embeddings, out) | `base_lr × decoder_lr_scale` | `decoder_lr_scale` |
| cross-attn | `base_lr × decoder_lr_scale × xattn_lr_scale` | `xattn_lr_abs` (absolute — the scale is derived) |
| mem_proj (adapter) | `base_lr × mem_proj_lr_scale` | `mem_proj_lr_scale` |

Cross-attn is scaled relative to the **decoder** group, not the base. An absolute
cross-attn target of 3e-4 at `base 4e-4 / decoder 0.05` is `xattn_lr_scale = 15`.
Set `xattn_lr_abs` and `nb_utils` does that division for you; `describe_arm()` prints
all four resolved rates before anything launches.

`mem_proj_lr_scale` defaults to 1.0 (pixel rate). At the cross-attn rate a freshly
initialised adapter barely moves — that was a real bug in the first G launch.

## Knobs

**model** — `enc_d_model`, `enc_layers` (`0` = stock 384 / config default),
`d_model` (keep 384: the Netra warm start is 384-wide), `patch_size`, `pos_mode`
(`table` or `xy`).

**optim** — `base_lr`, `decoder_lr_scale`, `xattn_lr_abs`, `mem_proj_lr_scale`,
`optimizer` (`adam` / `adamw`), `weight_decay`.

**schedule** — `epochs`, `warmup_epochs` (linear ramp: epoch *k* gets
`base × (k+1)/warmup`), `scheduler` (`cosine` / `linear` / `constant`), `min_lr`
(the floor the schedule decays toward), `dropout`, `token_dropout` (hides encoder
*memory* tokens from cross-attn), `input_token_dropout` (replaces teacher-forced
*decoder input* tokens with `<unk>`, targets kept clean), plus optional `limit`
(first N lines only) and `freeze_decoder_epochs`.

**batch** — `batch_tokens`, `max_images`, `attn_cap`, `num_workers`.

**io** — `init_decoder` (Netra warm start), `init_model` (full-weight resume — use
this for recovery tests), `out_dir`, `device`, `seed`, `train_probe`.

## What has been measured (see `04_arms_registry.ipynb`)

| arm | base LR | epochs | best dev TF CER | verdict |
|---|---|---|---|---|
| G (`6L d448` + adapter) | 7e-5 | 15 | 61.45% | stable, flat from ep9, greedy stuck ~97% |
| L4e_low | 4e-4 | 2 | 100% | **collapsed** |
| L4e_high | 4e-4 | 2 | 100% | **collapsed** |
| L4e_x25 (cross-attn 1e-4) | 4e-4 | 2 | 99.98% | **collapsed** — cross-attn was not the cause |

At 4e-4 the checkpoint emits the **empty string for every image** (EOS at step 0),
loss rises 3.03 → 5.16 nats, weights stay finite. `03_eval.ipynb` reports exactly
that as `empty_rate 100%`, which is the difference between "learning slowly" and
"collapsed".

The 1e-4 and 1.75e-4 arms were queued when the rental host died; they are **not
measured**. Base LR is the binding knob, so that range is where the next run should
start.

## Notes / gotchas

- Manifests need a header row `image<TAB>text` and **absolute** paths; `01` writes
  them that way.
- The decoder's positional table is fixed at 512. Any label with more than ~500
  cluster tokens must be dropped or the forward pass raises
  `size of tensor a (N) must match b (512)`. `01` does the bounding.
- `encode_image`/`memory` shapes are unchanged by `enc_d_model` — the adapter
  projects encoder width back to `d_model`.
- On this box `cuda:0` is shared: a process can be capped at ~3.25 GiB. Check
  `nvidia-smi` and pick `device="cuda:1"` if 0 is occupied.
- Checkpoints saved by older runs may not carry a full `config`;
  `U.load_checkpoint` infers the encoder width from the weights when you pass
  `enc_d_model=0`.
