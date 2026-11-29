# Deploy — one command, either target

```
python deploy/orchestrator.py local --preset g --device cuda:1
python deploy/orchestrator.py vast  --preset g
```

Both read the same `ARM` dict shape as `notebooks/02_train.ipynb`, so a run is
described once. Presets live in `deploy/arms.py` (`g`, `h`, `b1e-4`, `b1p75e-4`,
`b2p5e-4`); pass `--arm-file run.json` for anything else.

## Commands

| command | what it does |
|---|---|
| `local --preset g --device cuda:1` | builds the command, checks the GPU is free, launches **detached** via `PowerShell Start-Process`, writes `runs/<name>/{launch.cmd,train.log,stdout.log,metrics.csv}` |
| `local ... --smoke --dry-run` | prints the resolved command and the LR audit, runs nothing |
| `vast --preset g` | search → create → wait for SSH → upload code → provision → train → poll → pull → **destroy** |
| `vast --preset g --dry-run` | searches live offers and prints the plan; spends nothing |
| `vast ... --keep` | leaves the instance up (poll with `status`/`logs`, finish with `pull`/`down`) |
| `vast ... --skip-train` | provision only — useful to debug the environment cheaply |
| `status` / `logs` / `pull` / `down` | operate on the instance recorded in `.deploy_state.json` |
| `stop-local --out-dir runs/X` | kills the detached trainer that owns that run directory |

Override any hyperparameter on the command line:

```
--epochs 35 --base-lr 1e-4 --warmup 2 --scheduler cosine --min-lr 1e-6 --out-dir runs/test1
```

## What the Vast path does automatically

1. `vastai search offers` — 1× RTX 5090, reliability > 0.99, `inet_down > 1000`,
   `dph_total` under `--max-price`, 60 GB disk (`150` for the 1.5M corpus).
2. `vastai create instance` — default image is the 13 GB pytorch runtime, but the
   **2.5 GB `vastai/base-image:cuda-*-mini-py312` boots in ~90 s** and torch is
   installed during provisioning (`--image` to choose).
3. Waits for boot with a 20-minute budget, probing **both** the record's
   `ip:ssh_port` and `vastai ssh-url` (they disagree), and abandons a host stuck in
   `created` for 8 minutes.
4. Uploads a **code-only** tarball (no `.venv`, no `runs/`, no corpus), the Netra
   warm-start checkpoint, and the HF token (creating `/root/.cache/huggingface` first).
5. Installs torch if absent (pytorch.org index, falling back to the Aliyun mirror —
   pip wedges on some China hosts), then `huggingface_hub` + `pillow`.
6. Downloads the corpus on the host, **verifies every part's SHA-256 and re-fetches
   corrupt ones** (`deploy/verify_corpus.py`), then extracts and deletes the parts.
7. Writes `run_<name>.sh`, `nohup`s it, tails the remote log.
8. Polls `metrics.csv` every 5 min and prints each finished epoch.
9. `scp`s `metrics.csv` + `train.log` + `best.pth` + `last.pth` into `runs/<name>/`.
10. Destroys the instance (unless `--keep`), **even on failure** — the `finally` block.
11. On a dead host: blacklists that machine and retries (default 3 attempts).

`deploy/drive_instance.py --instance <id>` picks up an instance that already exists
(upload → provision → train → pull), which is how a rented box is reused after a
provisioning hiccup instead of paying for a new one.

State is written to `.deploy_state.json` so a fresh shell can `status` / `pull` / `down`.

## Cost

A 5090 is ~$0.49–0.68/h. A 15-epoch run of the current model is ~75–90 min on a
16-vCPU host → **≈$0.75–1.00**. `--dry-run` prints the live price first.

## Gotchas (learned the hard way)

- `train.py` writes its own `runs/<name>/train.log`; the local wrapper redirects
  console output to `stdout.log` so the two writers never share a Windows file handle
  (`PermissionError: [Errno 13]`).
- Local runs must be launched detached, or the child is reaped when the agent session
  exits. That is what `launch.cmd` + `Start-Process` is for.
- The cross-attn LR is *relative to the decoder group*; `nb_utils.lr_groups` converts
  an absolute target (`xattn_lr_abs`) into the multiplier. `describe_arm` prints all
  four resolved rates before anything launches.
- A rental host can die mid-run (SSH drops, container exits). The orchestrator leaves
  `metrics.csv` pulled on the local side each time you run `pull`, and `down` cleans up.
