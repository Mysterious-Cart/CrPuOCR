# CrPuOCR on Vast.ai — runbook

Status: **armed but idle.** Nothing is rented. All access is verified; the only
step not taken is `vastai create instance` (it spends money).

## Why this exists

Local training is the bottleneck. `docs/training-log.md` run 5 verdict:

> the native-resolution architecture is ~2x slower to converge than the chunked
> model on the same 106k corpus... It is not competitive at 40 epochs; closing
> the gap needs a much longer schedule.

That is paid GPU time, so it is rented rather than bought.

## What is already set up (verified 2026-11-25)

| Layer | Detail | State |
|---|---|---|
| API key | `VASTAI_API_KEY` in `profiles/eli/.env` (64 chars) | working |
| CLI | `vastai` 1.12.0 at `~/.local/bin/vastai` (uv tool) | working |
| MCP | `vastai` = `npx -y vastai-blade-mcp`, 16 tools, **writes disabled** | working |
| MCP | `vastdocs` = Vast docs, 3 read-only tools | working |
| SSH key | `~/.ssh/id_ed25519_vast` (no passphrase), account key id `2064262` | registered |
| Account | id 878972, **$10.00 credit** | — |

`$10.00` buys roughly **26 h on 1x RTX 4090** or **13 h on 2x A100**.

## Decisions already made

- **Hard cap: 1 hour per instance.** Enforced by a detached watchdog
  (`guard.sh`), launched by `up.sh` and independent of this session — it
  destroys the box at the deadline even if Hermes is closed. Not a cron job:
  no LLM tokens, no scheduler to forget.
- **Writes stay off** in the MCP server unless explicitly enabled.
  `VASTAI_WRITE_ENABLED` is intentionally unset.

## Pricing found (rentable, verified)

| id | box | $/h | $/h/GPU | reliability |
|---|---|---|---|---|
| `61637509` | 1x RTX 4090 | 0.373 | 0.373 | 99.8% |
| `62170192` | 2x RTX 4090 | 0.744 | 0.372 | 96.4% |
| `57527861` | 2x A100 PCIE | 0.735 | 0.367 | 97.9% |

Price is not the session cost. A slow-link host that spends an hour pulling the
image is dearer than a faster host at a higher hourly rate. Prefer
`inet_down >= 800` (see the `dlMB/s` column in `search offers`).

## Gotchas — each of these already cost a cycle

1. **`vastai set api-key` cannot be piped.** It refuses stdin and demands a TTY.
   Do not store a key: export `VAST_API_KEY` for the command instead.
2. **`~/.ssh/id_ed25519` is passphrase-protected.** Non-interactive ssh hangs on
   it. That is why a dedicated passphrase-free `id_ed25519_vast` exists.
3. **`rsync` is not installed on this box.** Use `scp`, or `git` (present).
4. **blade-mcp has no teardown watchdog.** Vast bills until *you* destroy.
   This is the single most expensive failure mode. The cron guard exists for it.
5. **blade-mcp authenticates at startup.** A bad key makes the whole server
   vanish with a bare "Connection closed" — it does not degrade gracefully.
6. **Pass native paths to native tools.** `node /c/Users/...` fails; use
   `node C:/Users/...`.
7. **`--direct` needs the host to expose port 22** (`direct_port_count > 0`).
   Without it, use a proxied ssh port instead.

## Payload — the real problem (measured 2026-11-25)

Code ships fine. **The images do not.** Every manifest embeds absolute paths and
three different flavours of them, all pointing at the *same* corpus on `D:`:

| manifest | rows | path style |
|---|---|---|
| `data/train.tsv` | 21,038 | `D:\khmer-datasets\extracted\...` |
| `data/train_mix.tsv` | 105,869 | `/mnt/d/khmer-datasets/extracted/...` |
| `data/train_dev.tsv` etc. | varies | mixed |

On a rented box none of those paths exist, so **a manifest-only upload trains
against nothing.** `deploy/vast/rewrite_tsv.py` collapses all three to
`/workspace/corpus/<Set>/<subset>/images/<file>`:

```bash
# verify first — free, and it catches dangling paths before you pay for a GPU
python deploy/vast/rewrite_tsv.py --check data/*.tsv

# then rewrite
python deploy/vast/rewrite_tsv.py --root /workspace/corpus data/train_mix.tsv
```

Verified: `dev.tsv` 3,004 rows and `pilot6k.tsv` 6,000 rows are **100%
resolvable, 0 missing, 0 unmapped**.

Shipping the code alone: 38 MB.

| path | size | ship? |
|---|---|---|
| `crpuc/` | 394K | yes |
| `data/` (manifests only) | 34M | yes |
| `scripts/` | 188K | yes |
| `configs/` | 4K | yes |
| `docs/` | 3.4M | yes |
| `runs/` | 976M | **no** — local checkpoints |
| `D:/khmer-datasets/extracted/` | **unmeasured** | the actual blocker |

### Open decision: how the corpus gets to the box

Uploading tens of thousands of small JPGs from a home connection is slow and
fragile. Options, best first:

1. **Push the corpus to a private HF dataset once**, let the box pull at
   datacenter speed. Reusable for every future run. Needs an HF token.
2. **Rent a Vast volume**, transfer once, attach to future instances.
3. **scp the tarball** — simplest, but pays your upload bandwidth on every run.
4. **Train on a subset** (`pilot6k.tsv`) to answer the convergence question
   cheaply before moving 100k images.


## Use it

```bash
# 0. free pre-flight: are the manifest paths actually resolvable?
python deploy/vast/rewrite_tsv.py --check data/*.tsv

# 1. rent + upload + install deps + verify (costs money)
bash deploy/vast/up.sh 61637509

# 2. train (run on the box via ssh, not through MCP — MCP is lifecycle only)
bash deploy/vast/train.sh

# 3. destroy, and verify it is actually gone
bash deploy/vast/down.sh
```

`up.sh` records the instance id and deadline in `deploy/vast/ledger.tsv`.
The cron guard destroys anything past its deadline even if this session is dead.

## Image

`pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel`

`devel` rather than `runtime` on purpose: `torch.compile` is a named lever for
closing the convergence gap, and it needs a real toolchain. Costs a bigger pull.

## If the MCP write gate is ever needed

```bash
hermes config set mcp_servers.vastai.env.VASTAI_WRITE_ENABLED true
```

Even then, blade-mcp requires `confirm: true` per destructive call.
