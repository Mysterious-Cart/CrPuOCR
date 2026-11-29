# Historical experiment launchers

One PowerShell script per training arm, written while the recipes were being searched
by hand. **Superseded** by `deploy/orchestrator.py` + the presets in `deploy/arms.py`
(`--preset g`, `--preset h`, `--preset p16_local`, …), which build the same command
lines from a single arm dict and add resume, GPU checks and remote deployment.

Kept because each one records the exact flags of a run whose numbers are cited in
`docs/` — a launcher is the primary evidence for "what was actually run", whereas the
arm registry is a summary.

| script | arm / purpose |
|---|---|
| `launch_C.ps1` | C — faithful MIX_QK50 replica (57.18% recipe), single GPU |
| `launch_D.ps1` | D — variant on C |
| `launch_E.ps1` | E — C's recipe on the h≥64 corpus |
| `launch_E3.ps1` | E3 — E repeated |
| `launch_F.ps1` | F — adamw, cross-attn ×0.3, 15% memory-token dropout |
| `launch_G.ps1` | G — wide encoder d448×6L + mem_proj adapter, GPU-queue poller |
| `launch_G_now.ps1` | G — same, launched immediately |
| `launch_round2.ps1` / `launch_two.ps1` | paired arms launched together |
| `queue_A2.ps1` / `queue_E2.ps1` | queue a run once a GPU frees up |

Every script assumes the **repository root as the working directory** (they call
`.venv\Scripts\python.exe` and `scripts/train.py` by relative path), so run them as:

```powershell
cd C:\Users\soeng\Documents\Projects\CrPuOCR
powershell -File deploy\launchers\launch_F.ps1
```

Running them from inside `deploy\launchers\` will fail to find the venv.

These predate the current trainer flags: `--scheduler`, `--min-lr`, `--ckpt-every-steps`
and `--resume` did not exist when they were written, so the LR decay is implied rather
than stated. For anything new, use the orchestrator.
