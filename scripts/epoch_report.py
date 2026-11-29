"""Per-epoch report: rebuild the training dashboard and ping Telegram.

Runs from cron (or by hand). It is idempotent: a state file records the last epoch
already reported, so a 5-minute cron cannot double-send.

    python scripts/epoch_report.py --run runs/F_p16_1p24m_local
    python scripts/epoch_report.py --run runs/F_p16_1p24m_local --no-telegram

Dashboard output: D:/khmer-datasets/dashboard/training.html (static, no server).
Telegram: bot + chat id from the Hermes profile .env; the body is sent from a UTF-8
file because inline Khmer/emoji break the Windows command line.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENV = Path.home() / "AppData/Local/hermes/profiles/eli/.env"
DASHBOARD = Path("D:/khmer-datasets/dashboard/training.html")
CHAT_ID = "1488188432"


def env_value(key: str) -> str | None:
    if not ENV.is_file():
        return None
    for line in ENV.read_text(encoding="utf-8").splitlines():
        if line.startswith(key + "="):
            return line.split("=", 1)[1].strip()
    return None


def read_metrics(run: Path) -> list[dict]:
    p = run / "metrics.csv"
    if not p.is_file():
        return []
    with p.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        try:
            out.append({**r, "epoch": int(r["epoch"])})
        except (KeyError, ValueError):
            continue
    return out


def read_samples(run: Path, epoch1: int, n: int = 3) -> list[dict]:
    p = run / f"samples_epoch{epoch1:02d}.tsv"
    if not p.is_file():
        return []
    with p.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return rows[:n]


def pct(v: str) -> str:
    try:
        return f"{float(v) * 100:.2f}%"
    except (TypeError, ValueError):
        return "—"


# ------------------------------------------------------------------- dashboard
def build_dashboard(run: Path, rows: list[dict], total_epochs: int) -> str:
    done = len(rows)
    best = min((float(r["te_cer"]) for r in rows if r.get("te_cer")), default=float("nan"))
    avg_sec = sum(float(r["epoch_sec"]) for r in rows if r.get("epoch_sec")) / max(1, done)
    eta_h = avg_sec * (total_epochs - done) / 3600

    def poly(key: str, w: int = 760, h: int = 200, lo: float = 0.0, hi: float = 1.3,
             color: str = "#58a6ff", dash: str = "") -> str:
        pts = []
        for i, r in enumerate(rows):
            try:
                v = float(r[key])
            except (KeyError, TypeError, ValueError):
                continue
            if v != v:                      # nan
                continue
            x = 40 + (w - 60) * (i / max(1, len(rows) - 1))
            y = h - 20 - (h - 40) * min(1.0, max(0.0, (v - lo) / (hi - lo)))
            pts.append(f"{x:.1f},{y:.1f}")
        if not pts:
            return ""
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        return (f'<polyline points="{" ".join(pts)}" fill="none" '
                f'stroke="{color}" stroke-width="2.5" stroke-linejoin="round"{dash_attr}/>')

    tr = [r for r in rows]
    latest = rows[-1] if rows else {}
    samples = read_samples(run, done) if done else []

    sample_html = "".join(
        f"<tr><td class='cer'>{float(s['cer'])*100:.0f}%</td>"
        f"<td class='ref'>{s['ref'][:90]}</td>"
        f"<td class='hyp'>{s['hyp'][:90]}</td></tr>"
        for s in samples
    ) or "<tr><td colspan='3' class='muted'>no decode samples yet</td></tr>"

    table = "".join(
        f"<tr><td>{r['epoch'] + 1}</td><td>{pct(r['te_cer'])}</td>"
        f"<td>{pct(r['tr_cer'])}</td><td>{pct(r['greedy_cer'])}</td>"
        f"<td>{float(r['train_loss']):.4f}</td><td>{float(r['lr']):.2e}</td>"
        f"<td>{float(r['epoch_sec'])/60:.1f}m</td></tr>"
        for r in reversed(rows)
    )

    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>{run.name} — training</title>
<style>
:root{{--bg:#0d1117;--card:#161b22;--fg:#e6edf3;--muted:#7d8590;--acc:#58a6ff;--ok:#3fb950;--bad:#f85149;}}
body{{background:var(--bg);color:var(--fg);font:14px/1.5 ui-sans-serif,system-ui,"Segoe UI",sans-serif;margin:0;padding:24px}}
h1{{font-size:20px;margin:0 0 4px}} h2{{font-size:15px;margin:28px 0 10px;color:var(--muted);font-weight:600;letter-spacing:.04em;text-transform:uppercase}}
.cards{{display:flex;gap:12px;flex-wrap:wrap;margin-top:14px}}
.card{{background:var(--card);border:1px solid #21262d;border-radius:10px;padding:12px 16px;min-width:130px}}
.card .k{{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.06em}}
.card .v{{font-size:20px;font-weight:600;margin-top:2px}}
.chart{{background:var(--card);border:1px solid #21262d;border-radius:10px;padding:8px}}
table{{border-collapse:collapse;width:100%;background:var(--card);border-radius:10px;overflow:hidden}}
th{{text-align:left;color:var(--muted);font-weight:600;font-size:12px;padding:8px 10px;border-bottom:1px solid #21262d}}
td{{padding:7px 10px;border-bottom:1px solid #1b2028;vertical-align:top}}
tr:last-child td{{border-bottom:none}}
.cer{{color:var(--acc);font-variant-numeric:tabular-nums;white-space:nowrap}}
.ref{{color:var(--muted)}} .hyp{{color:var(--fg)}}
.muted{{color:var(--muted)}}
</style></head><body>
<h1>{run.name}</h1>
<div class="muted">epoch {done}/{total_epochs} · {'running' if done < total_epochs else 'finished'} · updated {__import__('datetime').datetime.now():%Y-%m-%d %H:%M}</div>
<div class="cards">
 <div class="card"><div class="k">best dev TF</div><div class="v">{best*100:.2f}%</div></div>
 <div class="card"><div class="k">latest dev TF</div><div class="v">{pct(latest.get('te_cer',''))}</div></div>
 <div class="card"><div class="k">latest greedy</div><div class="v">{pct(latest.get('greedy_cer',''))}</div></div>
 <div class="card"><div class="k">loss</div><div class="v">{float(latest.get('train_loss') or 0):.4f}</div></div>
 <div class="card"><div class="k">lr</div><div class="v">{float(latest.get('lr') or 0):.1e}</div></div>
 <div class="card"><div class="k">eta</div><div class="v">{eta_h:.1f}h</div></div>
</div>
<h2>CER over epochs</h2>
<div class="chart"><svg viewBox="0 0 760 200" width="100%" height="200" preserveAspectRatio="none">
 <line x1="40" y1="180" x2="740" y2="180" stroke="#30363d"/>
 <line x1="40" y1="100" x2="740" y2="100" stroke="#21262d" stroke-dasharray="4 6"/>
 <line x1="40" y1="20" x2="740" y2="20" stroke="#21262d" stroke-dasharray="4 6"/>
 <text x="4" y="184" fill="#7d8590" font-size="11">0%</text>
 <text x="4" y="104" fill="#7d8590" font-size="11">65%</text>
 <text x="4" y="24" fill="#7d8590" font-size="11">130%</text>
 {poly('te_cer', color='#58a6ff')}
 {poly('tr_cer', color='#3fb950', dash='7 5')}
 {poly('greedy_cer', color='#f0883e')}
</svg></div>
<div class="muted" style="font-size:12px">
 <span style="color:#58a6ff">━ dev teacher-forced</span> ·
 <span style="color:#3fb950">┅ train teacher-forced</span> ·
 <span style="color:#f0883e">━ dev greedy</span> · axis 0–130% CER
</div>
<h2>Latest greedy output (dev) vs reference</h2>
<table><tr><th>CER</th><th>reference</th><th>model output</th></tr>{sample_html}</table>
<h2>Epochs</h2>
<table><tr><th>ep</th><th>dev TF</th><th>train TF</th><th>greedy</th><th>loss</th><th>lr</th><th>time</th></tr>{table}</table>
</body></html>"""


# -------------------------------------------------------------------- telegram
def send_telegram(text: str) -> bool:
    token = env_value("TELEGRAM_BOT_TOKEN")
    if not token:
        print("  telegram: no TELEGRAM_BOT_TOKEN in profile .env")
        return False
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(text)
        path = f.name
    try:
        r = subprocess.run(
            ["curl", "-s", "-X", "POST",
             f"https://api.telegram.org/bot{token}/sendMessage",
             "--data-urlencode", f"text@{path}",
             "-d", f"chat_id={CHAT_ID}",
             "-d", "parse_mode=HTML"],
            capture_output=True, text=True, timeout=60)
        ok = '"ok":true' in r.stdout.replace(" ", "")
        print(f"  telegram: {'sent' if ok else r.stdout[:200]}")
        return ok
    finally:
        os.unlink(path)


def format_message(run: Path, row: dict, total: int) -> str:
    ep = int(row["epoch"]) + 1
    samples = read_samples(run, ep, n=3)
    lines = [
        f"<b>{run.name}</b> — epoch {ep}/{total}",
        f"dev TF <b>{pct(row['te_cer'])}</b> · train TF {pct(row['tr_cer'])} · "
        f"greedy <b>{pct(row['greedy_cer'])}</b>",
        f"loss {float(row['train_loss']):.4f} · lr {float(row['lr']):.2e} · "
        f"{float(row['epoch_sec'])/60:.0f} min",
    ]
    if samples:
        lines.append("<pre>")
        for s in samples:
            lines.append(f"[{float(s['cer'])*100:.0f}%] ref: {s['ref'][:60]}")
            lines.append(f"      out: {s['hyp'][:60]}")
        lines.append("</pre>")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dashboard", default=str(DASHBOARD))
    ap.add_argument("--no-telegram", action="store_true")
    ap.add_argument("--no-dashboard", action="store_true")
    ap.add_argument("--total-epochs", type=int, default=None,
                    help="override the schedule length (default: read from train.log)")
    args = ap.parse_args()

    run = Path(args.run)
    rows = read_metrics(run)

    total = args.total_epochs
    if total is None:
        log = run / "train.log"
        total = 20
        if log.is_file():
            for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
                if "epochs=" in line and "training" in line:
                    total = int(line.split("epochs=")[1].split()[0])   # last header wins

    state_path = run / "report_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    last_sent = int(state.get("last_reported_epoch", -1))

    if not args.no_dashboard:
        out = Path(args.dashboard)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(build_dashboard(run, rows, total), encoding="utf-8")
        print(f"dashboard: {out} ({len(rows)} epochs)")

    newest = max((int(r["epoch"]) for r in rows), default=-1)
    if newest > last_sent and not args.no_telegram:
        for row in [r for r in rows if int(r["epoch"]) > last_sent]:
            send_telegram(format_message(run, row, total))
        state["last_reported_epoch"] = newest
        state_path.write_text(json.dumps(state), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
