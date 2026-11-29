"""Shared helpers for the CrPuOCR notebooks.

The notebooks are thin: this module owns the parts that are easy to get wrong —
building the training command (including the LR-scale arithmetic), loading a
checkpoint that may be wider than the default, and computing CER both
teacher-forced and free-running.

Run the self-check any time:  python notebooks/nb_utils.py --selftest
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch  # noqa: E402
from PIL import Image  # noqa: E402


# --------------------------------------------------------------------------- paths
def resolve(*parts: str) -> Path:
    """Path relative to the repo root (works from any notebook cwd)."""
    return REPO.joinpath(*parts)


# ------------------------------------------------------------------ train command
def lr_groups(arm: dict) -> dict:
    """Resolve the four learning rates from an arm dict.

    train.py computes:  pixel = base,  decoder = base*dec_scale,
                        cross-attn = base*dec_scale*xattn_scale,
                        mem_proj  = base*mem_scale
    so an ABSOLUTE cross-attn target must be divided by (base*dec_scale). This is
    the single most common mistake when hand-writing the command line.
    """
    o = arm["optim"]
    base = float(o["base_lr"])
    dec = float(o.get("decoder_lr_scale", 0.1))
    if "xattn_lr_abs" in o and o["xattn_lr_abs"] is not None:
        xattn_scale = float(o["xattn_lr_abs"]) / (base * dec)
    else:
        xattn_scale = float(o.get("xattn_lr_scale", 1.0))
    return {
        "pixel": base,
        "decoder": base * dec,
        "cross_attn": base * dec * xattn_scale,
        "mem_proj": base * float(o.get("mem_proj_lr_scale", 1.0)),
        "decoder_lr_scale": dec,
        "xattn_lr_scale": xattn_scale,
        "mem_proj_lr_scale": float(o.get("mem_proj_lr_scale", 1.0)),
    }


def build_train_cmd(arm: dict) -> list[str]:
    """Turn an arm dict into the exact `python scripts/train.py ...` argv."""
    m, o, s, b, io = arm["model"], arm["optim"], arm["schedule"], arm["batch"], arm["io"]
    lr = lr_groups(arm)
    cmd = [
        sys.executable,
        str(resolve("scripts", "train.py")),
        "--train-manifest", str(arm["train_manifest"]),
        "--dev-manifest", str(arm["dev_manifest"]),
        "--epochs", str(s["epochs"]),
        "--warmup-epochs", str(s.get("warmup_epochs", 0)),
        "--scheduler", s.get("scheduler", "cosine"),
        "--min-lr", repr(float(s.get("min_lr", 1e-6))),
        "--batch-tokens", str(b.get("batch_tokens", 32768)),
        "--max-images", str(b.get("max_images", 128)),
        "--attn-cap-elems", str(b.get("attn_cap", 2 ** 29)),
        "--lr", repr(lr["pixel"]),
        "--decoder-lr-scale", repr(lr["decoder_lr_scale"]),
        "--xattn-lr-scale", f"{lr['xattn_lr_scale']:.6g}",
        "--mem-proj-lr-scale", repr(lr["mem_proj_lr_scale"]),
        "--dropout", str(s.get("dropout", 0.1)),
        "--token-dropout", str(s.get("token_dropout", 0.0)),
        "--input-token-dropout", str(s.get("input_token_dropout", 0.0)),
        "--pos-mode", m.get("pos_mode", "table"),
        "--num-workers", str(b.get("num_workers", 4)),
        "--train-probe", str(io.get("train_probe", 384)),
        "--enc-d-model", str(m.get("enc_d_model", 0)),
        "--enc-layers", str(m.get("enc_layers", 0)),
        "--device", io.get("device", "cuda:0"),
        "--out-dir", str(io["out_dir"]),
    ]
    if io.get("resume"):
        cmd += ["--resume", str(io["resume"])]
    if io.get("init_decoder") and not io.get("resume"):
        cmd += ["--init-decoder", str(io["init_decoder"])]
    if io.get("init_model"):
        cmd += ["--init-model", str(io["init_model"])]
    if io.get("seed") is not None:
        cmd += ["--seed", str(io["seed"])]
    if o.get("optimizer") and o["optimizer"] != "adam":
        cmd += ["--optimizer", o["optimizer"]]
    if o.get("weight_decay"):
        cmd += ["--weight-decay", str(o["weight_decay"])]
    # optional extras, only when the arm asks for them
    if s.get("limit"):
        cmd += ["--limit", str(s["limit"])]
    if m.get("patch_size"):
        cmd += ["--patch-size", str(m["patch_size"])]
    if m.get("stem_layers"):
        cmd += ["--stem-layers", str(m["stem_layers"])]
    if m.get("qk_norm"):
        cmd += ["--qk-norm"]
    if s.get("freeze_decoder_epochs"):
        cmd += ["--freeze-decoder-epochs", str(s["freeze_decoder_epochs"])]
    if s.get("repetition_penalty"):
        cmd += ["--repetition-penalty", str(s["repetition_penalty"])]
    if io.get("val_decode_lines") is not None:
        cmd += ["--val-decode-lines", str(io["val_decode_lines"])]
    if io.get("log_every"):
        cmd += ["--log-every", str(io["log_every"])]
    return cmd


def describe_arm(arm: dict) -> str:
    """One-line audit of the resolved settings — print this before launching."""
    lr = lr_groups(arm)
    m, s = arm["model"], arm["schedule"]
    return (
        f"{arm.get('name', '?')}: enc d{m.get('enc_d_model', 384)}x{m.get('enc_layers', 6)} "
        f"| LR pixel {lr['pixel']:.3g} decoder {lr['decoder']:.3g} "
        f"xattn {lr['cross_attn']:.3g} (scale {lr['xattn_lr_scale']:.4g}) "
        f"mem_proj {lr['mem_proj']:.3g} "
        f"| {s.get('epochs')} ep, warmup {s.get('warmup_epochs', 0)}, "
        f"{s.get('scheduler', 'cosine')} -> min_lr {s.get('min_lr', 1e-6):.1e}, "
        f"dropout {s.get('dropout', 0.1)}, tok-drop {s.get('token_dropout', 0)}, "
        f"in-tok-drop {s.get('input_token_dropout', 0)}"
    )


def run_train(cmd: list[str], cwd: Path | None = None) -> int:
    """Run the trainer, streaming its output into the notebook."""
    cwd = cwd or REPO
    print(" ".join(cmd))
    with subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        for line in p.stdout:
            print(line.rstrip())
        return p.wait()


# ------------------------------------------------------------------- checkpoints
def load_checkpoint(path, device="cuda", enc_d_model=0, enc_layers=0):
    """Load any CrPuOCR checkpoint, honouring a widened encoder.

    The stored `config` is not always complete, so the caller can force
    enc_d_model/enc_layers. Returns (model, tokenizer, cfg, meta).
    """
    from crpuc.model.model import CrPuOCR, CrPuOCRConfig
    from crpuc.tokenizer import ClusterTokenizer

    state = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = state.get("model_state_dict", state)
    fields = set(CrPuOCRConfig.__dataclass_fields__)
    cfg = CrPuOCRConfig(**{k: v for k, v in (state.get("config") or {}).items() if k in fields})
    # infer the encoder width from the weights when the caller did not say
    if not enc_d_model:
        w = sd.get("encoder.layers.layers.0.self_attn.out_proj.weight")
        enc_d_model = int(w.shape[-1]) if w is not None else cfg.d_model
    if not enc_layers:
        n = 0
        while f"encoder.layers.layers.{n}.norm1.weight" in sd:
            n += 1
        enc_layers = n or cfg.num_encoder_layers
    cfg.enc_d_model, cfg.enc_layers = int(enc_d_model), int(enc_layers)

    model = CrPuOCR(cfg)
    model.load_state_dict(sd)
    model.to(device).eval()
    tok = ClusterTokenizer(resolve("crpuc/assets/char2idx_cluster.json"))
    return model, tok, cfg, state.get("meta")


def read_metrics(out_dir) -> list[dict]:
    p = Path(out_dir) / "metrics.csv"
    if not p.is_file():
        return []
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------- decoding
def _open(path):
    with Image.open(path) as im:
        from crpuc.preprocess import preprocess_image

        return preprocess_image(im), (im.width, im.height)


def eval_manifest(model, tok, manifest, n=50, device="cuda", greedy=True, max_len=None):
    """CER on the first n lines, both teacher-forced and greedy.

    teacher-forced: the decoder is handed the true prefix, so this measures
    "can it reproduce text when the answer is in front of it".
    greedy: free-running — the number a user would actually experience.
    """
    from crpuc.data.manifest import read_manifest
    from crpuc.metrics import char_error_rate
    from crpuc.predictor import Predictor

    samples = read_manifest(str(manifest))[:n]
    predictor = Predictor(model, tok, device=device)
    rows = []
    for s in samples:
        image, size = _open(s.image_path)
        tf_cer = teacher_forced_cer(model, tok, image, s.text, device=device)
        hyp = predictor.predict(image, beam_width=1, max_len=max_len) if greedy else None
        rows.append({
            "ref": s.text,
            "tf_cer": tf_cer,
            "greedy": hyp,
            "greedy_cer": char_error_rate(s.text, hyp) if hyp is not None else None,
            "size": size,
        })
    return rows


@torch.no_grad()
def teacher_forced_cer(model, tok, image, ref_text, device="cuda") -> float:
    """CER of the argmax of a teacher-forced pass (prefix given, next token scored)."""
    from crpuc.metrics import char_error_rate

    ids = tok.encode(ref_text)
    labels = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model([image.to(device)], labels)          # (1, L-1, V)
    pred_ids = logits.argmax(-1)[0].tolist()
    hyp = tok.decode(pred_ids)
    return char_error_rate(ref_text, hyp)


@torch.no_grad()
def collapse_report(rows) -> dict:
    """Signatures that separate 'learning slowly' from 'collapsed'."""
    outs = [r["greedy"] for r in rows if r["greedy"] is not None]
    empty = sum(1 for o in outs if not o.strip())
    distinct = len(set(outs))
    return {
        "n": len(outs),
        "empty_rate": empty / max(1, len(outs)),
        "distinct": distinct,
        "mean_greedy_cer": sum(r["greedy_cer"] for r in rows if r["greedy_cer"] is not None)
        / max(1, len(outs)),
        "mean_tf_cer": sum(r["tf_cer"] for r in rows) / max(1, len(rows)),
    }


def nonfinite_report(model) -> int:
    return sum(0 if torch.isfinite(p).all() else 1 for p in model.parameters())


# ------------------------------------------------------------------- presentation
def table(rows, columns=None):
    """DataFrame when pandas is installed, otherwise an aligned text table.

    The notebooks must not hard-require pandas: the project venv is pinned and
    deliberately small. Install pandas/matplotlib for the richer view
    (see notebooks/requirements.txt).
    """
    try:
        import pandas as pd
        return pd.DataFrame(rows, columns=columns)
    except ImportError:
        if not rows:
            print("(no rows)")
            return None
        cols = columns or list(rows[0].keys())
        width = {c: max(len(str(c)), *(len(f"{r.get(c, '')}") for r in rows)) for c in cols}
        print(" | ".join(f"{c:<{width[c]}}" for c in cols))
        for r in rows:
            print(" | ".join(f"{str(r.get(c, '')):<{width[c]}}" for c in cols))
        return None


def plot_metrics(out_dir, save=True):
    """Loss/CER curves from metrics.csv; no-op with a printed table without matplotlib."""
    rows = read_metrics(out_dir)
    if not rows:
        print("no epochs logged yet in", out_dir)
        return None
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[matplotlib not installed] metrics:")
        for r in rows:
            print(f"  ep {r['epoch']:>2}  loss {float(r['train_loss']):.3f}  "
                  f"train {float(r['tr_cer'])*100:5.1f}%  dev {float(r['te_cer'])*100:5.1f}%  "
                  f"greedy {float(r['greedy_cer'])*100:6.1f}%")
        return None
    ep = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(ep, [float(r["train_loss"]) for r in rows], marker="o", ms=3)
    ax[0].set_title("train loss")
    ax[1].plot(ep, [float(r["tr_cer"]) * 100 for r in rows], marker="o", ms=3, label="train TF")
    ax[1].plot(ep, [float(r["te_cer"]) * 100 for r in rows], marker="s", ms=3, label="dev TF")
    ax[1].plot(ep, [float(r["greedy_cer"]) * 100 for r in rows], marker="^", ms=3, label="dev greedy")
    ax[1].set_title("CER %"); ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout()
    if save:
        p = Path(out_dir) / "curves.png"
        plt.savefig(p, dpi=120)
        print("wrote", p)
    plt.show()
    return fig


# ------------------------------------------------------------------------ selftest
def _selftest() -> int:
    arm = {
        "name": "selftest",
        "train_manifest": "data/train.tsv",
        "dev_manifest": "data/dev.tsv",
        "model": {"enc_d_model": 448, "enc_layers": 6, "d_model": 384},
        "optim": {"base_lr": 4e-4, "decoder_lr_scale": 0.05, "xattn_lr_abs": 3e-4},
        "schedule": {"epochs": 15, "warmup_epochs": 2, "input_token_dropout": 0.15},
        "batch": {},
        "io": {"out_dir": "runs/x", "init_decoder": "best.pth"},
    }
    lr = lr_groups(arm)
    assert abs(lr["cross_attn"] - 3e-4) < 1e-12, lr
    assert abs(lr["decoder"] - 2e-5) < 1e-12, lr
    assert abs(lr["mem_proj"] - 4e-4) < 1e-12, lr
    print(describe_arm(arm))
    print(" ".join(build_train_cmd(arm)))
    print("selftest OK")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        raise SystemExit(_selftest())
    print(__doc__)
