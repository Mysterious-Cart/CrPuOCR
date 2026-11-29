"""Arm presets shared by the notebooks, the orchestrator and the Vast runner.

Each preset is the same `ARM` dict shape used in `notebooks/02_train.ipynb`, so a
run is described once and launched anywhere.

CPU paths (manifests, corpus) differ between this machine and a rental host; the
runner rewrites `train_manifest` / `dev_manifest` for the target via `data_paths`.
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NETRA = Path("D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth")

LOCAL_DATA = {
    "train_manifest": "D:/khmer-datasets/bilingual-filtered/train_106k_h64.tsv",
    "dev_manifest": "D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv",
}

# on a rental host the corpus is pulled from HF and rebuilt there
VAST_DATA = {
    "hf_repo": "Mysterious-Cart/crpucocr-khmer-106k",
    "hf_file": "data_subset.tgz",
    "max_tokens": 500,
    "n_train": 106_000,
    "n_dev": 2_400,
}


def _base(name: str) -> dict:
    return dict(
        name=name,
        train_manifest=LOCAL_DATA["train_manifest"],
        dev_manifest=LOCAL_DATA["dev_manifest"],
        model=dict(enc_d_model=448, enc_layers=6, d_model=384, nhead=8,
                   dim_feedforward=1024, patch_size=8, pos_mode="table"),
        optim=dict(base_lr=7e-5, decoder_lr_scale=0.1, xattn_lr_abs=2.1e-5,
                   mem_proj_lr_scale=1.0, optimizer="adam", weight_decay=0.0),
        schedule=dict(epochs=15, warmup_epochs=0, dropout=0.1, scheduler="cosine",
                      min_lr=1e-6, token_dropout=0.0, input_token_dropout=0.0),
        batch=dict(batch_tokens=32768, max_images=128, attn_cap=2 ** 29, num_workers=2),
        io=dict(init_decoder=str(NETRA), init_model=None,
                out_dir=str(REPO / "runs" / name), device="cuda:0",
                seed=1234, train_probe=384),
    )


def preset(name: str) -> dict:
    """Resolve a preset: G (measured), plus the arms that were never run."""
    n = name.lower()

    if n in ("f", "f_tokdrop"):
        # the 10-epoch run currently on cuda:0: stock 16.85M model, adamw, 15% token dropout
        a = _base("F_xattn03_adamw05")
        a["train_manifest"] = "D:/khmer-datasets/bilingual-filtered/train_106k_khmer.tsv"
        a["model"].update(enc_d_model=0, enc_layers=0)
        a["optim"].update(base_lr=7e-5, decoder_lr_scale=0.1, xattn_lr_abs=2.1e-6,
                          optimizer="adamw", weight_decay=0.05)
        a["schedule"].update(epochs=10, warmup_epochs=2, token_dropout=0.15)
        a["batch"].update(attn_cap=2 ** 27, num_workers=2)
        return a

    if n in ("f_no_tokdrop", "f_notokdrop", "f0"):
        # F minus the 15% memory-token dropout — the only change
        a = preset("f")
        a["name"] = "F_notokdrop_10ep"
        a["schedule"].update(token_dropout=0.0)
        a["io"]["out_dir"] = str(REPO / "runs" / "F_notokdrop_10ep")
        return a

    if n in ("p16", "p16_1p5m", "patch16_1p5m"):
        # F's architecture on the 1.5M corpus with 16x16 patches: the patch change
        # cuts tokens/line ~4x, so the image cap must scale with it or the token
        # budget never binds.
        a = preset("f")
        a["name"] = "F_p16_1p5m_10ep"
        a["model"].update(patch_size=16)
        a["batch"].update(max_images=256)
        a["io"]["out_dir"] = str(REPO / "runs" / "F_p16_1p5m_10ep")
        return a

    if n in ("p16_5090", "p16s"):
        # The same run, continued on a rented 5090 (32 GB): identical LR groups and
        # schedule, larger batch. The arm NAME stays F_p16_1p24m_local so the HF
        # checkpoint is found and metrics/curve continue in one run instead of forking.
        #
        # 160 images / 24k tokens is ~1.6x the 16 GB setting (which peaked ~13 GB of
        # 15.9). Doubling the token budget on a 32 GB card looked risky for a paid
        # box, so this leaves headroom; raise it once a real peak-memory number exists.
        a = preset("p16_local")
        a["batch"].update(max_images=160, batch_tokens=24576, num_workers=8)
        a["io"].update(out_dir=str(REPO / "runs" / "F_p16_1p24m_local"), device="cuda:0")
        return a

    if n in ("p16_local", "p16l"):
        # same arm as p16, but on this machine: the 1.24M manifest built from the
        # local extraction, dev = 2,400 real-world lines.
        # Batch ceiling is set by the 16 GB card, not by the token budget: at patch 16
        # a 256-image / 32k-token batch OOM'd in backward (15.2 GB of 15.9), so the
        # local preset caps at 96 images / 16k tokens (~13 GB, ~3 GB headroom).
        a = preset("p16")
        a["name"] = "F_p16_1p24m_local"
        a["train_manifest"] = "D:/khmer-datasets/filtered-1p5m/train_1p24m.tsv"
        a["dev_manifest"] = "D:/khmer-datasets/filtered-1p5m/dev_real_2400.tsv"
        # max_images/batch_tokens: a 16 GB card caps the batch, not the token budget
        # (256 images / 32k OOM'd in backward at 15.2 GB).
        # num_workers 4, not 8: every worker process commits its own Torch runtime, and
        # with a 64 GB pagefile the commit limit (95 GB) was exhausted — error 1455 in
        # the dataloader. Loader throughput was never the bottleneck (GPU 81-96%).
        a["batch"].update(max_images=96, batch_tokens=16384, num_workers=4)
        a["io"].update(out_dir=str(REPO / "runs" / "F_p16_1p24m_local"), device="cuda:1")
        return a

    if n in ("g", "g15", "g_enc448"):
        return _base("G_enc448_adapter")

    if n in ("h", "h15", "h_cosine"):
        a = _base("H_cosine35")
        a["schedule"].update(epochs=35, warmup_epochs=2, input_token_dropout=0.15)
        return a

    if n in ("l1e-4", "b1e-4", "bisect1"):
        a = _base("B1e-4")
        a["optim"].update(base_lr=1e-4, decoder_lr_scale=0.05, xattn_lr_abs=1e-4)
        a["schedule"].update(epochs=1)
        return a

    if n in ("l1p75e-4", "b1p75e-4", "bisect2"):
        a = _base("B1p75e-4")
        a["optim"].update(base_lr=1.75e-4, decoder_lr_scale=0.05, xattn_lr_abs=1e-4)
        a["schedule"].update(epochs=1)
        return a

    if n in ("l2p5e-4", "b2p5e-4", "bisect3"):
        a = _base("B2p5e-4")
        a["optim"].update(base_lr=2.5e-4, decoder_lr_scale=0.05, xattn_lr_abs=1e-4)
        a["schedule"].update(epochs=1)
        return a

    raise SystemExit(f"unknown preset {name!r}; known: g, h, b1e-4, b1p75e-4, b2p5e-4")


def rewrite_data_paths(arm: dict, root: str) -> dict:
    """Point the manifests at a rental host's working copy."""
    a = dict(arm)
    a["train_manifest"] = f"{root}/work/data/train_b.tsv"
    a["dev_manifest"] = f"{root}/work/data/dev_b.tsv"
    return a
