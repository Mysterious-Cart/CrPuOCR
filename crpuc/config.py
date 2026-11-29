"""Config loading. One YAML file is the single source of truth for
train / eval / inference (this is what removes the KHMER_POOL_W-style silent
mismatch failure of the previous project).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from .model.model import CrPuOCRConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "config.yaml"


@dataclass
class Paths:
    hf_root: str = "D:/khmer-datasets"
    train_manifest: str = "data/train.tsv"
    dev_manifest: str = "data/dev.tsv"
    eval_manifests: dict = field(default_factory=dict)
    num_workers: int = 4


@dataclass
class TrainSettings:
    batch_tokens: int = 4096
    max_batch_images: int = 64
    epochs: int = 100
    optimizer: str = "adam"
    lr_schedule: str = "warmup_cosine"
    base_lr: float = 1.0e-4
    min_lr: float = 1.0e-6
    warmup_epochs: int = 5
    scheduler: str = "cosine"      # cosine | linear | constant (post-warmup decay)
    precision: str = "bf16"
    grad_clip_norm: float = 1.0
    early_stop_patience: int = 8
    seed: int = 1234


@dataclass
class Config:
    project: dict = field(default_factory=dict)
    data: Paths = field(default_factory=Paths)
    model: CrPuOCRConfig = field(default_factory=CrPuOCRConfig)
    train: TrainSettings = field(default_factory=TrainSettings)
    tokenizer: dict = field(default_factory=dict)
    preprocess: dict = field(default_factory=dict)
    eval: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)


def _model_config(section: dict) -> CrPuOCRConfig:
    """Map the YAML model/decoder sections onto CrPuOCRConfig field names."""
    model_cfg = CrPuOCRConfig()
    decoder = section.get("decoder", {}) or {}
    m = section.get("model", {}) or {}

    model_cfg.d_model = m.get("d_model", model_cfg.d_model)
    model_cfg.nhead = m.get("nhead", model_cfg.nhead)
    model_cfg.num_encoder_layers = m.get("num_encoder_layers", model_cfg.num_encoder_layers)
    model_cfg.dim_feedforward = m.get("dim_feedforward", model_cfg.dim_feedforward)
    model_cfg.dropout = m.get("dropout", model_cfg.dropout)
    model_cfg.patch_size = m.get("patch_size", model_cfg.patch_size)
    model_cfg.in_channels = m.get("in_channels", model_cfg.in_channels)
    model_cfg.max_tokens_per_line = m.get("max_tokens_per_line", model_cfg.max_tokens_per_line)
    model_cfg.max_factor = max(m.get("downsample_factors", [model_cfg.max_factor]))
    model_cfg.pos_mode = m.get("pos_mode", model_cfg.pos_mode)
    model_cfg.pos_freqs = m.get("pos_freqs", model_cfg.pos_freqs)
    model_cfg.qk_norm = bool(m.get("qk_norm", model_cfg.qk_norm))
    # Optional wider/narrower encoder. 0 keeps the single-width (legacy) model.
    model_cfg.enc_d_model = int(m.get("enc_d_model", model_cfg.enc_d_model) or 0)
    model_cfg.enc_layers = int(m.get("enc_layers", model_cfg.enc_layers) or 0)
    model_cfg.mem_proj = bool(m.get("mem_proj", model_cfg.mem_proj))

    model_cfg.num_decoder_layers = decoder.get("num_decoder_layers", model_cfg.num_decoder_layers)
    model_cfg.max_decode_len = decoder.get("max_decode_len", model_cfg.max_decode_len)
    model_cfg.vocab_size = decoder.get("vocab_size", model_cfg.vocab_size)
    model_cfg.pad_id = decoder.get("pad_id", model_cfg.pad_id)
    model_cfg.sos_id = decoder.get("sos_id", model_cfg.sos_id)
    model_cfg.eos_id = decoder.get("eos_id", model_cfg.eos_id)
    model_cfg.unk_id = decoder.get("unk_id", model_cfg.unk_id)
    return model_cfg


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    data_section = raw.get("data", {}) or {}
    paths = Paths(
        hf_root=data_section.get("hf_root", Paths.hf_root),
        train_manifest=data_section.get("train_manifest", Paths.train_manifest),
        dev_manifest=data_section.get("dev_manifest", Paths.dev_manifest),
        eval_manifests=data_section.get("eval_manifests", {}) or {},
        num_workers=data_section.get("num_workers", 4),
    )

    train_raw = raw.get("train", {}) or {}
    known = {f.name for f in fields(TrainSettings)}
    train_settings = TrainSettings(**{k: v for k, v in train_raw.items() if k in known})

    return Config(
        project=raw.get("project", {}) or {},
        data=paths,
        model=_model_config(raw),
        train=train_settings,
        tokenizer=raw.get("tokenizer", {}) or {},
        preprocess=raw.get("preprocess", {}) or {},
        eval=raw.get("eval", {}) or {},
        raw=raw,
    )
