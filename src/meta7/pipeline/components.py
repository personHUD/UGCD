import random
from pathlib import Path

import numpy as np
import torch

from model.CTD_Mamba_Diff.lib.condition import build_conditions
from model.CTD_Mamba_Diff.lib.condition_vae import train_seq_condition_cvae
from model.CTD_Mamba_Diff.lib.config_loader import ConfigLoader
from TSlib.lib.dataloader import (
    DEFAULT_SPLIT_METHOD,
    full_real_data_loading,
    real_data_loading,
)


CONFIG_FILES = {
    "etth1": "etth1.conf",
    "etth2": "etth2.conf",
    "AirQuality(bj)": "AirQuality(bj).conf",
    "AirQuality(Italian)": "AirQuality(Italian).conf",
    "FD001": "C-MAPSS.conf",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_generation_conditions(dataset: str, split_method: str) -> np.ndarray:
    """Build conditions from the same generation-cluster train slice as train_g."""
    _, _, _, train_g_full, _, _ = full_real_data_loading(
        dataset, split_method=split_method)
    return build_conditions(dataset, ori_data=train_g_full)


def train_component(root: Path, dataset: str, stage: str, output: Path, seed: int,
                    split_method: str = DEFAULT_SPLIT_METHOD) -> Path:
    cfg = ConfigLoader(str(root / "model" / "CTD_Mamba_Diff" / "config" / CONFIG_FILES[dataset]))
    set_seed(seed)
    target = output / "components" / dataset
    vae_path = target / "vae" / f"{dataset}_seq_condition_vae.pth"
    ctd_dir = target / "ctd" / "checkpoint"
    cfg.condition_vae_ckpt = str(vae_path)

    if stage == "vae":
        vae_path.parent.mkdir(parents=True, exist_ok=True)
        conditions = _load_generation_conditions(dataset, split_method)
        if conditions.shape[-1] != cfg.condition_dim:
            raise ValueError(f"condition_dim mismatch: {conditions.shape[-1]} != {cfg.condition_dim}")
        train_seq_condition_cvae(conditions, cfg, device="cuda" if torch.cuda.is_available() else "cpu")
        return vae_path

    if not vae_path.exists():
        raise FileNotFoundError(f"VAE checkpoint not found: {vae_path}")
    _, _, _, train_g = real_data_loading(
        dataset, cfg.feature_mode, split_method=split_method)
    conditions = torch.as_tensor(
        _load_generation_conditions(dataset, split_method), dtype=torch.float32)
    if len(conditions) != len(train_g):
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(conditions), len(train_g), replace=len(conditions) < len(train_g))
        conditions = conditions[indices]
    if train_g.shape[-1] != cfg.data_dim or conditions.shape[-1] != cfg.condition_dim:
        raise ValueError("CTD data/condition dimensions do not match configuration")
    ctd_dir.mkdir(parents=True, exist_ok=True)
    cfg.checkpoint_dir = str(ctd_dir)
    cfg.generated_data_dir = str(target / "ctd")
    from model.CTD_Mamba_Diff.modules.model import CTD_Mamba_Diff
    CTD_Mamba_Diff(cfg, train_g).train_diff(conditions=conditions)
    return ctd_dir / "CTD_Mamba_best.pth"
