"""Validate six ETTh1 generation methods with one fixed MICN initialization.

RealOnly and Meta7 are read from an existing Meta7 downstream result.  The
four baseline generators are retrained after loading the exact fixed MICN
state used by that Meta7 run.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.meta7.engine import (  # noqa: E402
    MetaCondOptSampler,
    _build_model_standalone,
    _evaluate_model,
    _train_one_model,
    build_ctd_config,
    set_seed,
)
from TSlib.lib.dataloader import real_data_loading  # noqa: E402


SEED = 3407
DATASET = "etth1"
METHODS = ("Diffusion-TS", "TimeGAN", "TimeVAE")
META7_CSV = (
    ROOT / "outputs" / "runs" / "etth1_micn_last10_seed3407" /
    "meta7" / "etth1" / "MICN" / "downstream_eval.csv"
)
FIXED_INIT = (
    ROOT / "artifacts" / "forecasters" / "validated" / "etth1" /
    "base" / "rand_init_MICN.pth"
)
OUTPUT = (
    ROOT / "outputs" / "runs" /
    "etth1_micn_fixed_init_validation_20261010"
)


def generator_path(method: str) -> Path:
    return ROOT / "model" / method / "output" / "etth1" / "etth1.npy"


def load_fixed_state() -> dict[str, torch.Tensor]:
    states = torch.load(FIXED_INIT, map_location="cpu")
    if not isinstance(states, list) or len(states) != 1:
        raise ValueError(f"expected one MICN state in {FIXED_INIT}, got {type(states)}")
    state = states[0]
    regression = state["regression.weight"]
    native = torch.full_like(regression, 1.0 / regression.shape[0])
    if torch.equal(regression, native):
        raise AssertionError("fixed MICN state unexpectedly contains native regression initialization")
    return state


def assert_loaded_exactly(model: nn.Module, expected: dict[str, torch.Tensor]) -> None:
    actual = model.state_dict()
    if actual.keys() != expected.keys():
        raise AssertionError("MICN state_dict keys differ from fixed initialization")
    mismatched = [name for name in actual if not torch.equal(actual[name].cpu(), expected[name])]
    if mismatched:
        raise AssertionError(f"MICN did not load fixed initialization: {mismatched[:5]}")


def existing_rows() -> list[dict]:
    with META7_CSV.open(newline="", encoding="utf-8-sig") as stream:
        row = next(csv.DictReader(stream))
    return [
        {
            "method": "RealOnly",
            "mae": float(row["mae_A"]),
            "rmse": float(row["rmse_A"]),
            "mape": float(row["mape_A"]),
            "source": str(META7_CSV),
        },
        {
            "method": "Meta7",
            "mae": float(row["mae_B"]),
            "rmse": float(row["rmse_B"]),
            "mape": float(row["mape_B"]),
            "source": str(META7_CSV),
        },
    ]


def main() -> int:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    feature_mode = getattr(build_ctd_config(DATASET), "feature_mode", "MS")
    train, _, test, _ = real_data_loading(DATASET, feature_mode)

    sampler = MetaCondOptSampler.__new__(MetaCondOptSampler)
    sampler.dataset_name = DATASET
    sampler.device = device
    config = sampler._load_config("MICN")
    args = sampler._build_args(config, "MICN")
    args.seed = SEED
    args.use_gpu = device.type == "cuda"

    fixed_state = load_fixed_state()
    rows = existing_rows()
    n_gen = 65

    for method in METHODS:
        source = generator_path(method)
        generated = np.load(source, allow_pickle=False)
        if generated.ndim != 3 or generated.shape[1:] != train.shape[1:]:
            raise ValueError(f"{method}: shape mismatch {generated.shape} vs {train.shape}")
        if len(generated) < n_gen or not np.isfinite(generated).all():
            raise ValueError(f"{method}: insufficient or nonfinite generated data")
        train_input = np.concatenate(
            [train, generated[:n_gen].astype(np.float32, copy=False)], axis=0)

        set_seed(SEED)
        model = _build_model_standalone(args, "MICN", device)
        model.load_state_dict(fixed_state, strict=True)
        assert_loaded_exactly(model, fixed_state)
        model._meta7_single_target = False

        loss = _train_one_model(
            model, train_input, args.seq_len, args.pred_len,
            device, nn.MSELoss(), args,
        )
        mae, rmse, mape, _ = _evaluate_model(
            model, test, args.seq_len, args.pred_len, device, args, DATASET)
        rows.append({
            "method": method,
            "mae": float(mae),
            "rmse": float(rmse),
            "mape": float(mape),
            "train_loss": float(loss),
            "source": str(source),
        })
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    real_mae = rows[0]["mae"]
    for row in rows:
        row["delta_mae"] = row["mae"] - real_mae
        row["pct_mae"] = 100.0 * row["delta_mae"] / real_mae

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "six_method_results.csv").open(
        "w", newline="", encoding="utf-8-sig") as stream:
        fields = ("method", "mae", "rmse", "mape", "delta_mae", "pct_mae",
                  "train_loss", "source")
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / "six_method_results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
