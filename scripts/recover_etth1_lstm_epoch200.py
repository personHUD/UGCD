"""Recover downstream evaluation for the interrupted ETTh1/LSTM run."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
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
    set_seed,
)
from TSlib.lib.dataloader import real_data_loading  # noqa: E402


RUN_DIR = ROOT / "outputs" / "runs" / "20260922_etth1_lstm_last10_steps"
RESULT_DIR = RUN_DIR / "meta7" / "etth1" / "LSTM"
GENERATED = RESULT_DIR / "cond_opt_gen_epoch_200.npy"
SEED = 3407


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sampler = MetaCondOptSampler.__new__(MetaCondOptSampler)
    sampler.dataset_name = "etth1"
    sampler.device = device
    cfg = sampler._load_config("LSTM")
    args = sampler._build_args(cfg, "LSTM")
    args.use_gpu = device.type == "cuda"

    train, _, test, _ = real_data_loading(
        "etth1", cfg.get("data", "feature_mode", fallback="MS")
    )
    generated = np.load(GENERATED, allow_pickle=False).astype(np.float32, copy=False)
    if generated.shape != (65, 108, 1):
        raise ValueError(f"unexpected generated shape: {generated.shape}")
    if not np.isfinite(generated).all():
        raise ValueError("Epoch 200 generated data contains NaN/Inf")

    criterion = nn.MSELoss()
    rows = []
    horizons = {}
    models_dir = RESULT_DIR / "downstream_models_epoch200"
    models_dir.mkdir(parents=True, exist_ok=True)

    for variant, train_input in (
        ("A_real_only", train),
        ("B_real_plus_epoch200", np.concatenate([train, generated], axis=0)),
    ):
        set_seed(SEED)
        model = _build_model_standalone(args, "LSTM", device)
        train_loss = _train_one_model(
            model, train_input, args.seq_len, args.pred_len,
            device, criterion, args,
        )
        mae, rmse, mape, horizon_metrics = _evaluate_model(
            model, test, args.seq_len, args.pred_len, device, args, "etth1"
        )
        checkpoint = models_dir / f"LSTM_{variant}.pth"
        torch.save(model.state_dict(), checkpoint)
        rows.append({
            "variant": variant,
            "n_train": len(train_input),
            "n_generated": 0 if variant == "A_real_only" else len(generated),
            "train_loss": float(train_loss),
            "mae": float(mae),
            "rmse": float(rmse),
            "mape": float(mape),
            "checkpoint": str(checkpoint),
        })
        horizons[variant] = horizon_metrics
        torch.cuda.empty_cache()

    a, b = rows
    comparison = {
        "dataset": "etth1",
        "model": "LSTM",
        "generation_epoch": 200,
        "second_order_window": "last 10 mini-batch steps (191-200 of 200)",
        "seed": SEED,
        "generated_file": str(GENERATED),
        "generated_shape": list(generated.shape),
        "mae_A": a["mae"],
        "mae_B": b["mae"],
        "delta_mae": b["mae"] - a["mae"],
        "pct_mae": (b["mae"] - a["mae"]) / (a["mae"] + 1e-8) * 100.0,
        "rmse_A": a["rmse"],
        "rmse_B": b["rmse"],
        "delta_rmse": b["rmse"] - a["rmse"],
        "mape_A": a["mape"],
        "mape_B": b["mape"],
        "delta_mape": b["mape"] - a["mape"],
        "train_loss_A": a["train_loss"],
        "train_loss_B": b["train_loss"],
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }

    csv_path = RESULT_DIR / "downstream_eval.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison))
        writer.writeheader()
        writer.writerow(comparison)
    (RESULT_DIR / "downstream_eval.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (RESULT_DIR / "downstream_horizons_epoch200.json").write_text(
        json.dumps(horizons, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(comparison, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
