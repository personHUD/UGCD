"""Evaluate the three existing Beijing generator arrays with the Meta7 LSTM setup."""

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
    MetaCondOptSampler, _build_model_standalone, _evaluate_model,
    _train_one_model, set_seed,
)
from TSlib.lib.dataloader import real_data_loading  # noqa: E402

DATASET = "AirQuality(bj)"
METHODS = ("Diffusion-TS", "TimeGAN", "TimeVAE")
REFERENCE = (ROOT / "experiments" / "partial" / "beijing_unified_20260907"
             / "meta7" / DATASET / "LSTM" / "cond_opt_gen_epoch_50.npy")
OUTPUT = ROOT / "outputs" / "runs" / "20260917_bj_lstm_generators"


def save_rows(rows: list[dict]) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUTPUT / "results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sampler = MetaCondOptSampler.__new__(MetaCondOptSampler)
    sampler.dataset_name = DATASET
    sampler.device = device
    cfg = sampler._load_config("LSTM")
    args = sampler._build_args(cfg, "LSTM")
    args.use_gpu = device.type == "cuda"
    train, _, test, _ = real_data_loading(
        DATASET, cfg.get("data", "feature_mode", fallback="MS"))
    reference = np.load(REFERENCE, allow_pickle=False)
    n_gen = len(reference)
    if n_gen != 229 or train.shape != (991, 108, 1):
        raise ValueError(f"unexpected reference: n_gen={n_gen}, train={train.shape}")

    rows = []
    for method in METHODS:
        source = ROOT / "model" / method / "output" / DATASET / f"{DATASET}.npy"
        generated = np.load(source, allow_pickle=False)
        if generated.ndim != 3 or generated.shape[1:] != train.shape[1:]:
            raise ValueError(f"{method}: shape {generated.shape} vs {train.shape}")
        if len(generated) < n_gen or not np.isfinite(generated).all():
            raise ValueError(f"{method}: insufficient or nonfinite data")
        generated = generated[:n_gen].astype(np.float32, copy=False)
        train_input = np.concatenate([train, generated], axis=0)
        set_seed(3407)
        model = _build_model_standalone(args, "LSTM", device)
        loss = _train_one_model(model, train_input, args.seq_len,
                                args.pred_len, device, nn.MSELoss(), args)
        mae, rmse, mape, horizons = _evaluate_model(
            model, test, args.seq_len, args.pred_len, device, args, DATASET)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        checkpoint = OUTPUT / f"LSTM_{method}.pth"
        torch.save(model.state_dict(), checkpoint)
        row = dict(dataset=DATASET, downstream_model="LSTM",
                   generation_method=method, seed=3407, status="OK",
                   n_real=len(train), n_gen=n_gen, seq_len=args.seq_len,
                   pred_len=args.pred_len, lstm_hidden=args.lstm_hidden,
                   lstm_layers=args.lstm_layers, train_loss=float(loss),
                   test_mae=float(mae), test_rmse=float(rmse),
                   test_mape=float(mape), generated_file=str(source),
                   model_file=str(checkpoint), reference_file=str(REFERENCE),
                   finished_at=datetime.now().isoformat(timespec="seconds"))
        rows.append(row)
        save_rows(rows)
        (OUTPUT / f"horizons_{method}.json").write_text(
            json.dumps(horizons, indent=2), encoding="utf-8")
        print(json.dumps({"method": method, "mae": mae, "rmse": rmse,
                          "mape": mape}, ensure_ascii=False), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
