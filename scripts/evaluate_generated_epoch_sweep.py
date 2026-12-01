"""Retrain one downstream model for every saved Meta7 generation snapshot."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "legacy"))

from run_downstream_evaluator import DownstreamEvaluator  # noqa: E402
from run_sample2_meta7 import (  # noqa: E402
    _build_model_standalone,
    _evaluate_model,
    _train_one_model,
    set_seed,
)
from TSlib.lib.dataloader import real_data_loading  # noqa: E402


EPOCH_RE = re.compile(r"cond_opt_gen_epoch_(\d+)\.npy$")


def load_array(path: Path) -> np.ndarray:
    value = np.load(path, allow_pickle=False)
    if value.ndim != 3 or not np.issubdtype(value.dtype, np.number):
        raise ValueError(f"invalid array: shape={value.shape}, dtype={value.dtype}")
    value = value.astype(np.float32, copy=False)
    if not np.isfinite(value).all():
        raise ValueError("generated data contains NaN/Inf")
    return value


def write_results(rows: list[dict], output_dir: Path) -> None:
    fields = sorted({key for row in rows for key in row})
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", default="LSTM")
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3407)
    args_cli = parser.parse_args()

    snapshots = []
    for path in args_cli.generated_dir.glob("cond_opt_gen_epoch_*.npy"):
        match = EPOCH_RE.match(path.name)
        if match:
            snapshots.append((int(match.group(1)), path))
    snapshots.sort()
    if not snapshots:
        raise FileNotFoundError(f"no generation snapshots in {args_cli.generated_dir}")

    args_cli.output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = args_cli.output_dir / "models"
    model_dir.mkdir(exist_ok=True)
    evaluator = DownstreamEvaluator(
        dataset=args_cli.dataset,
        gen_mode=None,
        models=[args_cli.model],
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        save_dir=str(args_cli.output_dir / "builder"),
        seed=args_cli.seed,
    )
    cfg = evaluator._load_config(args_cli.model)
    model_args = evaluator._build_args(cfg, args_cli.model)
    model_args.lstm_hidden = cfg.getint("model", "lstm_hidden", fallback=64)
    model_args.lstm_layers = cfg.getint("model", "lstm_layers", fallback=1)
    model_args.lstm_dropout = cfg.getfloat("model", "lstm_dropout", fallback=0.1)
    train, _, test, _ = real_data_loading(
        args_cli.dataset, cfg.get("data", "feature_mode", fallback="MS")
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    rows: list[dict] = []
    for epoch, generated_path in snapshots:
        row = {
            "dataset": args_cli.dataset,
            "downstream_model": args_cli.model,
            "generation_epoch": epoch,
            "seed": args_cli.seed,
            "status": "RUNNING",
            "n_real": len(train),
            "n_test": len(test),
            "generated_file": str(generated_path),
            "error": "",
        }
        try:
            generated = load_array(generated_path)
            if tuple(generated.shape[1:]) != tuple(train.shape[1:]):
                raise ValueError(f"shape mismatch: {generated.shape} vs {train.shape}")
            train_input = np.concatenate([train, generated], axis=0)
            set_seed(args_cli.seed)
            model = _build_model_standalone(model_args, args_cli.model, device)
            loss = _train_one_model(
                model, train_input, model_args.seq_len, model_args.pred_len,
                device, nn.MSELoss(), model_args,
            )
            mae, rmse, mape, horizons = _evaluate_model(
                model, test, model_args.seq_len, model_args.pred_len,
                device, model_args, args_cli.dataset,
            )
            checkpoint = model_dir / f"{args_cli.model}_epoch_{epoch}.pth"
            torch.save(model.state_dict(), checkpoint)
            row.update(
                status="OK", n_gen=len(generated), n_train_total=len(train_input),
                seq_len=model_args.seq_len, pred_len=model_args.pred_len,
                train_loss=float(loss), test_mae=float(mae),
                test_rmse=float(rmse), test_mape=float(mape),
                horizon_metrics=horizons, model_file=str(checkpoint),
            )
        except Exception as exc:
            traceback.print_exc()
            row.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        row["finished_at"] = datetime.now().isoformat(timespec="seconds")
        rows.append(row)
        write_results(rows, args_cli.output_dir)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
