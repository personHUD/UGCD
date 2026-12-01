"""Evaluate RealOnly and interrupted Meta7 epoch-180 data with ETTh2 MICN."""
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

DATASET = "etth2"
MODEL = "MICN"
SOURCE = (ROOT / "outputs" / "runs" / "20260918_etth2_micn_full_dmodel32"
          / "meta7" / DATASET / MODEL / "cond_opt_gen_epoch_180.npy")
OUTPUT = ROOT / "outputs" / "runs" / "20260921_etth2_micn_meta7_epoch180_eval"


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sampler = MetaCondOptSampler.__new__(MetaCondOptSampler)
    sampler.dataset_name, sampler.device = DATASET, device
    cfg = sampler._load_config(MODEL)
    args = sampler._build_args(cfg, MODEL)
    args.use_gpu = device.type == "cuda"
    train, _, test, _ = real_data_loading(DATASET, "S")
    generated = np.load(SOURCE, allow_pickle=False).astype(np.float32, copy=False)
    if train.shape != (498, 108, 1) or generated.shape != (42, 108, 1):
        raise ValueError(f"unexpected shapes: train={train.shape}, generated={generated.shape}")
    if not np.isfinite(generated).all():
        raise ValueError("Meta7 generated data contains non-finite values")

    rows = []
    for method, train_input in (("RealOnly", train),
                                ("Meta7_epoch180", np.concatenate([train, generated], axis=0))):
        set_seed(3407)
        model = _build_model_standalone(args, MODEL, device)
        loss = _train_one_model(model, train_input, args.seq_len, args.pred_len,
                                device, nn.MSELoss(), args)
        mae, rmse, mape, horizons = _evaluate_model(
            model, test, args.seq_len, args.pred_len, device, args, DATASET)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        checkpoint = OUTPUT / f"{MODEL}_{method}.pth"
        torch.save(model.state_dict(), checkpoint)
        row = dict(dataset=DATASET, downstream_model=MODEL,
                   generation_method=method, seed=3407, status="OK",
                   n_real=len(train), n_gen=0 if method == "RealOnly" else len(generated),
                   seq_len=args.seq_len, pred_len=args.pred_len,
                   train_loss=float(loss), test_mae=float(mae),
                   test_rmse=float(rmse), test_mape=float(mape),
                   generated_file="" if method == "RealOnly" else str(SOURCE),
                   model_file=str(checkpoint),
                   finished_at=datetime.now().isoformat(timespec="seconds"))
        rows.append(row)
        (OUTPUT / f"horizons_{method}.json").write_text(
            json.dumps(horizons, indent=2), encoding="utf-8")
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (OUTPUT / "results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUTPUT / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
