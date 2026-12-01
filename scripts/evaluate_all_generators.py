

from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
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
    build_ctd_config,
    set_seed,
)
from src.meta7.registry import DATASETS, MODELS  # noqa: E402
from TSlib.lib.dataloader import (  # noqa: E402
    DEFAULT_SPLIT_METHOD,
    SPLIT_METHODS,
    real_data_loading,
)


DEFAULT_MODELS = (
    "DLinear", "Informer", "LSTM", "MICN", "PatchTST", "RLinear",
    "TimesNet", "TSMixer",
)
DEFAULT_METHODS = (
    "Meta7", "Diffusion-TS", "TimeGAN", "TimeVAE",
)
FIELDS = (
    "dataset", "split_method", "downstream_model", "generation_method", "seed", "status",
    "n_real", "n_gen", "seq_len", "pred_len", "train_loss", "test_mae",
    "test_rmse", "test_mape", "generated_file", "model_file",
    "reference_file", "input_channels", "target_name", "target_index",
    "historical_rul_as_input", "error", "finished_at",
)


def generator_path(root: Path, method: str, dataset: str) -> Path:
    """Return the canonical existing generated array for a baseline method."""
    return root / "model" / method / "output" / dataset / f"{dataset}.npy"


def meta7_reference(meta7_run: Path, dataset: str, model: str) -> Path:
    candidates = (
        meta7_run / "meta7" / dataset / model / "cond_opt_gen.npy",
        meta7_run / dataset / model / "cond_opt_gen.npy",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def validate_generated(source: Path, train: np.ndarray, n_gen: int,
                       dataset: str) -> np.ndarray:
    if not source.exists():
        raise FileNotFoundError(f"missing generated data: {source}")
    generated = np.load(source, allow_pickle=False)
    if generated.ndim != 3:
        raise ValueError(f"generated data must be 3-D, got {generated.shape}")
    if generated.shape[1:] != train.shape[1:]:
        raise ValueError(
            f"channel/length mismatch: generated={generated.shape}, "
            f"real={train.shape}"
        )
    if len(generated) < n_gen:
        raise ValueError(
            f"insufficient generated samples: available={len(generated)}, "
            f"required={n_gen}"
        )
    if not np.isfinite(generated).all():
        raise ValueError("generated data contains NaN or Inf")
    if dataset == "FD001":
        if generated.shape[1:] != (33, 15):
            raise ValueError(
                "FD001 generated data must be [N,33,15] with layout "
                "[14 sensors, raw RUL]; got " + str(generated.shape))
        if float(np.std(generated[:, :, 14])) <= 1e-8:
            raise ValueError("FD001 generated raw-RUL channel 14 is constant")
    return generated[:n_gen].astype(np.float32, copy=False)


def fixed_initial_state(model_name: str, dataset: str):
    """Return the Meta7 inner-loop start for models that require exact reuse."""
    if model_name != "MICN":
        return None
    path = (
        ROOT / "artifacts" / "forecasters" / "validated" / dataset /
        "base" / "rand_init_MICN.pth"
    )
    states = torch.load(path, map_location="cpu")
    if not isinstance(states, list) or len(states) != 1:
        raise ValueError(f"expected one MICN state in {path}")
    state = {name: value.clone() for name, value in states[0].items()}
    regression = state["regression.weight"]
    regression.fill_(1.0 / regression.shape[1])
    return state


def save_rows(rows: list[dict], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output / "results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--split-method", choices=SPLIT_METHODS,
                        default=DEFAULT_SPLIT_METHOD)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), choices=MODELS)
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS), choices=DEFAULT_METHODS)
    parser.add_argument("--meta7-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--include-real-only", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    return parser.parse_args()


def main() -> int:
    cli = parse_args()
    output = cli.output.resolve()
    existing_path = output / "results.json"
    rows = json.loads(existing_path.read_text(encoding="utf-8")) if existing_path.exists() else []
    if cli.retry_failed:
        retry_keys = {
            (model_name, method, cli.split_method)
            for model_name in cli.models
            for method in cli.methods
        }
        if cli.include_real_only:
            retry_keys.update(
                (model_name, "RealOnly", cli.split_method)
                for model_name in cli.models)
        # A retry replaces the previous FAILED/SKIPPED record for the same
        # pair.  Keep successful records and unrelated rows untouched so the
        # canonical results file always has at most one row per combination.
        rows = [
            row for row in rows
            if (row.get("downstream_model"), row.get("generation_method"),
                row.get("split_method"))
            not in retry_keys or row.get("status") == "OK"
        ]
    completed = {
        (row["downstream_model"], row["generation_method"],
         row.get("split_method"))
        for row in rows
        if row.get("status") == "OK" or not cli.retry_failed
    }
    device = torch.device(cli.device if torch.cuda.is_available() else "cpu")
    feature_mode = getattr(build_ctd_config(cli.dataset), "feature_mode", "MS")
    train, _, test, _ = real_data_loading(
        cli.dataset, feature_mode, split_method=cli.split_method)

    sampler = MetaCondOptSampler.__new__(MetaCondOptSampler)
    sampler.dataset_name = cli.dataset
    sampler.device = device

    for model_name in cli.models:
        reference = meta7_reference(cli.meta7_run.resolve(), cli.dataset, model_name)
        try:
            reference_data = np.load(reference, allow_pickle=False)
            if reference_data.ndim != 3 or reference_data.shape[1:] != train.shape[1:]:
                raise ValueError(
                    f"Meta7 reference mismatch: reference={reference_data.shape}, "
                    f"real={train.shape}"
                )
            n_gen = len(reference_data)
        except Exception as exc:
            for method in cli.methods:
                key = (model_name, method, cli.split_method)
                if key in completed:
                    continue
                rows.append({
                    "dataset": cli.dataset, "split_method": cli.split_method,
                    "downstream_model": model_name,
                    "generation_method": method, "seed": cli.seed,
                    "status": "SKIPPED", "n_real": len(train), "n_gen": "",
                    "reference_file": str(reference), "error": str(exc),
                    "finished_at": datetime.now().isoformat(timespec="seconds"),
                })
            save_rows(rows, output)
            continue

        cfg = sampler._load_config(model_name)
        model_args = sampler._build_args(cfg, model_name)
        # Keep model initialization/training aligned with the requested formal
        # experiment seed rather than a historical seed embedded in a config.
        model_args.seed = cli.seed
        # Formal comparisons cap every downstream training run at 200 epochs,
        # including DLinear/RLinear configs that historically requested 500.
        model_args.epochs = min(int(model_args.epochs), cli.max_epochs)
        model_args.use_gpu = device.type == "cuda"
        initial_state = fixed_initial_state(model_name, cli.dataset)
        methods = list(cli.methods)
        if cli.include_real_only:
            methods.insert(0, "RealOnly")

        for method in methods:
            key = (model_name, method, cli.split_method)
            if key in completed:
                continue
            if method == "RealOnly":
                source = None
            elif method == "Meta7":
                source = reference
            else:
                source = generator_path(ROOT, method, cli.dataset)
            base = {
                "dataset": cli.dataset, "split_method": cli.split_method,
                "downstream_model": model_name,
                "generation_method": method, "seed": cli.seed,
                "n_real": len(train), "n_gen": 0 if method == "RealOnly" else n_gen,
                "seq_len": model_args.seq_len, "pred_len": model_args.pred_len,
                "generated_file": "" if source is None else str(source),
                "reference_file": str(reference),
            }
            if cli.dataset == "FD001":
                base.update({
                    "input_channels": 14,
                    "target_name": "raw_RUL",
                    "target_index": 14,
                    "historical_rul_as_input": False,
                })
            try:
                if source is None:
                    train_input = train
                else:
                    generated = validate_generated(
                        source, train, n_gen, cli.dataset)
                    train_input = np.concatenate([train, generated], axis=0)
                set_seed(cli.seed)
                downstream = _build_model_standalone(model_args, model_name, device)
                # FD001 joint samples remain 15-channel generated records, but
                # engine.py splits them into 14 sensor inputs and one raw-RUL
                # target before every downstream train/evaluation step.
                downstream._meta7_dataset_name = cli.dataset
                if initial_state is not None:
                    downstream.load_state_dict(initial_state, strict=True)
                loss = _train_one_model(
                    downstream, train_input, model_args.seq_len,
                    model_args.pred_len, device, nn.MSELoss(), model_args,
                )
                mae, rmse, mape, horizons = _evaluate_model(
                    downstream, test, model_args.seq_len, model_args.pred_len,
                    device, model_args, cli.dataset,
                )
                checkpoint_dir = output / "models" / model_name
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                checkpoint = checkpoint_dir / f"{method}.pth"
                torch.save(downstream.state_dict(), checkpoint)
                horizon_dir = output / "horizons" / model_name
                horizon_dir.mkdir(parents=True, exist_ok=True)
                (horizon_dir / f"{method}.json").write_text(
                    json.dumps(horizons, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                rows.append({
                    **base, "status": "OK", "train_loss": float(loss),
                    "test_mae": float(mae), "test_rmse": float(rmse),
                    "test_mape": float(mape), "model_file": str(checkpoint),
                    "error": "", "finished_at": datetime.now().isoformat(timespec="seconds"),
                })
            except Exception as exc:
                rows.append({
                    **base, "status": "FAILED", "error": f"{type(exc).__name__}: {exc}",
                    "finished_at": datetime.now().isoformat(timespec="seconds"),
                })
                (output / "errors.log").parent.mkdir(parents=True, exist_ok=True)
                with (output / "errors.log").open("a", encoding="utf-8") as stream:
                    stream.write(f"\n[{datetime.now().isoformat()}] {cli.dataset}/{model_name}/{method}\n")
                    stream.write(traceback.format_exc())
            finally:
                save_rows(rows, output)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
