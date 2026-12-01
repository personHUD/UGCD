"""Run the formal Meta7 sweep and downstream generator comparisons sequentially."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("etth1", "etth2", "FD001", "AirQuality(Italian)", "AirQuality(bj)")
MODELS = ("DLinear", "Informer", "LSTM", "MICN", "PatchTST", "RLinear", "TimesNet", "TSMixer")
METHODS = ("Meta7", "Diffusion-TS", "TimeGAN", "TimeVAE")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    parser.add_argument("--split-method", choices=("train_only_g", "legacy"),
                        default="train_only_g")
    parser.add_argument("--meta-inner-real-source", choices=("train", "train_g"),
                        default="train")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--num-gen", type=float, default=1.0)
    parser.add_argument("--skip-meta7", action="store_true")
    parser.add_argument("--skip-comparisons", action="store_true")
    parser.add_argument(
        "--retrain-components", action="store_true",
        help="Run VAE and CTD training before Meta7 for every dataset",
    )
    return parser.parse_args()


def run(cmd: list[str], log: Path) -> dict:
    log.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now().isoformat(timespec="seconds")
    with log.open("a", encoding="utf-8") as stream:
        stream.write("\n[COMMAND] " + subprocess.list2cmdline(cmd) + "\n")
        result = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    return {"command": cmd, "started_at": started,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "exit_code": result.returncode,
            "status": "OK" if result.returncode == 0 else "FAILED"}


def main() -> int:
    cli = parse_args()
    output = cli.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "benchmark_status.json"
    records = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else []

    for dataset in cli.datasets:
        dataset_slug = dataset.replace("(", "_").replace(")", "").replace(" ", "_")
        meta_output = output / "meta7_runs" / dataset_slug
        if not cli.skip_meta7:
            cmd = [
                sys.executable, str(ROOT / "run.py"), "--dataset", dataset,
                "--models", *MODELS,
                "--stage", "all" if cli.retrain_components else "meta",
                "--output", str(meta_output),
                "--device", cli.device, "--outer-epochs", "200",
                "--outer-early-stop", "--inner-epochs", "1000",
                "--inner-diff-steps", "10", "--inner-batch-size", "32",
                "--num-gen", str(cli.num_gen),
                "--split-method", cli.split_method,
                "--meta-inner-real-source", cli.meta_inner_real_source,
                "--no-inline-evaluation",
                "--seed", str(cli.seed),
            ]
            records.append({"phase": "meta7", "dataset": dataset,
                            **run(cmd, output / "logs" / f"{dataset_slug}_meta7.log")})
            state_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

        if not cli.skip_comparisons:
            # Run every model/method pair in its own process.  A native CUDA or
            # Windows access-violation crash cannot be caught by Python, so
            # process isolation is required for reliable "record and skip"
            # behavior.  The evaluator reads results.json and skips pairs that
            # have already completed successfully.
            for model in MODELS:
                # Train and persist the real-data-only control exactly once for
                # this downstream model. The normal method loop below sees the
                # completed Meta7 row and skips it, keeping resume idempotent.
                baseline_cmd = [
                    sys.executable,
                    str(ROOT / "scripts" / "evaluate_all_generators.py"),
                    "--dataset", dataset, "--models", model,
                    "--methods", "Meta7", "--include-real-only",
                    "--meta7-run", str(meta_output),
                    "--output", str(output / "comparisons" / dataset_slug),
                    "--device", cli.device, "--seed", str(cli.seed),
                    "--split-method", cli.split_method,
                ]
                records.append({
                    "phase": "comparison", "dataset": dataset,
                    "model": model, "method": "RealOnly+Meta7",
                    **run(baseline_cmd, output / "logs" / f"{dataset_slug}_comparisons.log"),
                })
                state_path.write_text(
                    json.dumps(records, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                for method in METHODS:
                    cmd = [
                        sys.executable,
                        str(ROOT / "scripts" / "evaluate_all_generators.py"),
                        "--dataset", dataset, "--models", model,
                        "--methods", method, "--meta7-run", str(meta_output),
                        "--output", str(output / "comparisons" / dataset_slug),
                        "--device", cli.device, "--seed", str(cli.seed),
                        "--split-method", cli.split_method,
                    ]
                    records.append({
                        "phase": "comparison", "dataset": dataset,
                        "model": model, "method": method,
                        **run(cmd, output / "logs" / f"{dataset_slug}_comparisons.log"),
                    })
                    state_path.write_text(
                        json.dumps(records, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
