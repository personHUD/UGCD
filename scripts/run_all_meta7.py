"""Run the complete five-dataset Meta7 sweep with restart support.

Edit only the CONFIGURATION section below, then run:

    python scripts/run_all_meta7.py

Every dataset/model pair is launched in its own process.  A failed process is
recorded and the sweep continues.  Re-running this file skips successful jobs
and retries failed or interrupted jobs by default.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


# ============================ CONFIGURATION ============================
# These are the parameters normally worth changing between formal runs.

DATASETS = (
    "etth1",
    "etth2",
    "AirQuality(bj)",
    "AirQuality(Italian)",
    "FD001",
)

MODELS = (
    "DLinear",
    "Informer",
    "LSTM",
    "MICN",
    "PatchTST",
    "RLinear",
    "TimesNet",
    "TSMixer",
)

OUTPUT_DIR = ROOT / "outputs" / "runs" / "meta7_all_datasets"
DEVICE = "cuda:0"
SEED = 3407

OUTER_EPOCHS = 200
OUTER_EARLY_STOP = True
INNER_EPOCHS = 1000
INNER_DIFF_STEPS = 10       # Keep graphs for the final 10 mini-batch steps.
INNER_BATCH_SIZE = 32
NUM_GEN = 1.0               # Generate 1x the generation-training subset.

SPLIT_METHOD = "train_only_g"
META_INNER_REAL_SOURCE = "train"
INLINE_EVALUATION = True    # Built-in RealOnly vs Meta7 evaluation only.

SKIP_SUCCESSFUL = True      # Resume: do not repeat completed jobs.
RETRY_FAILED = True         # Resume: retry jobs that previously failed.
DRY_RUN = False             # Print/record commands without starting training.

# ========================== END CONFIGURATION ==========================


STATUS_VERSION = 1
TERMINAL_STATES = {"completed", "failed", "dry-run", "skipped"}


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def dataset_slug(dataset: str) -> str:
    return dataset.replace("(", "_").replace(")", "").replace(" ", "_")


def job_key(dataset: str, model: str) -> str:
    return f"{dataset}::{model}"


def load_status(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": STATUS_VERSION, "jobs": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read status file {path}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("jobs"), dict):
        raise RuntimeError(f"Invalid status file format: {path}")
    return payload


def save_status(path: Path, status: dict[str, Any]) -> None:
    """Atomically save progress so a restart cannot leave partial JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    status["updated_at"] = now()
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def build_command(dataset: str, model: str, output: Path) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "run.py"),
        "--dataset", dataset,
        "--models", model,
        "--stage", "meta",
        "--output", str(output),
        "--device", DEVICE,
        "--outer-epochs", str(OUTER_EPOCHS),
        "--inner-epochs", str(INNER_EPOCHS),
        "--inner-diff-steps", str(INNER_DIFF_STEPS),
        "--inner-batch-size", str(INNER_BATCH_SIZE),
        "--num-gen", str(NUM_GEN),
        "--split-method", SPLIT_METHOD,
        "--meta-inner-real-source", META_INNER_REAL_SOURCE,
        "--seed", str(SEED),
        "--outer-early-stop" if OUTER_EARLY_STOP else "--no-outer-early-stop",
        "--inline-evaluation" if INLINE_EVALUATION else "--no-inline-evaluation",
    ]
    return command


def should_run(previous: dict[str, Any] | None) -> tuple[bool, str]:
    if not previous:
        return True, "new"
    state = previous.get("state")
    if state == "completed" and SKIP_SUCCESSFUL:
        return False, "already completed"
    if state == "failed" and not RETRY_FAILED:
        return False, "failed previously and RETRY_FAILED is false"
    # A stale "running" record means the earlier launcher was interrupted.
    return True, f"retry previous state: {state}"


def validate_configuration() -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from meta7.registry import DATASETS as SUPPORTED_DATASETS
    from meta7.registry import MODELS as SUPPORTED_MODELS

    unknown_datasets = sorted(set(DATASETS) - set(SUPPORTED_DATASETS))
    unknown_models = sorted(set(MODELS) - set(SUPPORTED_MODELS))
    if unknown_datasets or unknown_models:
        raise ValueError(
            f"Unsupported configuration: datasets={unknown_datasets}, models={unknown_models}"
        )
    if INNER_DIFF_STEPS <= 0 or NUM_GEN <= 0 or INNER_BATCH_SIZE <= 0:
        raise ValueError("INNER_DIFF_STEPS, NUM_GEN and INNER_BATCH_SIZE must be positive")


def run_job(command: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(f"\n[{now()}] COMMAND: {subprocess.list2cmdline(command)}\n")
        stream.flush()
        result = subprocess.run(
            command,
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        stream.write(f"[{now()}] EXIT CODE: {result.returncode}\n")
    return result.returncode


def main() -> int:
    validate_configuration()
    output = OUTPUT_DIR.resolve()
    status_path = output / "all_meta7_status.json"
    status = load_status(status_path)
    status.update({
        "version": STATUS_VERSION,
        "output": str(output),
        "datasets": list(DATASETS),
        "models": list(MODELS),
        "parameters": {
            "device": DEVICE,
            "seed": SEED,
            "outer_epochs": OUTER_EPOCHS,
            "outer_early_stop": OUTER_EARLY_STOP,
            "inner_epochs": INNER_EPOCHS,
            "inner_diff_steps": INNER_DIFF_STEPS,
            "inner_batch_size": INNER_BATCH_SIZE,
            "num_gen": NUM_GEN,
            "split_method": SPLIT_METHOD,
            "meta_inner_real_source": META_INNER_REAL_SOURCE,
            "inline_evaluation": INLINE_EVALUATION,
        },
    })
    jobs: dict[str, Any] = status["jobs"]
    failures = 0

    print(f"Meta7 sweep: {len(DATASETS)} datasets x {len(MODELS)} models")
    print(f"Output: {output}")
    for dataset in DATASETS:
        dataset_output = output / "runs" / dataset_slug(dataset)
        for model in MODELS:
            key = job_key(dataset, model)
            previous = jobs.get(key)
            run_this, reason = should_run(previous)
            if not run_this:
                print(f"[SKIP] {dataset} / {model}: {reason}", flush=True)
                continue

            command = build_command(dataset, model, dataset_output)
            log_path = output / "logs" / dataset_slug(dataset) / f"{model}.log"
            attempt = int(previous.get("attempt", 0)) + 1 if previous else 1
            record = {
                "dataset": dataset,
                "model": model,
                "state": "dry-run" if DRY_RUN else "running",
                "attempt": attempt,
                "started_at": now(),
                "finished_at": None,
                "exit_code": None,
                "log": str(log_path),
                "output": str(dataset_output / "meta7" / dataset / model),
                "command": command,
            }
            jobs[key] = record
            save_status(status_path, status)
            print(f"[{'DRY-RUN' if DRY_RUN else 'RUN'}] {dataset} / {model}", flush=True)
            if not DRY_RUN:
                print(f"  log: {log_path}", flush=True)

            if DRY_RUN:
                print("  " + subprocess.list2cmdline(command), flush=True)
                record["finished_at"] = now()
                save_status(status_path, status)
                continue

            exit_code = run_job(command, log_path)
            record.update(
                state="completed" if exit_code == 0 else "failed",
                exit_code=exit_code,
                finished_at=now(),
            )
            save_status(status_path, status)
            if exit_code:
                failures += 1
                print(
                    f"[FAILED] {dataset} / {model} (exit={exit_code}); continuing",
                    flush=True,
                )
            else:
                print(f"[DONE] {dataset} / {model}", flush=True)

    counts = {
        state: sum(1 for job in jobs.values() if job.get("state") == state)
        for state in TERMINAL_STATES | {"running"}
    }
    print(f"Finished. Status counts: {counts}")
    print(f"Status file: {status_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
