"""Run the remaining formal Meta7 dataset batches after the active ETTh1 batch.

This launcher is intentionally small and restart-friendly.  Each dataset is
delegated to the public ``run.py`` entry point, which already isolates models
in separate subprocesses and continues after a model failure.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ACTIVE_ETTH1 = ROOT / "outputs" / "runs" / "20260928_192023_etth1"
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
DATASETS = ("etth2", "AirQuality(bj)", "AirQuality(Italian)", "FD001")
TERMINAL_STATES = {"completed", "failed"}


def etth1_finished() -> bool:
    status_path = ACTIVE_ETTH1 / "status.json"
    if not status_path.exists():
        return False
    try:
        records = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return len(records) == len(MODELS) and all(
        record.get("state") in TERMINAL_STATES for record in records
    )


def main() -> int:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] waiting for {ACTIVE_ETTH1}", flush=True)
    while not etth1_finished():
        time.sleep(60)

    print(f"[{datetime.now().isoformat(timespec='seconds')}] ETTh1 terminal; starting remaining datasets", flush=True)
    failures = []
    for dataset in DATASETS:
        command = [
            sys.executable,
            str(ROOT / "run.py"),
            "--dataset",
            dataset,
            "--models",
            *MODELS,
            "--stage",
            "meta",
            "--device",
            "cuda:0",
            "--outer-epochs",
            "200",
            "--no-outer-early-stop",
            "--inner-epochs",
            "1000",
            "--inner-diff-steps",
            "10",
            "--inner-batch-size",
            "32",
            "--seed",
            "3407",
        ]
        print(f"[{datetime.now().isoformat(timespec='seconds')}] starting {dataset}", flush=True)
        result = subprocess.run(command, cwd=ROOT)
        print(
            f"[{datetime.now().isoformat(timespec='seconds')}] {dataset} exit={result.returncode}",
            flush=True,
        )
        if result.returncode:
            failures.append({"dataset": dataset, "exit_code": result.returncode})

    summary = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "models": list(MODELS),
        "datasets": ["etth1", *DATASETS],
        "failures": failures,
    }
    summary_path = ROOT / "outputs" / "runs" / "meta7_formal_8models_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
