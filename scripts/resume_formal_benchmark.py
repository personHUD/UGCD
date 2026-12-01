"""Resume the formal eight-model Meta7 benchmark after a machine restart."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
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
JOBS = (
    ("etth1", ("TimesNet", "TSMixer")),
    ("etth2", MODELS),
    ("AirQuality(bj)", MODELS),
    ("AirQuality(Italian)", MODELS),
    ("FD001", MODELS),
)


def run_job(dataset: str, models: tuple[str, ...]) -> dict:
    command = [
        sys.executable,
        str(ROOT / "run.py"),
        "--dataset",
        dataset,
        "--models",
        *models,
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
    started_at = datetime.now().isoformat(timespec="seconds")
    print(f"[{started_at}] starting {dataset}: {', '.join(models)}", flush=True)
    result = subprocess.run(command, cwd=ROOT)
    finished_at = datetime.now().isoformat(timespec="seconds")
    print(f"[{finished_at}] finished {dataset}: exit={result.returncode}", flush=True)
    return {
        "dataset": dataset,
        "models": list(models),
        "started_at": started_at,
        "finished_at": finished_at,
        "exit_code": result.returncode,
    }


def main() -> int:
    records = []
    for dataset, models in JOBS:
        records.append(run_job(dataset, models))
        manifest = ROOT / "outputs" / "runs" / "formal_resume_status.json"
        manifest.write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 1 if any(record["exit_code"] for record in records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
