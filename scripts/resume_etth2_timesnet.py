"""Resume ETTh2 TimesNet Meta7 and its four downstream comparisons."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/runs/formal_last10_seed3407_etth2_20261009"
META_OUTPUT = RUN / "meta7_runs/etth2"
COMPARE_OUTPUT = RUN / "comparisons/etth2"
LOG = RUN / "logs/etth2_timesnet_retry.log"
STATE = RUN / "benchmark_status.json"
METHODS = ("Diffusion-TS", "TimeGAN", "TimeVAE")


def execute(cmd: list[str], phase: str, **labels: str) -> int:
    started = datetime.now().isoformat(timespec="seconds")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write("\n[COMMAND] " + subprocess.list2cmdline(cmd) + "\n")
        stream.flush()
        result = subprocess.run(
            cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT
        )
    records = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else []
    records.append({
        "phase": phase,
        "dataset": "etth2",
        **labels,
        "command": cmd,
        "started_at": started,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "exit_code": result.returncode,
        "status": "OK" if result.returncode == 0 else "FAILED",
    })
    STATE.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return result.returncode


def main() -> int:
    meta_cmd = [
        sys.executable, str(ROOT / "run.py"),
        "--dataset", "etth2", "--models", "TimesNet", "--stage", "meta",
        "--output", str(META_OUTPUT), "--device", "cuda:0",
        "--outer-epochs", "200", "--outer-early-stop",
        "--inner-epochs", "1000", "--inner-diff-steps", "10",
        "--inner-batch-size", "32", "--seed", "3407",
    ]
    if execute(meta_cmd, "meta7_retry", model="TimesNet") != 0:
        return 1

    failures = 0
    for method in METHODS:
        cmd = [
            sys.executable, str(ROOT / "scripts/evaluate_all_generators.py"),
            "--dataset", "etth2", "--models", "TimesNet",
            "--methods", method, "--meta7-run", str(META_OUTPUT),
            "--output", str(COMPARE_OUTPUT), "--device", "cuda:0",
            "--seed", "3407", "--retry-failed",
        ]
        if execute(
            cmd, "comparison_retry", model="TimesNet", method=method
        ) != 0:
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
