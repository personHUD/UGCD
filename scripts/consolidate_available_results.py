"""Consolidate available downstream result records and copy their source tables."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
REFERENCE = PARENT / "outputs" / "merged_generator_results_20260907" / "merged.json"
OUTPUT = ROOT / "outputs" / "consolidated" / "current_results_20260914"


def scalar(value):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def normalize_method(value: str) -> str:
    return "Ours" if value == "Meta7" or value.startswith("Meta7_") else value


def key(row: dict) -> tuple[str, str, str]:
    return row["dataset"], row["downstream_model"], row["generation_method"]


def standard_rows(path: Path, source_group: str, version: str) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for raw in csv.DictReader(stream):
            rows.append({
                "dataset": raw["dataset"],
                "downstream_model": raw["downstream_model"],
                "generation_method": normalize_method(raw["generation_method"]),
                "status": raw.get("status", "OK"),
                "seed": scalar(raw.get("seed")),
                "n_real": scalar(raw.get("n_real")),
                "n_gen": scalar(raw.get("n_gen")),
                "seq_len": scalar(raw.get("seq_len")),
                "pred_len": scalar(raw.get("pred_len")),
                "train_loss": scalar(raw.get("train_loss")),
                "test_mae": scalar(raw.get("test_mae")),
                "test_rmse": scalar(raw.get("test_rmse")),
                "test_mape": scalar(raw.get("test_mape")),
                "error": raw.get("error", ""),
                "algorithm_version": version,
                "source_group": source_group,
                "source_file": str(path),
            })
    return rows


def ab_rows(path: Path, dataset: str, source_group: str) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        raw = next(csv.DictReader(stream))
    common = {
        "dataset": dataset, "downstream_model": raw["model"], "status": "OK",
        "seed": 3407.0, "n_real": 214.0, "n_gen": None,
        "seq_len": 96.0, "pred_len": 12.0, "train_loss": None, "error": "",
        "algorithm_version": "Meta7 current rerun", "source_group": source_group,
        "source_file": str(path),
    }
    real = dict(common, generation_method="RealOnly", n_gen=0.0,
                test_mae=scalar(raw["mae_A"]), test_rmse=scalar(raw["rmse_A"]),
                test_mape=scalar(raw["mape_A"]))
    ours = dict(common, generation_method="Ours", n_gen=81.0,
                test_mae=scalar(raw["mae_B"]), test_rmse=scalar(raw["rmse_B"]),
                test_mape=scalar(raw["mape_B"]))
    return [real, ours]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    merged = {key(row): row for row in reference["rows"]}
    history = list(reference["history"])

    current_sources = [
        (ROOT / "outputs" / "runs" / "italian_informer_timesnet_tsmixer_20260914_run4" /
         "AirQuality(Italian)" / "comparison" / "Informer" / "results.csv",
         "standalone_italian_informer_20260914", "comparison rerun"),
        (PARENT / "outputmeta7_unified_beijing_20260907" /
         "comparison_current_LSTM_epoch50" / "result.csv",
         "beijing_lstm_epoch50_20260908", "Meta7 partial epoch 50"),
        (PARENT / "outputmeta7_unified_beijing_20260907" /
         "comparison_PatchTST_epoch200" / "results.csv",
         "beijing_patchtst_epoch200_20260909", "comparison rerun"),
    ]
    extra_source_files = []
    for path, group, version in current_sources:
        if not path.exists():
            continue
        extra_source_files.append(path)
        for row in standard_rows(path, group, version):
            old = merged.get(key(row))
            if old:
                history.append({"dataset": row["dataset"], "downstream_model": row["downstream_model"],
                                "generation_method": row["generation_method"], "action": "overridden",
                                "old_source": old["source_group"], "new_source": group})
            merged[key(row)] = row

    ab_path = (ROOT / "outputs" / "runs" / "italian_informer_timesnet_tsmixer_20260914_run4" /
               "meta7" / "AirQuality(Italian)" / "Informer" / "downstream_eval.csv")
    if ab_path.exists():
        extra_source_files.append(ab_path)
        for row in ab_rows(ab_path, "AirQuality(Italian)", "standalone_italian_informer_20260914"):
            old = merged.get(key(row))
            if old:
                history.append({"dataset": row["dataset"], "downstream_model": row["downstream_model"],
                                "generation_method": row["generation_method"], "action": "overridden",
                                "old_source": old["source_group"], "new_source": row["source_group"]})
            merged[key(row)] = row

    sweep_path = (ROOT / "outputs" / "analyses" /
                  "italian_lstm_generation_epoch_sweep_20260914" / "results.json")
    sweep = json.loads(sweep_path.read_text(encoding="utf-8")) if sweep_path.exists() else []
    if sweep_path.exists():
        extra_source_files.extend([sweep_path, sweep_path.with_suffix(".csv")])

    all_source_paths = [Path(item["path"]) for item in reference["sources"]]
    source_files = []
    for path in all_source_paths:
        if path.is_file():
            source_files.append(path)
        elif path.is_dir():
            source_files.extend(p for p in path.rglob("*.csv")
                                if p.name in {"results.csv", "result.csv", "downstream_eval.csv"})
    source_files.extend(path for path in extra_source_files if path.exists())

    OUTPUT.mkdir(parents=True, exist_ok=True)
    copied = []
    seen = set()
    for source in sorted(set(source_files)):
        digest = sha256(source)
        if digest in seen:
            continue
        seen.add(digest)
        group = source.parts[len(PARENT.parts)] if source.is_relative_to(PARENT) else "external"
        relative = source.relative_to(PARENT / group) if source.is_relative_to(PARENT / group) else Path(source.name)
        target = OUTPUT / "sources" / group / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append({"source_file": str(source), "local_copy": str(target.relative_to(ROOT)),
                       "exists": True, "size": source.stat().st_size, "sha256": digest})

    sources = list(reference["sources"])
    sources.extend([
        {"source_group": "beijing_lstm_epoch50_20260908", "path": str(current_sources[1][0]), "precedence": 5},
        {"source_group": "beijing_patchtst_epoch200_20260909", "path": str(current_sources[2][0]), "precedence": 6},
        {"source_group": "standalone_italian_informer_20260914", "path": str(current_sources[0][0].parent), "precedence": 7},
        {"source_group": "italian_lstm_epoch_sweep_20260914", "path": str(sweep_path), "precedence": None},
    ])
    payload = {"generated_at": datetime.now().isoformat(timespec="seconds"),
               "rows": sorted(merged.values(), key=key), "epoch_sweep": sweep,
               "history": history, "sources": sources, "copied_files": copied}
    (OUTPUT / "consolidated.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUTPUT / "consolidated.ndjson").open("w", encoding="utf-8") as stream:
        for row in payload["rows"]:
            stream.write(json.dumps({"record_type": "result", **row}, ensure_ascii=False) + "\n")
        for row in sweep:
            stream.write(json.dumps({"record_type": "epoch_sweep", **row}, ensure_ascii=False) + "\n")
        for row in copied:
            stream.write(json.dumps({"record_type": "source_file", **row}, ensure_ascii=False) + "\n")
    print(json.dumps({"results": len(payload["rows"]), "epoch_sweep": len(sweep),
                      "copied_sources": len(copied), "output": str(OUTPUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
