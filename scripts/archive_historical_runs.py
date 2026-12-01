"""Copy complete historical result runs into the standalone output archive."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
ARCHIVE = ROOT / "outputs" / "archive" / "runs"
RUNS = {
    "legacy_meta6": PARENT / "outputmeta6_try",
    "20260905_etth1_baseline": PARENT / "outputmeta7_fixed_etth1_20260905",
    "20260905_etth1_lstm_patchtst_fix": PARENT / "outputmeta7_fix_patchTSTandLSTM",
    "20260906_etth2_informer_patchtst": PARENT / "outputmeta7_etth2_informer_patchtst_20260906",
    "20260906_italian_fd001": PARENT / "outputmeta7_full_italian_fd001_20260906",
    "20260907_beijing": PARENT / "outputmeta7_unified_beijing_20260907",
}
INCLUDED = {".npy", ".pth", ".xlsx", ".csv", ".json", ".jsonl", ".png", ".log", ".conf", ".md", ".txt"}
EXCLUDED_PARTS = {"source_snapshot", "__pycache__", "node_modules"}

def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()

def main() -> None:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    records, runs = [], []
    for archive_name, source_root in RUNS.items():
        if not source_root.exists():
            runs.append({"archive_name": archive_name, "source_root": str(source_root), "status": "missing"})
            continue
        target_root = ARCHIVE / archive_name
        copied_count = copied_bytes = 0
        for source in source_root.rglob("*"):
            if (not source.is_file() or source.suffix.lower() not in INCLUDED
                    or any(part in EXCLUDED_PARTS for part in source.relative_to(source_root).parts)):
                continue
            relative = source.relative_to(source_root)
            target = target_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            source_hash = digest(source)
            if not target.exists() or target.stat().st_size != source.stat().st_size or digest(target) != source_hash:
                shutil.copy2(source, target)
            copied_count += 1
            copied_bytes += source.stat().st_size
            records.append({"run": archive_name, "relative_path": relative.as_posix(),
                            "kind": source.suffix.lower().lstrip("."), "bytes": source.stat().st_size,
                            "sha256": source_hash, "source": str(source),
                            "archived": str(target.relative_to(ROOT))})
        runs.append({"archive_name": archive_name, "source_root": str(source_root),
                     "status": "copied", "files": copied_count, "bytes": copied_bytes})
    manifest = {"schema_version": 1, "generated_at": datetime.now().isoformat(timespec="seconds"),
                "included_extensions": sorted(INCLUDED), "runs": runs, "files": records}
    base = ARCHIVE.parent
    (base / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    with (base / "manifest.ndjson").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"runs": len(runs), "files": len(records), "bytes": sum(r["bytes"] for r in records),
                      "archive": str(base)}, ensure_ascii=False))

if __name__ == "__main__":
    main()
