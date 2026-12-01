import hashlib
import json
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def describe(path: Path) -> dict:
    stat = path.stat()
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "size": stat.st_size,
        "sha256": digest(path),
    }


def main() -> None:
    asset_roots = [ROOT / "artifacts", ROOT / "model" / "CTD_Mamba_Diff" / "output",
                   ROOT / "model" / "CTD_Mamba_Diff" / "lib" / "VAE" / "checkpoints"]
    assets = [describe(path) for base in asset_roots if base.exists()
              for path in base.rglob("*") if path.is_file() and path.suffix.lower() in {".pth", ".npy"}]
    experiments = []
    for state in ("validated", "partial", "failed"):
        base = ROOT / "experiments" / state
        for directory in sorted(path for path in base.iterdir() if path.is_dir()):
            files = [path for path in directory.rglob("*") if path.is_file()]
            experiments.append({
                "id": directory.name,
                "state": state,
                "path": directory.relative_to(ROOT).as_posix(),
                "files": len(files),
                "bytes": sum(path.stat().st_size for path in files),
            })
    payload = {"generated_at": datetime.now().isoformat(), "assets": assets, "experiments": experiments}
    (ROOT / "artifacts" / "MANIFEST.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
