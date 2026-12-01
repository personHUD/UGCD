from pathlib import Path

from meta7.registry import DATASETS, MODELS
from meta7.runtime.paths import ProjectPaths


def test_project_is_self_contained():
    paths = ProjectPaths.discover()
    assert paths.root.name == "Meta7Standalone"
    for name in ("TSlib", "model", "configs", "data", "dataProcess"):
        assert (paths.root / name).exists()


def test_supported_configs_exist():
    root = ProjectPaths.discover().root
    for dataset in DATASETS:
        for model in MODELS:
            assert (root / "configs" / dataset / f"{model}.conf").exists()


def test_patchtst_stability_fix_is_integrated():
    source = (ProjectPaths.discover().root / "TSlib" / "models" / "PatchTST.py").read_text(encoding="utf-8")
    assert "+ 1e-5).detach()" in source
