from pathlib import Path

import numpy as np
import pytest

from scripts.evaluate_all_generators import generator_path, validate_generated


def test_generator_path_uses_dataset_subdirectory():
    path = generator_path(Path("root"), "Diffusion-TS", "etth1")
    assert path == Path("root/model/Diffusion-TS/output/etth1/etth1.npy")


def test_validate_generated_checks_channels_and_budget(tmp_path):
    source = tmp_path / "generated.npy"
    np.save(source, np.zeros((5, 108, 2), dtype=np.float32))
    train = np.zeros((10, 108, 2), dtype=np.float32)
    assert validate_generated(source, train, 3, "etth2").shape == (3, 108, 2)

    with pytest.raises(ValueError, match="insufficient"):
        validate_generated(source, train, 6, "etth2")

    wrong = tmp_path / "wrong.npy"
    np.save(wrong, np.zeros((5, 108, 1), dtype=np.float32))
    with pytest.raises(ValueError, match="mismatch"):
        validate_generated(wrong, train, 3, "etth2")
