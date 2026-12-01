import numpy as np
import pytest

from TSlib.lib.dataloader import (
    _fit_minmax_on_train_and_transform,
    _split_cluster_indices,
    full_real_data_loading,
    real_data_loading,
)


DATASETS = {
    "etth1": {
        "sizes": [271, 378, 73], "feature": "S",
        "expected": (504, 71, 142, 51), "generation_cluster": 2,
    },
    "etth2": {
        "sizes": [341, 334, 47], "feature": "S",
        "expected": (503, 71, 142, 32), "generation_cluster": 2,
    },
    "AirQuality(bj)": {
        "sizes": [255, 474, 728], "feature": "MS",
        "expected": (1018, 144, 288, 178), "generation_cluster": 0,
    },
    "AirQuality(Italian)": {
        "sizes": [115, 116, 90], "feature": "MS",
        "expected": (223, 31, 62, 62), "generation_cluster": 2,
    },
    "FD001": {
        "sizes": [1254, 537], "feature": "MS",
        "expected": (1252, 178, 356, 375), "generation_cluster": 1,
    },
}


@pytest.mark.parametrize("dataset", DATASETS)
def test_train_only_generation_indices_are_inside_train_and_splits_are_disjoint(dataset):
    case = DATASETS[dataset]
    train_idx, val_idx, test_idx, generation_cluster, generation_idx = (
        _split_cluster_indices(case["sizes"], dataset, "train_only_g")
    )

    assert generation_cluster == case["generation_cluster"]
    assert np.array_equal(generation_idx, train_idx[generation_cluster])
    for train, val, test in zip(train_idx, val_idx, test_idx):
        assert set(train).isdisjoint(val)
        assert set(train).isdisjoint(test)
        assert set(val).isdisjoint(test)


@pytest.mark.parametrize("dataset", DATASETS)
def test_target_and_full_loaders_use_the_same_new_split(dataset):
    case = DATASETS[dataset]
    target_parts = real_data_loading(
        dataset, case["feature"], split_method="train_only_g")
    full_parts = full_real_data_loading(dataset, split_method="train_only_g")[:4]

    assert tuple(len(part) for part in target_parts) == case["expected"]
    assert tuple(len(part) for part in full_parts) == case["expected"]


def test_scaler_statistics_ignore_validation_and_test_extremes():
    cluster_a = np.array([[[0.0]], [[1.0]], [[1000.0]]])
    cluster_b = np.array([[[2.0]], [[3.0]], [[-1000.0]]])
    transformed, min_val, max_val = _fit_minmax_on_train_and_transform(
        [cluster_a, cluster_b], [np.array([0, 1]), np.array([0, 1])]
    )

    assert float(np.asarray(min_val).squeeze()) == 0.0
    assert float(np.asarray(max_val).squeeze()) == 3.0
    assert transformed[0][2, 0, 0] > 1.0
    assert transformed[1][2, 0, 0] < 0.0


def test_legacy_protocol_remains_available_for_runtime_rollback():
    train_idx, _, _, generation_cluster, generation_idx = (
        _split_cluster_indices([271, 378, 73], "etth1", "legacy")
    )
    assert [len(indices) for indices in train_idx] == [189, 264, 43]
    assert generation_cluster == 2
    assert len(generation_idx) == 65

    fd_train, _, _, fd_generation_cluster, fd_generation_idx = (
        _split_cluster_indices([1254, 537], "FD001", "legacy")
    )
    assert [len(indices) for indices in fd_train] == [614, 375]
    assert fd_generation_cluster == 0
    assert len(fd_generation_idx) == 614

