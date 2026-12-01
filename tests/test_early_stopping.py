import pytest

from meta7.early_stopping import ScaleAwareEarlyStopping


def _decisions(losses, scale=1.0):
    stopper = ScaleAwareEarlyStopping(patience=2, relative_delta=0.01)
    return [stopper.update(loss * scale) for loss in losses]


def test_decisions_are_invariant_to_loss_scale():
    losses = [100.0, 99.5, 98.0, 97.5, 97.4]
    expected = [(x.improved, x.should_stop, x.wait) for x in _decisions(losses)]
    for scale in (1e-6, 1e6):
        actual = [(x.improved, x.should_stop, x.wait)
                  for x in _decisions(losses, scale)]
        assert actual == expected


def test_patience_counts_insufficient_relative_improvements():
    stopper = ScaleAwareEarlyStopping(patience=2, relative_delta=0.01)
    assert stopper.update(100.0).improved
    assert not stopper.update(99.5).improved
    final = stopper.update(99.1)
    assert final.should_stop
    assert final.best == 100.0
    assert final.required_improvement == pytest.approx(1.0)


def test_absolute_delta_can_floor_relative_threshold():
    stopper = ScaleAwareEarlyStopping(patience=1, relative_delta=0.01,
                                      absolute_delta=0.1)
    stopper.update(0.5)
    update = stopper.update(0.45)
    assert not update.improved
    assert update.should_stop
    assert update.required_improvement == pytest.approx(0.1)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_values_count_as_no_improvement(value):
    stopper = ScaleAwareEarlyStopping(patience=1)
    stopper.update(1.0)
    assert stopper.update(value).should_stop
