import numpy as np
import pytest

from sco.metrics import bootstrap_mean, classification


def rows():
    return [{"pair_id": str(pair), "label": label, "transform": "original", "group_id": str(pair)}
            for pair in range(2) for label in (0, 1)]


def test_pair_metric_penalizes_constant_predictions():
    result = classification(rows(), [1., 1., 1., 1.])
    assert result["accuracy"] == .5
    assert result["pair_accuracy"] == 0
    assert result["false_negative_rate"] == 0
    assert result["false_positive_rate"] == 1


def test_bootstrap_keeps_correlated_group_members_together():
    # Every group has mean .5, so resampling whole groups must have zero width.
    result = bootstrap_mean([0., 1., 0., 1.], ["a", "a", "b", "b"], repetitions=100)
    assert result["ci95"] == [.5, .5]
    assert result["groups"] == 2
    assert np.isfinite(result["mean"])


def test_perfect_pair_predictions():
    result = classification(rows(), [-2., 2., -1., 1.])
    assert result["pair_accuracy"] == pytest.approx(1.)
    assert result["roc_auc"] == pytest.approx(1.)
