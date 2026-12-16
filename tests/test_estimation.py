"""
Label-free performance estimation.

The estimator makes one claim: if the relationship between inputs and outcome
is unchanged, realised performance lands inside the estimated range. These
tests check that claim from both sides. Under covariate shift alone it must
hold (no false alarms); under concept drift it must break (the realised check
fires).
"""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from valorian import PerformanceEstimator
from valorian.estimation import _platt


def world(n, rng, shift=0.0, coef=1.5):
    """One feature, logistic truth. `shift` moves inputs, `coef` the relationship."""
    x = rng.normal(shift, 1.0, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-coef * x))).astype(int)
    return x, y


def model(x):
    """The model learned the reference truth exactly: calibrated by design."""
    return 1 / (1 + np.exp(-1.5 * x))


@pytest.fixture
def fitted():
    rng = np.random.default_rng(0)
    x, y = world(8_000, rng)
    return PerformanceEstimator(n_simulations=80).fit(y, model(x))


def test_estimate_matches_baseline_on_reference_distribution(fitted):
    rng = np.random.default_rng(1)
    x, y = world(8_000, rng)
    e = fitted.estimate(model(x))
    assert e.lower <= roc_auc_score(y, model(x)) <= e.upper
    assert abs(e.estimate - fitted.baseline) < 0.02


def test_needs_no_labels(fitted):
    rng = np.random.default_rng(2)
    x, _ = world(3_000, rng)
    e = fitted.estimate(model(x))  # no y anywhere
    assert 0.5 < e.estimate < 1.0
    assert e.lower < e.estimate < e.upper


def test_covariate_shift_is_explained_not_flagged(fitted):
    # Inputs move toward the decision boundary, so the model gets genuinely
    # worse. The estimate should follow it down without any labels.
    rng = np.random.default_rng(3)
    x, y = world(8_000, rng, shift=0.0)
    x = x * 0.4  # squeeze inputs toward zero: harder cases
    y = (rng.random(len(x)) < model(x)).astype(int)
    e = fitted.estimate(model(x))
    realised = roc_auc_score(y, model(x))
    assert e.estimate < fitted.baseline - 0.05, "estimate should drop with the inputs"
    assert not e.check_realised(realised).outside_range


def test_concept_drift_is_caught_when_labels_land(fitted):
    rng = np.random.default_rng(4)
    x, y = world(8_000, rng, coef=0.4)  # same inputs, weaker relationship
    e = fitted.estimate(model(x))
    check = e.check_realised(roc_auc_score(y, model(x)))
    assert check.outside_range
    assert check.realised < check.lower
    assert "concept drift" in check.verdict


def test_interval_coverage_on_clean_batches(fitted):
    # A 95% range should contain the realised score most of the time on data
    # from the reference world. Loose bound: 20 draws is a smoke test, not a
    # coverage study.
    rng = np.random.default_rng(5)
    inside = 0
    for _ in range(20):
        x, y = world(2_000, rng)
        e = fitted.estimate(model(x))
        inside += not e.check_realised(roc_auc_score(y, model(x))).outside_range
    assert inside >= 16


def test_platt_recovers_known_miscalibration():
    rng = np.random.default_rng(6)
    z = rng.normal(0, 2, 20_000)
    y = (rng.random(len(z)) < 1 / (1 + np.exp(-(0.5 * z - 0.3)))).astype(int)
    a, b = _platt(z, y)
    assert a == pytest.approx(0.5, abs=0.05)
    assert b == pytest.approx(-0.3, abs=0.05)


def test_unfitted_and_bad_inputs_raise():
    est = PerformanceEstimator()
    with pytest.raises(RuntimeError):
        est.estimate([0.2, 0.8])
    with pytest.raises(ValueError):
        est.fit([1, 1, 1], [0.2, 0.5, 0.9])
    with pytest.raises(ValueError):
        est.fit([0, 1], [0.5])
    with pytest.raises(ValueError):
        PerformanceEstimator(calibration="magic").fit([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]).estimate([0.5])
