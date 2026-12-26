"""
A baseline measured on a holdout is an estimate, not a constant.

These tests pin down the fix for the synthetic June false alarm: a 3 000-row
batch compared with a baseline scored on 1 800 held-out rows was reported as
a confirmed drop (0.619 against 0.653) while the model's true AUC that month,
measured on 200 000 rows, was 0.665.
"""

import numpy as np
import pandas as pd
import pytest

from valorian import Baseline, ModelMonitor, measure_baseline, score
from valorian.performance import PerformanceDrift, cohort_performance, compare_performance


def _batch(n, signal=1.0, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(signal * 0.8 * x - 1.0)))).astype(int)
    p = 1 / (1 + np.exp(-(0.8 * x - 1.0)))
    return y, p


def _june(**baseline_ci):
    # The published June figures (docs/data/evidence.json).
    return PerformanceDrift(
        metric="roc_auc", baseline=0.6526, current=0.6196, delta=-0.033,
        relative_change=-0.0506, degraded=True, threshold=0.05, n=3_000,
        ci_low=0.5931, ci_high=0.6480, **baseline_ci,
    )


def test_june_is_confirmed_only_when_the_baseline_is_treated_as_exact():
    assert _june().confirmed is True
    assert _june(baseline_ci_low=0.6225, baseline_ci_high=0.6796).confirmed is False


def test_measure_baseline_matches_score_and_brackets_it():
    y, p = _batch(2_000)
    b = measure_baseline(y, p)
    assert b.score == pytest.approx(score(y, p))
    assert b.ci_low < b.score < b.ci_high
    assert b.n == 2_000
    assert float(b) == b.score


def test_measure_baseline_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        measure_baseline([0, 1, 0], [0.1, 0.9])


def test_a_real_drop_is_still_confirmed_with_a_noisy_baseline():
    y_ref, p_ref = _batch(1_800, seed=1)
    y_now, p_now = _batch(3_000, signal=0.1, seed=2)  # the signal is nearly gone
    result = compare_performance(measure_baseline(y_ref, p_ref), y_now, p_now)
    assert result.degraded
    assert result.confirmed is True
    assert result.baseline_ci_low is not None


def test_a_float_baseline_keeps_the_old_behaviour():
    y_ref, p_ref = _batch(1_800, seed=1)
    y_now, p_now = _batch(3_000, signal=0.1, seed=2)
    result = compare_performance(score(y_ref, p_ref), y_now, p_now)
    assert result.baseline_ci_low is None
    assert result.confirmed is True


def test_false_confirmations_fall_to_the_nominal_rate():
    # No real change: baseline and batch are two equally noisy readings of the
    # same true AUC. threshold is effectively zero, so `confirmed` alone
    # decides. Treating the baseline as exact confirms about 8% of these
    # non-events; counting its noise brings that to the one-sided 2.5%.
    rng = np.random.default_rng(0)
    se, z, reps = 0.02, 1.959964, 20_000
    exact = noisy = 0
    for base, now in zip(rng.normal(0.70, se, reps), rng.normal(0.70, se, reps)):
        if now >= base:
            continue  # not a drop, nothing to confirm
        kw = dict(
            metric="roc_auc", baseline=base, current=now, delta=now - base,
            relative_change=(now - base) / base, degraded=True, threshold=0.0,
            ci_low=now - z * se, ci_high=now + z * se,
        )
        exact += PerformanceDrift(**kw).confirmed
        noisy += PerformanceDrift(
            **kw, baseline_ci_low=base - z * se, baseline_ci_high=base + z * se
        ).confirmed
    assert 0.07 < exact / reps < 0.10
    assert 0.015 < noisy / reps < 0.035


def test_monitor_accepts_a_baseline_and_reports_it_as_a_number():
    y_ref, p_ref = _batch(1_800, seed=1)
    y_now, p_now = _batch(3_000, seed=2)
    reference = pd.DataFrame({"x": np.random.default_rng(0).normal(size=500)})
    monitor = ModelMonitor(
        model_name="m", reference=reference,
        baseline_score=measure_baseline(y_ref, p_ref), db_path=None,
    )
    report = monitor.check(reference, y_true=y_now, y_pred_proba=p_now)
    assert isinstance(report.performance["baseline"], float)
    assert report.performance["baseline_ci_low"] is not None


def test_cohorts_count_each_baselines_noise():
    y_a, p_a = _batch(600, seed=10)
    y_b, p_b = _batch(600, seed=11)
    y = np.concatenate([y_a, y_b])
    p = np.concatenate([p_a, p_b])
    cohorts = ["a"] * 600 + ["b"] * 600
    measured = {
        "a": measure_baseline(*_batch(300, seed=20)),
        "b": measure_baseline(*_batch(300, seed=21)),
    }
    as_floats = {k: v.score for k, v in measured.items()}
    with_noise = cohort_performance(y, p, cohorts, baselines=measured, threshold=0.0)
    exact = cohort_performance(y, p, cohorts, baselines=as_floats, threshold=0.0)
    # Counting the baseline's noise can only make confirmation harder.
    for c in ("a", "b"):
        left = with_noise.set_index("cohort").at[c, "confirmed"]
        right = exact.set_index("cohort").at[c, "confirmed"]
        assert not (left is True and right is not True)
    assert list(with_noise["baseline"]) == pytest.approx(list(as_floats.values()))
