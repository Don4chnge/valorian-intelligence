"""Repeated-value binning, saved reference profiles, and checks on small batches."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from valorian import ReferenceProfile, detect_drift, numeric_drift
from valorian.drift import reference_bin_edges


def rate(flags) -> float:
    return float(np.mean(list(flags)))


def mostly_zero(rng, n, nonzero):
    return np.where(rng.random(n) < nonzero, rng.random(n), 0.0)


# --------------------------------------------------------------------------
# Repeated values
# --------------------------------------------------------------------------

@pytest.mark.parametrize("before,after", [(0.05, 0.95), (0.5, 0.9), (0.95, 0.5)])
def test_a_change_in_a_zero_one_column_is_drift(before, after):
    rng = np.random.default_rng(0)
    d = numeric_drift("flag", rng.binomial(1, before, 5_000), rng.binomial(1, after, 5_000))
    assert d.severity == "significant"


def test_a_change_in_the_share_of_zeros_is_drift():
    rng = np.random.default_rng(0)
    d = numeric_drift("x", mostly_zero(rng, 20_000, 0.05), mostly_zero(rng, 2_000, 0.5))
    assert d.severity == "significant"


@pytest.mark.parametrize("n", [200, 2_000])
@pytest.mark.parametrize("draw", [
    lambda r, n: r.binomial(1, 0.05, n),
    lambda r, n: r.binomial(1, 0.5, n),
    lambda r, n: mostly_zero(r, n, 0.1),
    lambda r, n: r.poisson(1, n),
])
def test_unchanged_repeated_values_stay_quiet(draw, n):
    flags = [numeric_drift("x", draw(r, n), draw(r, n)).drifted
             for r in (np.random.default_rng(s) for s in range(120))]
    assert rate(flags) <= 0.10


def test_continuous_features_are_binned_exactly_as_before():
    x = np.random.default_rng(0).normal(size=3_000)
    plain = np.unique(np.quantile(x, np.linspace(0, 1, 11)))
    np.testing.assert_array_equal(reference_bin_edges(x)[1:-1], plain[1:-1])


@pytest.mark.parametrize("x", [
    [0, 0, 0, 1], [1, 1, 1, 0], [0] * 50 + [1, 2, 3], [5] * 40 + [9] * 40 + [12], [1, 2],
])
def test_every_bin_holds_some_of_the_reference(x):
    x = np.asarray(x, dtype=float)
    counts = np.histogram(x, bins=reference_bin_edges(x))[0]
    assert counts.sum() == x.size and (counts > 0).all() and counts.size >= 2


# --------------------------------------------------------------------------
# Profiles
# --------------------------------------------------------------------------

def frame(rng, n, shift=0.0, p=(0.5, 0.3, 0.15, 0.05)):
    return pd.DataFrame({
        "income": rng.normal(shift, 1, n),
        "unknown": mostly_zero(rng, n, 0.1),
        "kind": rng.choice(list("abcd"), n, p=p),
    })


@pytest.fixture
def profile():
    return ReferenceProfile.from_frame(frame(np.random.default_rng(99), 10_000))


def test_profile_agrees_with_the_full_reference_on_a_large_batch(profile):
    reference = frame(np.random.default_rng(99), 10_000)
    batch = frame(np.random.default_rng(1), 3_000, shift=0.4)
    full = detect_drift(reference, batch).set_index("feature")
    saved = profile.check(batch).drift.set_index("feature")
    for f in full.index:
        assert saved.loc[f, "psi"] == pytest.approx(full.loc[f, "psi"], abs=1e-9)
        assert saved.loc[f, "severity"] == full.loc[f, "severity"]


def test_profile_survives_saving_and_holds_no_rows(profile, tmp_path):
    path = tmp_path / "reference.json"
    profile.save(path)
    batch = frame(np.random.default_rng(2), 60)
    pd.testing.assert_frame_equal(
        ReferenceProfile.load(path).check(batch).drift, profile.check(batch).drift)
    assert path.stat().st_size < 5_000
    data = json.loads(path.read_text())
    data["format"] = 99
    with pytest.raises(ValueError, match="format"):
        ReferenceProfile.from_dict(data)


@pytest.mark.parametrize("n", [30, 45, 100, 500])
def test_unchanged_small_batches_are_rarely_called_unfamiliar(profile, n):
    flags = [profile.check(frame(np.random.default_rng(s), n)).status == "unfamiliar"
             for s in range(200)]
    assert rate(flags) <= 0.10


def test_a_large_shift_is_caught_in_45_rows(profile):
    flags = [profile.check(frame(np.random.default_rng(s), 45, shift=1.2)).status == "unfamiliar"
             for s in range(60)]
    assert rate(flags) >= 0.90


def test_too_few_rows_is_never_called_familiar(profile):
    batch = frame(np.random.default_rng(0), 12)
    assert profile.check(batch).status == "insufficient_evidence"
    assert profile.check(batch.iloc[:0]).status == "insufficient_evidence"
    sparse = frame(np.random.default_rng(0), 100)
    sparse.loc[20:, "income"] = np.nan
    assert profile.check(sparse).status == "insufficient_evidence"


def test_individual_rows_outside_the_reference_are_named_at_any_size(profile):
    batch = pd.DataFrame(
        {"income": [0.0, 40.0, np.nan], "unknown": [0.0, 0.0, 0.0], "kind": ["a", "b", "zzz"]},
        index=[10, 11, 12])
    check = profile.check(batch)
    assert check.unfamiliar_rows.tolist() == [False, True, True]
    assert check.unfamiliar.loc[11, "income"] and check.unfamiliar.loc[12, "kind"]


def test_detectable_psi_is_honest_about_small_batches(profile):
    small = profile.check(frame(np.random.default_rng(0), 40)).detectable_psi
    large = profile.check(frame(np.random.default_rng(0), 5_000)).detectable_psi
    assert small > 0.2 and large == pytest.approx(0.10)


def test_profile_refuses_identifiers_and_bad_input(profile):
    with pytest.raises(ValueError, match="identifier"):
        ReferenceProfile.from_frame(pd.DataFrame({"name": [f"person {i}" for i in range(500)]}))
    with pytest.raises(ValueError, match="missing columns"):
        profile.check(pd.DataFrame({"income": [1.0]}))
    with pytest.raises(ValueError, match="non-empty"):
        ReferenceProfile.from_frame(pd.DataFrame({"x": []}))


def test_a_constant_feature_can_be_profiled():
    p = ReferenceProfile.from_frame(pd.DataFrame({"x": [3.0] * 200}))
    assert p.check(pd.DataFrame({"x": [3.0] * 50})).status == "familiar"
    assert p.check(pd.DataFrame({"x": [4.0] * 50})).status == "unfamiliar"
