"""
Performance estimation before the labels arrive.

Concept drift detection in performance.py needs ground truth, and ground truth
is late. For credit it can be twelve months; for churn, a quarter. Until then
the honest answer to "is the model still working?" has been "we don't know".

This module gives a better answer when one assumption holds: the model's
probabilities were calibrated on the reference data, and the relationship
between inputs and outcome has not changed since. Under that assumption a
score of 0.8 means the row is positive 80% of the time, so the outcome of
every row in an unlabelled batch can be *simulated*. Simulate the labels many
times, score the model against each draw, and the spread of those scores is
the performance this batch should produce.

That catches the most common way a model degrades in production: the inputs
move into regions where the model is less certain (covariate shift). It cannot
catch the other way. If the relationship itself changes, the probabilities are
no longer calibrated and the estimate is confidently wrong. That is not a
footnote, it is the point of the second half of this module:

    once labels do arrive, compare the realised score to the expected range.
    Realised performance outside the range the inputs predicted is direct
    evidence that P(y | x) moved: concept drift, a labelling fault, or a
    pipeline bug. Input monitoring cannot see it; this can.

The idea follows confidence-based performance estimation (CBPE), introduced
in the NannyML library.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression

from .performance import score


@dataclass
class PerformanceEstimate:
    metric: str
    estimate: float
    lower: float
    upper: float
    baseline: float | None
    n: int
    n_simulations: int
    calibrated: bool

    @property
    def relative_change(self) -> float | None:
        if self.baseline in (None, 0):
            return None
        return (self.estimate - self.baseline) / abs(self.baseline)

    def check_realised(self, realised: float) -> "RealisedCheck":
        """Compare the score you eventually measured against this estimate."""
        return RealisedCheck.from_estimate(self, realised)

    def to_dict(self) -> dict:
        out = asdict(self)
        out["relative_change"] = self.relative_change
        return out

    def __str__(self) -> str:
        change = self.relative_change
        delta = "" if change is None else f" ({change:+.1%} vs baseline)"
        return (
            f"Estimated {self.metric} {self.estimate:.4f}{delta}, "
            f"95% range {self.lower:.4f} to {self.upper:.4f}, n={self.n:,}"
        )


@dataclass
class RealisedCheck:
    metric: str
    estimate: float
    lower: float
    upper: float
    realised: float
    gap: float
    outside_range: bool

    @classmethod
    def from_estimate(cls, est: PerformanceEstimate, realised: float) -> "RealisedCheck":
        return cls(
            metric=est.metric,
            estimate=est.estimate,
            lower=est.lower,
            upper=est.upper,
            realised=float(realised),
            gap=float(realised - est.estimate),
            outside_range=bool(realised < est.lower or realised > est.upper),
        )

    @property
    def verdict(self) -> str:
        if not self.outside_range:
            return "consistent: the inputs explain the performance"
        if self.realised < self.lower:
            return "worse than the inputs predict: suspect concept drift or a label/pipeline fault"
        return "better than the inputs predict: the outcome relationship moved in the model's favour"

    def to_dict(self) -> dict:
        out = asdict(self)
        out["verdict"] = self.verdict
        return out


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def _platt(z: np.ndarray, y: np.ndarray, iterations: int = 50) -> tuple[float, float]:
    """
    Fit P(y=1) = sigmoid(a*z + b) by Newton's method. Two parameters, so the
    Hessian is 2x2 and a hand-rolled solver is both faster than a general
    one and immune to its API changes. Starts at the identity map (a=1, b=0):
    an already-calibrated model converges immediately.
    """
    a, b = 1.0, 0.0
    for _ in range(iterations):
        q = 1.0 / (1.0 + np.exp(-(a * z + b)))
        w = q * (1 - q) + 1e-12
        r = q - y
        g = np.array([np.dot(r, z), r.sum()])
        h = np.array([[np.dot(w, z * z), np.dot(w, z)], [np.dot(w, z), w.sum()]])
        step = np.linalg.solve(h + 1e-9 * np.eye(2), g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-8:
            break
    return float(a), float(b)


def _fit_calibrator(kind: str | None, p: np.ndarray, y: np.ndarray):
    """Return a function mapping raw scores to calibrated probabilities."""
    if kind is None:
        return lambda x: np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    if kind == "platt":
        a, b = _platt(_logit(p).ravel(), y)
        return lambda x: 1.0 / (1.0 + np.exp(-(a * _logit(np.asarray(x, dtype=float)).ravel() + b)))
    if kind == "isotonic":
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        return lambda x: iso.predict(np.asarray(x, dtype=float))
    raise ValueError(f"unknown calibration '{kind}'; use 'platt', 'isotonic' or None")


class PerformanceEstimator:
    """
    Fit on reference predictions with known labels, then estimate performance
    on unlabelled batches.

        est = PerformanceEstimator(metric="roc_auc").fit(y_ref, p_ref)
        e = est.estimate(p_live)          # labels not needed
        ...
        e.check_realised(roc_auc_score(y_live, p_live))   # once they land

    Calibration maps raw scores to observed frequencies on the reference data.
    The default, "platt", fits two parameters on the logit of the score. It
    was chosen over isotonic regression after isotonic was measured to bias
    estimates upward: its staircase follows noise in the reference sample,
    which makes the simulated outcomes more predictable than real ones. On a
    correctly specified synthetic model with 50 000-row batches, isotonic put
    the estimate about 0.008 AUC too high, enough to sit outside its own
    interval on clean data. Platt does not have the freedom to do that.

    The interval covers two sources of uncertainty, not one: each simulation
    refits the calibration on a bootstrap resample of the reference, then
    draws outcomes. Without the first, the interval only reflects label noise
    in the batch and is too narrow to be honest when the reference is small.

    The reference predictions must be out-of-sample (a validation split),
    otherwise calibration learns the model's overfitting.
    """

    def __init__(
        self,
        metric: str = "roc_auc",
        calibration: str | None = "platt",
        n_simulations: int = 200,
        random_state: int = 0,
    ) -> None:
        self.metric = metric
        self.calibration = calibration
        self.n_simulations = n_simulations
        self.random_state = random_state
        self.baseline: float | None = None
        self._y: np.ndarray | None = None
        self._p: np.ndarray | None = None

    def fit(self, y_true, y_pred_proba) -> "PerformanceEstimator":
        y = np.asarray(y_true, dtype=float)
        p = np.asarray(y_pred_proba, dtype=float)
        if y.shape != p.shape:
            raise ValueError("y_true and y_pred_proba must be the same length")
        if len(np.unique(y)) < 2:
            raise ValueError("reference labels must contain both classes")
        self.baseline = score(y, p, metric=self.metric)
        self._y, self._p = y, p
        return self

    def calibrated_proba(self, y_pred_proba) -> np.ndarray:
        """Calibrated probabilities using the full reference sample."""
        if self._y is None:
            raise RuntimeError("call fit() on reference data first")
        return np.clip(_fit_calibrator(self.calibration, self._p, self._y)(y_pred_proba), 0, 1)

    def estimate(self, y_pred_proba) -> PerformanceEstimate:
        """Expected score and 95% range for a batch, from predictions alone."""
        if self._y is None:
            raise RuntimeError("call fit() on reference data first")

        raw = np.asarray(y_pred_proba, dtype=float)
        rng = np.random.default_rng(self.random_state)
        n_ref = len(self._y)

        draws = []
        for _ in range(self.n_simulations):
            idx = rng.integers(0, n_ref, n_ref)
            y_b, p_b = self._y[idx], self._p[idx]
            if y_b.min() == y_b.max():
                continue
            q = np.clip(_fit_calibrator(self.calibration, p_b, y_b)(raw), 0.0, 1.0)
            y_sim = (rng.random(len(q)) < q).astype(int)
            if y_sim.min() == y_sim.max():
                continue  # one class only: score undefined for this draw
            # Score the model's own outputs, not the calibrated ones: the
            # question is how *this model* performs, and calibration is only
            # how the labels are simulated. For rank metrics like ROC-AUC the
            # distinction matters less; for accuracy it matters a lot.
            draws.append(score(y_sim, raw, metric=self.metric))

        if not draws:
            raise ValueError("batch too small or too one-sided to estimate")

        draws = np.asarray(draws)
        return PerformanceEstimate(
            metric=self.metric,
            estimate=round(float(draws.mean()), 4),
            lower=round(float(np.percentile(draws, 2.5)), 4),
            upper=round(float(np.percentile(draws, 97.5)), 4),
            baseline=round(float(self.baseline), 4),
            n=int(len(raw)),
            n_simulations=int(len(draws)),
            calibrated=self.calibration is not None,
        )
