"""
Monitoring against a saved summary of the reference, instead of the reference.

`ModelMonitor` needs the training frame in memory. That is not always possible:
the training data may be private, too large to ship, or simply not present on
the machine where the model runs. A `ReferenceProfile` keeps only what the
drift statistics need and saves to JSON:

    ReferenceProfile.from_frame(train[FEATURES]).save("reference.json")
    ...
    check = ReferenceProfile.load("reference.json").check(batch)

It is also built for batches far smaller than a monthly run, down to the few
dozen rows of a single document. At that size most shifts cannot be seen, so
the check says what it *could* have seen (`detectable_psi`) and points at
individual rows the reference does not cover, which needs no sample size.

What a profile reveals. Numeric features are stored as counts between
quantiles plus two near-extreme values that belonged to real rows. Categorical
features are stored as their category names and counts. That is not the data,
but it is not a formal privacy guarantee either: do not profile a column whose
values identify people. A categorical feature with more than `max_categories`
levels is refused, because it is probably an identifier or free text.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from .drift import (
    _EPS,
    _NOISE_QUANTILE,
    PSI_MODERATE,
    FeatureDrift,
    _psi_from_counts,
    _severity,
    _share_beyond,
    psi_noise_floor,
    reference_bin_edges,
    reference_extremes,
)

FORMAT = 1
MIN_BATCH = 30        # below this a batch is not judged as a whole
ROWS_PER_BIN = 10     # bins are merged until a batch has about this many rows in each
SIMULATIONS = 4_000
MIN_EXPECTED = 2.0    # categories expected fewer times than this are pooled

BatchStatus = Literal["familiar", "unfamiliar", "insufficient_evidence"]


@dataclass
class BatchCheck:
    """How a batch compares with a reference profile."""

    status: BatchStatus
    n_rows: int
    drift: pd.DataFrame
    # One boolean column per feature: is this row's value outside the reference?
    unfamiliar: pd.DataFrame
    # The smallest PSI that could have been flagged, for the least sensitive feature
    detectable_psi: float

    @property
    def unfamiliar_rows(self) -> pd.Series:
        """True for rows with at least one value the reference does not cover."""
        return self.unfamiliar.any(axis=1)

    @property
    def drifted_features(self) -> list[str]:
        return self.drift.loc[self.drift["drifted"].astype(bool), "feature"].tolist()

    def summary(self) -> str:
        lines = [
            f"{self.n_rows:,} rows: {self.status.replace('_', ' ')}",
            f"Rows outside the reference: {int(self.unfamiliar_rows.sum()):,}",
            f"Smallest detectable PSI at this size: {self.detectable_psi:.2f}",
        ]
        for _, r in self.drift.iterrows():
            lines.append(f"  {r['feature']:<24} PSI {r['psi']:.3f}  {r['severity']}")
        return "\n".join(lines)


def _merge_bins(counts: np.ndarray, target: int) -> np.ndarray:
    """Group adjacent bins into about `target` groups of similar reference weight."""
    if counts.size <= target:
        return np.arange(counts.size)
    middle = (np.cumsum(counts) - counts / 2) / counts.sum()
    groups = np.minimum((middle * target).astype(int), target - 1)
    return np.unique(groups, return_inverse=True)[1]


class ReferenceProfile:
    """The part of a reference frame that drift detection needs."""

    def __init__(self, features: dict[str, dict], n_rows: int):
        self.features = features
        self.n_rows = n_rows

    # ---------------------------------------------------------- build and save

    @classmethod
    def from_frame(
        cls,
        reference: pd.DataFrame,
        categorical: list[str] | None = None,
        bins: int = 10,
        max_categories: int = 100,
    ) -> "ReferenceProfile":
        if reference.empty:
            raise ValueError("need a non-empty reference")
        declared = set(categorical or [])
        unknown = declared - set(reference.columns)
        if unknown:
            raise ValueError(f"categorical columns not in the reference: {sorted(unknown)}")

        features = {}
        for name in reference.columns:
            column = reference[name]
            present = column.dropna()
            if present.empty:
                raise ValueError(f"'{name}': every reference value is null")
            info: dict = {"n": int(present.size), "missing": float(column.isna().mean())}
            if name in declared or not pd.api.types.is_numeric_dtype(column):
                counts = present.astype(str).value_counts()
                if counts.size > max_categories:
                    raise ValueError(
                        f"'{name}' has {counts.size} categories, more than max_categories="
                        f"{max_categories}. It may be an identifier or free text, which a "
                        "saved profile would reveal."
                    )
                info.update(kind="categorical", counts={k: int(v) for k, v in counts.items()})
            else:
                values = present.to_numpy(dtype="float64")
                if not np.isfinite(values).all():
                    raise ValueError(f"'{name}': the reference contains infinite values")
                edges = reference_bin_edges(values, bins)
                low, high = reference_extremes(values)
                info.update(
                    kind="numeric",
                    edges=edges[1:-1].tolist(),  # the outer edges are always open
                    counts=np.histogram(values, bins=edges)[0].tolist(),
                    low=low,
                    high=high,
                )
            features[str(name)] = info
        return cls(features, int(len(reference)))

    def to_dict(self) -> dict:
        return {"format": FORMAT, "n_rows": self.n_rows, "features": self.features}

    @classmethod
    def from_dict(cls, data: dict) -> "ReferenceProfile":
        if data.get("format") != FORMAT:
            raise ValueError(f"unsupported profile format: {data.get('format')!r}")
        return cls(data["features"], int(data["n_rows"]))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ReferenceProfile":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ---------------------------------------------------------------- compare

    def check(self, batch: pd.DataFrame, min_rows: int = MIN_BATCH) -> BatchCheck:
        """
        Compare a batch with the reference.

            unfamiliar             at least one feature drifted
            familiar               none did, and the batch was large enough to judge
            insufficient_evidence  fewer than `min_rows` usable rows in some feature

        "Familiar" means no shift of `detectable_psi` or more was found. It says
        nothing about whether the model's answers are right.
        """
        missing = [f for f in self.features if f not in batch.columns]
        if missing:
            raise ValueError(f"batch is missing columns: {missing}")

        n = len(self.features)
        results: list[FeatureDrift] = []
        unfamiliar = pd.DataFrame(index=batch.index)
        for name, info in self.features.items():
            compare = self._numeric if info["kind"] == "numeric" else self._categorical
            result, outside = compare(name, info, batch[name], n)
            unfamiliar[name] = outside
            if result is not None:
                results.append(result)

        columns = list(FeatureDrift.__dataclass_fields__) + ["drifted"]
        drift = pd.DataFrame([r.to_dict() for r in results], columns=columns)
        drift = drift.sort_values("psi", ascending=False).reset_index(drop=True)
        judged = len(results) == n and all(r.n_current >= min_rows for r in results)
        if not judged:
            status: BatchStatus = "insufficient_evidence"
        else:
            status = "unfamiliar" if drift["drifted"].any() else "familiar"
        floor = max((r.psi_noise_floor for r in results), default=float("inf"))
        return BatchCheck(
            status=status,
            n_rows=len(batch),
            drift=drift,
            unfamiliar=unfamiliar,
            detectable_psi=max(PSI_MODERATE, floor),
        )

    @staticmethod
    def _numeric(name, info, column, n_comparisons):
        values = pd.to_numeric(column, errors="raise").astype("float64")
        outside = (values < info["low"]) | (values > info["high"])
        current = values.dropna().to_numpy()
        if not current.size:
            return None, outside
        ref = np.asarray(info["counts"])
        cur = np.histogram(current, bins=[-np.inf, *info["edges"], np.inf])[0]
        groups = _merge_bins(ref, max(2, current.size // ROWS_PER_BIN))
        ref, cur = np.bincount(groups, ref), np.bincount(groups, cur)
        beyond = _share_beyond(info["low"], info["high"], info["n"], current, n_comparisons)
        return _result(name, info, column, ref, cur, beyond, n_comparisons), outside

    @staticmethod
    def _categorical(name, info, column, n_comparisons):
        known = info["counts"]
        present = column.dropna().astype(str)
        outside = column.notna() & ~column.astype(str).isin(known)
        if not len(present):
            return None, outside
        counts = present.value_counts()
        ref = np.array(list(known.values()), dtype=float)
        cur = np.array([counts.get(k, 0) for k in known], dtype=float)
        unseen = float(len(present) - cur.sum())
        # Rare categories are pooled, with unseen ones: on a small batch each would be
        # 0 or 1 rows, and the noise floor's approximation does not hold for such counts.
        rare = ref / ref.sum() * len(present) < MIN_EXPECTED
        ref = np.append(ref[~rare], ref[rare].sum())
        cur = np.append(cur[~rare], cur[rare].sum() + unseen)
        keep = (ref > 0) | (cur > 0)
        return _result(
            name, info, column, ref[keep], cur[keep], unseen / len(present), n_comparisons
        ), outside


def _small_sample_floor(ref: np.ndarray, n_current: int, n_comparisons: int) -> float:
    """
    The noise floor by simulation, for batches with sparsely filled bins.

    `psi_noise_floor` assumes every bin expects a fair number of rows. When one
    expects two or three it will often hold none, and an empty bin makes the
    PSI jump: at 30 rows that raised a false alarm on three unchanged batches
    in ten. So both samples are redrawn from the reference's own shares and the
    floor is read off the PSIs that come out. The seed is fixed, so the same
    batch always gets the same answer.
    """
    rng = np.random.default_rng(0)
    share = ref / ref.sum()
    a = rng.multinomial(int(ref.sum()), share, SIMULATIONS) / ref.sum()
    b = rng.multinomial(n_current, share, SIMULATIONS) / n_current
    a, b = np.clip(a, _EPS, None), np.clip(b, _EPS, None)
    simulated = ((b - a) * np.log(b / a)).sum(axis=1)
    return float(np.quantile(simulated, 1 - (1 - _NOISE_QUANTILE) / n_comparisons, method="higher"))


def _result(name, info, column, ref, cur, out_of_range, n_comparisons) -> FeatureDrift:
    """Assemble a FeatureDrift from two count vectors over the same bins."""
    psi = _psi_from_counts(ref, cur)
    n_current = int(cur.sum())
    if (ref / ref.sum() * n_current).min() < 5 and ref.min() > 0:
        floor = _small_sample_floor(ref, n_current, n_comparisons)
    else:
        floor = psi_noise_floor(info["n"], n_current, len(ref), n_comparisons)
    if len(ref) >= 2:
        statistic, p_value, _, _ = stats.chi2_contingency(np.vstack([ref, cur]))
    else:
        statistic, p_value = 0.0, 1.0
    return FeatureDrift(
        feature=name,
        kind=info["kind"],
        psi=psi,
        severity=_severity(psi, floor, out_of_range),
        test_name="chi2_contingency",
        statistic=float(statistic),
        p_value=float(p_value),
        n_reference=info["n"],
        n_current=n_current,
        missing_reference=info["missing"],
        missing_current=float(column.isna().mean()),
        psi_noise_floor=floor,
        out_of_range=out_of_range,
    )
