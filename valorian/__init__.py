"""
Valorian Intelligence — ML observability and drift monitoring.

Quick start:

    from valorian import ModelMonitor

    monitor = ModelMonitor("churn-v3", reference_df, categorical=["region"])
    report = monitor.check(live_df, batch_label="2026-08-20")
    print(report.summary())
"""

from .drift import (
    FeatureDrift,
    categorical_drift,
    detect_drift,
    numeric_drift,
    PSI_MODERATE,
    PSI_SIGNIFICANT,
)
from .estimation import PerformanceEstimate, PerformanceEstimator, RealisedCheck
from .driftscore import DriftScore, band_for, compute_driftscore, score_report
from .monitor import ModelMonitor, MonitoringReport, OutcomeReport
from .multivariate import MultivariateDrift, multivariate_drift, separability_for
from .profile import BatchCheck, ReferenceProfile
from .quality import DataQualityReport, check_quality
from .performance import (
    Baseline,
    PerformanceDrift,
    cohort_performance,
    compare_performance,
    measure_baseline,
    rolling_performance,
    score,
)
from .store import MonitoringStore

__version__ = "0.7.0"

__all__ = [
    "ModelMonitor",
    "ReferenceProfile",
    "BatchCheck",
    "MonitoringReport",
    "OutcomeReport",
    "cohort_performance",
    "MonitoringStore",
    "DriftScore",
    "compute_driftscore",
    "score_report",
    "band_for",
    "PerformanceEstimator",
    "PerformanceEstimate",
    "RealisedCheck",
    "MultivariateDrift",
    "multivariate_drift",
    "separability_for",
    "DataQualityReport",
    "check_quality",
    "FeatureDrift",
    "PerformanceDrift",
    "Baseline",
    "measure_baseline",
    "detect_drift",
    "numeric_drift",
    "categorical_drift",
    "compare_performance",
    "rolling_performance",
    "score",
    "PSI_MODERATE",
    "PSI_SIGNIFICANT",
]
