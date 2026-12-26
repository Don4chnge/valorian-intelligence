"""
Build the evidence file behind the dashboard and the published report.

Runs both validation scenarios end to end and writes every number to
docs/data/evidence.json, so the web dashboard, the README and the report all
read from one source instead of copying figures by hand.

    synthetic   credit-default model with faults planted on purpose, so there
                is a ground truth to check each detector against
    qlfs        employment model on real Stats SA labour force microdata,
                nothing injected (needs the CSVs in data/, see data/README.md)

What is new relative to run_demo.py and run_qlfs.py: the reference quarter is
split 70/30. The model trains on 70%, and the 30% it never saw sets the
baseline and calibrates the label-free performance estimator. An in-sample
baseline flatters the model and makes every later batch look like decay.

It also renders docs/index.html, the web dashboard, with the evidence
embedded so the page is one self-contained file (GitHub Pages, or opened
straight from disk).

Run:  python demo/build_evidence.py              # everything
      python demo/build_evidence.py --site-only  # re-render the page only
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo"))

from valorian import (  # noqa: E402
    ModelMonitor,
    PerformanceEstimator,
    measure_baseline,
    multivariate_drift,
    score,
)

OUT = ROOT / "docs" / "data" / "evidence.json"

# Household-level permutation test of the 2023 Q1 joint shift, from
# demo/permutation_check.py (500 permutations, about 30 minutes). Recorded
# here rather than rerun on every build; rerun that script to refresh it.
PERMUTATION = {
    "batch": "2023Q1",
    "auc": 0.576,
    "n_permutations": 500,
    "p": 0.002,
    "method": "whole households reassigned at random; each household kept in one CV fold",
    "source": "demo/permutation_check.py",
}

QLFS_LABELS = {
    "Province": {
        1: "Western Cape", 2: "Eastern Cape", 3: "Northern Cape", 4: "Free State",
        5: "KwaZulu-Natal", 6: "North West", 7: "Gauteng", 8: "Mpumalanga", 9: "Limpopo",
    },
    "Geo_type_code": {1: "Urban", 2: "Traditional", 3: "Farms"},
    "Q13GENDER": {1: "Male", 2: "Female"},
    "Education_Status": {
        1: "No schooling", 2: "Less than primary", 3: "Primary completed",
        4: "Secondary not completed", 5: "Secondary completed", 6: "Tertiary", 7: "Other",
    },
}
QLFS_NAMES = {
    "Province": "Province", "Geo_type_code": "Settlement type", "Q13GENDER": "Gender",
    "Education_Status": "Education", "Q14AGE": "Age",
}


def distribution(ref: pd.Series, cur: pd.Series, categorical: bool, labels=None) -> dict:
    """Shares per category, or per reference-decile bin for numeric columns."""
    if categorical:
        cats = sorted(set(ref.dropna().unique()) | set(cur.dropna().unique()))
        names = [str((labels or {}).get(c, c)) for c in cats]
        r = ref.value_counts(normalize=True).reindex(cats, fill_value=0.0)
        c = cur.value_counts(normalize=True).reindex(cats, fill_value=0.0)
    else:
        edges = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        def fmt(v: float) -> str:
            return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.2f}".rstrip("0").rstrip(".")

        names = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            if np.isinf(lo):
                names.append(f"under {fmt(hi)}")
            elif np.isinf(hi):
                names.append(f"{fmt(lo)} and over")
            else:
                names.append(f"{fmt(lo)} to {fmt(hi)}")
        r = pd.cut(ref, edges).value_counts(normalize=True, sort=False)
        c = pd.cut(cur, edges).value_counts(normalize=True, sort=False)
    return {
        "bins": names,
        "reference": [round(float(v), 5) for v in r.values],
        "current": [round(float(v), 5) for v in c.values],
    }


def run_scenario(
    *,
    key: str,
    title: str,
    model_name: str,
    reference: pd.DataFrame,
    batches: list[tuple[str, pd.DataFrame, str]],
    features: list[str],
    categorical: list[str],
    target: str,
    encode,
    names: dict,
    labels: dict,
    groups: str | None = None,
    truth=None,
) -> dict:
    if groups:
        # Whole households on one side, or the held-out baseline is optimistic.
        split = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0)
        tr, ho = next(split.split(reference, groups=reference[groups]))
        train, holdout = reference.iloc[tr], reference.iloc[ho]
    else:
        train, holdout = train_test_split(
            reference, test_size=0.3, random_state=0, stratify=reference[target]
        )
    X_train = encode(train)
    scaler = StandardScaler().fit(X_train)
    model = LogisticRegression(max_iter=2_000).fit(scaler.transform(X_train), train[target])

    def predict(frame: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(scaler.transform(encode(frame, X_train.columns)))[:, 1]

    p_hold = predict(holdout)
    # Keep the baseline's own interval: it comes from a holdout, so it is as
    # noisy as a batch, and "confirmed" must count both sides.
    baseline = measure_baseline(holdout[target], p_hold)
    estimator = PerformanceEstimator(metric="roc_auc").fit(holdout[target], p_hold)
    self_check = estimator.estimate(p_hold)

    monitor = ModelMonitor(
        model_name=model_name,
        reference=reference[features],
        categorical=categorical,
        baseline_score=baseline,
        metric="roc_auc",
        performance_threshold=0.05,
        db_path=None,  # evidence runs are not monitoring history
    )

    rows = []
    for label, batch, note in batches:
        proba = predict(batch)
        report = monitor.check(
            batch[features], batch_label=label, y_true=batch[target], y_pred_proba=proba
        )
        blind = monitor.check(batch[features], batch_label=label)  # as if labels were late
        # Rows that share a household are not independent: keep each one in
        # a single cross-validation fold, as demo/permutation_check.py does.
        mv = multivariate_drift(
            reference[features], batch[features], categorical=categorical,
            groups_reference=reference[groups] if groups else None,
            groups_current=batch[groups] if groups else None,
        )
        est = estimator.estimate(proba)
        realised = report.performance["current"]
        check = est.check_realised(realised)
        ds, ds_blind = report.driftscore, blind.driftscore

        drift = report.drift.copy()
        rows.append({
            "batch": label,
            "note": note,
            "n": int(len(batch)),
            "target_rate": round(float(batch[target].mean()), 4),
            "status": report.status,
            "alerts": report.alerts,
            "driftscore": {"score": ds.score, "band": ds.band, "mode": ds.mode},
            "driftscore_inputs_only": {"score": ds_blind.score, "band": ds_blind.band},
            "performance": {
                "realised": round(realised, 4),
                "ci_low": round(report.performance["ci_low"], 4),
                "ci_high": round(report.performance["ci_high"], 4),
                "relative_change": round(report.performance["relative_change"], 4),
                "degraded": bool(report.performance["degraded"]),
                "confirmed": report.performance["confirmed"],
            },
            "estimate": est.to_dict(),
            "realised_check": check.to_dict(),
            "multivariate": {
                "auc": mv.auc,
                "separability": mv.separability,
                "top": [[names.get(f, f), round(w, 3)] for f, w in mv.top_contributors(3)],
            },
            "features": [
                {
                    "feature": r.feature,
                    "name": names.get(r.feature, r.feature),
                    "kind": r.kind,
                    "psi": round(float(r.psi), 5),
                    "severity": r.severity,
                    "p_value": float(r.p_value),
                    "drifted": bool(r.drifted),
                    "distribution": distribution(
                        reference[r.feature], batch[r.feature],
                        r.feature in categorical, labels.get(r.feature),
                    ),
                }
                for r in drift.itertuples()
            ],
        })
        print(
            f"  {label:8s} AUC {realised:.4f}  est {est.estimate:.4f} "
            f"[{est.lower:.4f}, {est.upper:.4f}]  {'OUTSIDE' if check.outside_range else 'inside '}  "
            f"score {ds.score:5.1f} {ds.band:9s} mv {mv.auc:.3f}"
        )

    out = {
        "key": key,
        "title": title,
        "model": model_name,
        "n_reference": int(len(reference)),
        "n_holdout": int(len(holdout)),
        "reference_target_rate": round(float(reference[target].mean()), 4),
        "baseline_auc": round(baseline.score, 4),
        "baseline_ci": [round(baseline.ci_low, 4), round(baseline.ci_high, 4)],
        "estimator_self_check": self_check.to_dict(),
        "batches": rows,
    }
    if truth is not None:
        out["true_auc"] = truth(predict)
    return out


def synthetic() -> dict:
    import run_demo as d

    d.RNG = np.random.default_rng(42)
    reference = d.make_batch(n=6_000)
    schedule = [
        ("2026-03", {}, "clean"),
        ("2026-04", {}, "clean"),
        ("2026-05", {}, "clean"),
        ("2026-06", dict(income_shift=-0.30), "planted: income falls (data drift)"),
        ("2026-07", dict(income_shift=-0.55, province_skew=True),
         "planted: deeper income fall + province mix (data drift)"),
        ("2026-08", dict(weaken_income_signal=True),
         "planted: income stops predicting default (concept drift)"),
    ]
    batches = [(label, d.make_batch(n=3_000, **kw), note) for label, kw, note in schedule]

    def truth(predict) -> dict:
        """
        The model's actual ROC-AUC under each month's conditions, measured on
        200 000 fresh rows so sampling noise is negligible. Only possible
        because the data is synthetic; it is the yardstick for judging which
        3 000-row readings were real and which were luck.
        """
        from sklearn.metrics import roc_auc_score
        d.RNG = np.random.default_rng(7)
        out = {}
        for label, kw, _ in schedule:
            big = d.make_batch(n=200_000, **kw)
            out[label] = round(float(roc_auc_score(big["default"], predict(big))), 4)
        return out

    names = {"monthly_income": "Monthly income", "age": "Age",
             "months_employed": "Months employed", "debt_ratio": "Debt ratio",
             "province": "Province"}
    return run_scenario(
        key="synthetic", title="Credit default model, faults planted on purpose",
        model_name="credit-default-v1", reference=reference, batches=batches,
        features=d.FEATURES, categorical=["province"], target="default",
        encode=d.encode, names=names, labels={}, truth=truth,
    )


def coverage(q) -> dict:
    """
    Gauteng's share of respondents against its share of the population, and
    each quarter's household overlap with the reference. Uses the functions
    in demo/qlfs_province_check.py so the figures match its output.
    """
    import qlfs_province_check as pc

    quarters = {label: pc.quarter(f) for label, f in [q.REFERENCE, *q.BATCHES]}
    ref_households = set(quarters[q.REFERENCE[0]][q.HOUSEHOLD])
    out = []
    for label, frame in quarters.items():
        households = set(frame[q.HOUSEHOLD])
        gauteng = frame["Province"] == 7
        out.append({
            "quarter": label,
            "respondents": int(len(frame)),
            "gauteng_sample_share": round(float(gauteng.mean()), 4),
            "gauteng_population_share": round(float(frame.loc[gauteng, "weight"].sum() / frame["weight"].sum()), 4),
            "households_in_reference": round(len(households & ref_households) / len(households), 3),
        })
    return {"rows": out}


def qlfs() -> dict | None:
    import run_qlfs as q

    if not (q.DATA / q.REFERENCE[1]).exists():
        print("  QLFS CSVs not found in data/, skipping the real-data scenario")
        return None
    reference = q.load(q.REFERENCE[1])
    notes = {"2022Q1": "first face-to-face quarter after COVID telephone interviewing"}
    batches = [(label, q.load(f), notes.get(label, "")) for label, f in q.BATCHES]
    out = run_scenario(
        key="qlfs", title="Employment model, real Stats SA labour force survey",
        model_name="qlfs-employment-v1", reference=reference, batches=batches,
        features=q.FEATURES, categorical=q.CATEGORICAL, target="employed",
        encode=q.encode, names=QLFS_NAMES, labels=QLFS_LABELS, groups=q.HOUSEHOLD,
    )
    out["coverage"] = coverage(q)
    out["reference_label"] = q.REFERENCE[0]
    out["source"] = "Statistics South Africa, Quarterly Labour Force Survey microdata"
    return out


def render_site() -> None:
    """Render the dashboard and the report with evidence and logo embedded."""
    import base64

    data = json.loads(OUT.read_text(encoding="utf-8"))
    data["permutation"] = PERMUTATION
    # "</" would end the script element early if a string ever contained it
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")

    def asset(name: str) -> str:
        raw = (ROOT / "docs" / "assets" / name).read_bytes()
        return "data:image/png;base64," + base64.b64encode(raw).decode()

    tokens = {
        "/*EVIDENCE*/null": payload,
        "/*LOGO*/": asset("valorian-logo.png"),
        "/*MARK*/": asset("valorian-mark.png"),
    }
    for template, target in [("dashboard.template.html", "index.html"),
                             ("report.template.html", "report.html")]:
        page = (ROOT / "docs" / template).read_text(encoding="utf-8")
        for token, value in tokens.items():
            page = page.replace(token, value)
        (ROOT / "docs" / target).write_text(page, encoding="utf-8")
        print(f"Wrote docs/{target} ({len(page) // 1024} KB)")


def main() -> None:
    if "--site-only" in sys.argv:
        render_site()
        return
    print("Synthetic scenario")
    scenarios = [synthetic()]
    print("\nReal data: Stats SA QLFS")
    real = qlfs()
    if real:
        scenarios.append(real)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "generated": date.today().isoformat(),
        "scenarios": scenarios,
        "permutation": PERMUTATION,
    }, indent=1))
    print(f"\nWrote {OUT.relative_to(ROOT)}")
    render_site()


if __name__ == "__main__":
    main()
