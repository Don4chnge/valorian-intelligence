# Valorian Intelligence

![tests](https://github.com/Don4chnge/valorian-intelligence/actions/workflows/tests.yml/badge.svg)

**[Live dashboard](https://valorian-intelligence.streamlit.app)** · **[Web dashboard on real data](https://don4chnge.github.io/valorian-intelligence/)** · **[Direction and validation report](https://don4chnge.github.io/valorian-intelligence/report.html)** · [Roadmap](ROADMAP.md)

**ML observability: drift detection and performance monitoring for models already in production.**

![The dashboard: one sentence on what the batch shows, then data quality, input shift and performance for every batch](docs/dashboard.png)

Most machine learning projects stop at the point a model is trained and a test-set score is reported. That is the easy half. The harder problem is that a model which scored well in January can be quietly wrong by August, because the world it was trained on has moved and nothing in the system announces it.

Valorian Intelligence watches a deployed model and answers three questions on every batch of production data, and keeps the answers separate:

1. **Did the batch arrive intact?** (data quality) — missing, extra and type-changed columns, null-rate spikes
2. **Have the inputs changed?** (data drift) — Population Stability Index, Kolmogorov–Smirnov, chi-square, plus a multivariate domain-classifier test
3. **Has the model stopped working?** (measured performance) — the model's metric on labelled outcomes against a frozen baseline

The third question is the one that matters, and the one most monitoring setups miss. It is also the only one that is evidence about the model: a shift in the inputs is a reason to investigate, not proof that anything broke.

---

## Why this is not just "run a KS test"

A single p-value on a large batch is close to useless. With 3,000 rows, a KS test returns `p < 0.001` for shifts far too small to affect any decision the model makes — statistical significance stops meaning practical significance long before the sample sizes involved in production monitoring.

So Valorian leads with **effect size (PSI)** and reports the p-value alongside it as supporting evidence:

| PSI | Interpretation |
|---|---|
| < 0.10 | Stable |
| 0.10 – 0.25 | Moderate shift — investigate |
| > 0.25 | Significant shift — check measured performance |

Two design decisions follow from actually thinking about how this fails:

- **Bin edges are frozen from the reference sample.** If you re-bin both distributions together at check time, the drift partially cancels itself out and the monitor under-reports. Edges come from training data only.
- **Outer bins are opened to ±∞.** Production values outside the training range are the most alarming thing a monitor can see. They must land in the edge bins, not be silently dropped.

Three more came from using it. The first two are from [benchmarking the detector](benchmarks/README.md) against samples with known answers, which showed the first version got both wrong; the third from running it on another project's model:

- **PSI has to clear its own noise.** Two samples of the same distribution do not have a PSI of zero; with ten bins and 200 rows a side it averages 0.09, so the 0.10 threshold fired on a third of unchanged batches. A PSI now counts as drift only if it also exceeds what sampling noise produces at that sample size. At 1,000 rows and above this changes nothing.
- **Out-of-range values are measured directly.** Opening the outer bins keeps extreme values from being dropped, but they land in a bin that already holds a tenth of the data and barely move the PSI: with 5% of rows far beyond the reference maximum, PSI stayed under 0.10 at every sample size from 1,000 up. The share of values outside the reference range (or in unseen categories) is now reported as `out_of_range` and can raise the severity by itself.
- **Heavily repeated values get their own bin.** Up to 0.6.0, duplicate quantiles were collapsed, which left a 0/1 column with one bin and a PSI of zero no matter what. A flag going from 5% to 95% was reported as stable. It is now reported as significant.

---

## Does it actually work?

`demo/run_demo.py` builds a credit-default model, then simulates six months of production data with drift injected on purpose — so there is a ground truth to check the detector against. A monitoring tool that has never been shown to catch a planted fault is not evidence of anything.

| Batch | What was injected | Max PSI | Status | ROC-AUC vs baseline |
|---|---|---|---|---|
| 2026-03 | nothing | 0.008 | ok | +2.6% |
| 2026-04 | nothing | 0.009 | ok | −1.4% |
| 2026-05 | nothing | 0.006 | ok | −0.2% |
| 2026-06 | income distribution shifts down | 0.270 | **critical** | −7.5% |
| 2026-07 | deeper income shift + province mix change | 0.899 | **warning** | +0.1% |
| 2026-08 | income→default relationship weakens | 0.011 | **critical** | **−11.3%** |

Three things worth reading off this table:

**The clean months stay quiet.** A detector that fires on everything is worse than no detector, because people learn to ignore it. Months 3–5 are noise-level.

**Month 7 is the false-alarm case.** Two features drifted severely (PSI 0.90 and 0.43) but ROC-AUC barely moved. Input drift does not automatically mean broken model — this is why alerting on drift alone produces alert fatigue. The batch is a `warning` (go and look), not `critical`. Until 0.2.0 it was reported as `critical`, which contradicted this paragraph; see [What a status means](#what-a-status-means).

**Month 8 is the case this project exists for.** Every input distribution looks perfectly normal — max PSI 0.011, nothing to see. Meanwhile the model has lost 11.3% of its discriminative power because the relationship between income and default changed underneath it. Input-only monitoring is blind here. Valorian raises it explicitly:

```
Alerts:
  ! roc_auc degraded -11.3% vs baseline — retraining likely needed
  ! Performance dropped without significant input drift —
    suspect concept drift or a data pipeline/labelling fault
```

---

## What a status means

A single status word hides which question was answered. Every report therefore carries three separate findings in `report.health`:

| Dimension | States | The question |
|---|---|---|
| `data_quality` | healthy · warning · failed | Did the batch arrive in the shape the model expects? |
| `input_shift` | stable · watch · significant | Do the inputs still look like the reference data? |
| `performance` | within_tolerance · degraded · insufficient_evidence · not_observed | Is the model still right, measured on outcomes? |

`report.status` is a rule-based roll-up of those three:

- **critical** — measured performance has degraded, or the batch failed its data-quality checks
- **warning** — inputs shifted, a data-quality warning, or labels too thin to judge performance
- **ok** — none of the above

Two rules are deliberate. **Input drift alone never reaches `critical`**, however large. And **unmeasured performance is never reported as healthy**: with no labels the dimension reads `not_observed`, and with fewer than 100 labelled rows or fewer than 10 rows of the rarest class it reads `insufficient_evidence` and the status is at least `warning`. Both floors are arguments (`min_samples`, `min_per_class`), as are the null-rate thresholds (a rise of 5 percentage points warns, 20 fails). They are conventions, not derived constants.

Data quality exists as its own dimension because PSI cannot see it. Nulls are dropped before the statistics are computed, so a feature that is suddenly 60% null can score a PSI near zero on the rows that remain, and a column that stops arriving is simply not compared. `check_quality` reports both.

`report.legacy_status` keeps the pre-0.2.0 rule for anyone who depends on it.

---

## DriftScore

Everything above is evidence: a PSI per feature, a p-value, a performance delta. That is the right output for someone doing a diagnosis and the wrong output for someone deciding whether to care. DriftScore collapses it into one number where 100 is a model behaving as it did at training time and 0 is a model that has fallen apart.

| Batch | DriftScore | Band |
|---|---|---|
| 2026-03 | 100 | healthy |
| 2026-04 | 95 | healthy |
| 2026-05 | 99 | healthy |
| 2026-06 | 61 | degraded |
| 2026-07 | 76 | watch |
| 2026-08 | 60 | degraded |

Three weighted components: performance against baseline (0.70), worst-feature PSI (0.20), and share of features drifted (0.10).

Performance dominates because input drift predicts trouble rather than evidencing it, and this dataset contains the counterexample directly. Month 07 has the worst input drift in the series and a model performing at baseline; month 08 has no detectable input drift and a model that has lost 11% of its power. Weighting those equally would score the healthy month as the crisis. It does not go higher than 0.70 because above roughly 0.80 the input terms stop moving the number at all, and a formula with two decorative terms should not claim to include them.

When labels have not arrived yet — which for credit or churn can mean months — or there are too few of them to judge, the performance component cannot be computed. The score then falls back to the input terms alone and reports `mode="inputs_only"`. That number answers a different question and should not be plotted on the same line as a full score without saying so.

**Calibration status:** these weights were tuned against the synthetic demo series, which is circular — the same data that motivated the design was used to check it. They are a starting hypothesis, not validated constants. They were subsequently checked against real QLFS data (see below), where they produced no false alarms across five quarters.

## Validation on real data

Everything above runs on synthetic data with drift injected on purpose. That proves the detector catches faults it was designed to catch, and DriftScore's weights were then tuned against the same series — circular on both counts.

This section breaks the circle. An employment classifier is trained on one quarter of South African Quarterly Labour Force Survey microdata (Stats SA, ~30 000 households per quarter, one row per respondent) and monitored across the following five, with no drift injected anywhere.

Features: gender, age, education status, province, geography type. Target: employed vs not, for respondents aged 15–64. Reference quarter 2021 Q4, baseline ROC-AUC 0.7579.

| Quarter | n | Employed | Max PSI | Drifted | ROC-AUC | vs baseline | DriftScore | Band |
|---|---|---|---|---|---|---|---|---|
| 2022 Q1 | 31 184 | 33.5% | 0.0058 | 0 | 0.7455 | −1.6% | 94.0 | healthy |
| 2022 Q2 | 35 897 | 36.1% | 0.0568 | 0 | 0.7399 | −2.4% | 89.4 | healthy |
| 2022 Q3 | 39 753 | 36.7% | 0.0709 | 0 | 0.7550 | −0.4% | 95.8 | healthy |
| 2022 Q4 | 41 171 | 37.1% | 0.0738 | 0 | 0.7535 | −0.6% | 95.0 | healthy |
| 2023 Q1 | 41 443 | 37.8% | 0.0722 | 0 | 0.7486 | −1.2% | 92.8 | healthy |

**No significant drift over five quarters.** No feature crosses the 0.10 PSI threshold, and the model loses about 1% of its discriminative power over fifteen months. A negative result, and the useful kind: across five real batches the detector produced zero false alarms. Calibration that only ever fires is worth nothing; this is the evidence that the thresholds do not.

**The small drop is real, and still not a problem.** At these batch sizes the 95% bootstrap interval on ROC-AUC is about ±0.005, and the baseline of 0.7579 sits above the interval in every quarter (2022 Q1: 0.740–0.751). So the 1–2% decline is not sampling noise. It is also well inside the 5% tolerance, which is the distinction the interval exists to make: detectable is not the same as material. One caution on the baseline itself — it was measured on the rows the model was trained on, so it is slightly optimistic, and some of that gap is the ordinary difference between in-sample and out-of-sample performance rather than anything changing over time.

### What the run actually showed

**Statistical significance and practical significance came apart, on their own.** Province drifts with a p-value of 7.33e-226 and a PSI of 0.0722 — overwhelming evidence of a shift far too small to affect any decision the model makes. At 41 000 rows per batch, a KS or chi-square test will reject almost any null hypothesis. This is the argument for leading with effect size rather than p-values, demonstrated on data that was not chosen to demonstrate it.

**Data drift and concept drift separated cleanly.** The employment rate climbs from 33.5% to 37.8% across the window — a real post-COVID labour market recovery. Model performance holds. The population changed; the relationship between demographics and employment did not. Monitoring the target rate alone would have raised an alarm here, and it would have been wrong.

**A hypothesis was tested, rejected, and then turned out to be right.** Stats SA switched from telephone to face-to-face interviewing at 2022 Q1, and this window was chosen specifically to straddle that break. The per-feature tests found nothing: 2022 Q1 has the lowest PSI in the series, and no feature crosses 0.10 in any quarter. The first version of this write-up concluded that the change of interview mode had not moved the inputs. That was wrong, and the section on multivariate drift below shows how.

### Multivariate drift: what the per-feature tests missed

Every detector above examines one feature at a time. That misses a whole class of shift — two features can hold perfectly stable marginal distributions while the relationship between them changes, and no univariate test can see it.

`valorian/multivariate.py` reframes the question as a supervised problem. Label reference rows 0 and current rows 1, train a depth-limited random forest to tell them apart, and score it by cross-validated ROC-AUC. If the batches come from the same distribution, no classifier beats chance and the AUC sits near 0.50. Separability *is* drift. The classifier's feature importances then say which columns it used, which gives attribution for free.

Run across the same six quarters:

| Quarter | Max PSI | Univariate verdict | Multivariate AUC | Verdict |
|---|---|---|---|---|
| 2022 Q1 | 0.0058 | no drift | 0.514 | indistinguishable |
| 2022 Q2 | 0.0568 | no drift | 0.565 | mild |
| 2022 Q3 | 0.0709 | no drift | 0.575 | mild |
| 2022 Q4 | 0.0738 | no drift | 0.573 | mild |
| 2023 Q1 | 0.0722 | no drift | 0.579 | mild |

The two columns disagree from 2022 Q2 onward. Province never crosses the 0.10 PSI threshold — its worst reading is 0.074, comfortably "stable" — yet the classifier separates the batches, and attribution puts Province well ahead of everything else in every one of those quarters: between 74% and 100% of the held-out separability, with geography type and education sharing the rest.

That figure was first reported as "over half", from the random forest's built-in importances. Those are computed on the training rows and favour features with many distinct values, and Province has nine levels against two for gender, so the claim was re-tested with permutation importance on held-out rows (shuffle one feature, measure the AUC lost). The finding held and got stronger: the built-in importances had been giving age a 16–20% share that disappears on held-out data. In 2022 Q1, where the batches are indistinguishable, the built-in method still split its attribution 44/25/17/8/7 across the five features; the held-out method reports nothing to attribute.

A separability of 0.579 (0.576 once every household is kept inside a single cross-validation fold) is close enough to chance that it deserves scepticism rather than a headline, so it was tested rather than asserted. Reassigning whole households to a quarter at random and refitting, none of 500 permutations reached the observed AUC (p = 0.002, the smallest value 500 shuffles can report). The shift is small, and it is not noise.

**What this does and does not say.** The joint distribution of the monitored features moved, mostly through Province. It does not say the model broke: ROC-AUC held within roughly 1% across all fifteen months. This is data drift without concept drift — the population changed, the relationship between demographics and employment did not. The two questions are separate and the tooling answers them separately.

That test shuffles whole households rather than individual respondents. The QLFS samples dwellings, so everyone in a household shares a province and a geography type, and 41,000 respondents are closer to 19,000 independent observations. Shuffling rows one at a time treats them as 41,000 and understates the noise; on clustered synthetic data the row-level test called unchanged batches "significant" nearly every time. An earlier run here used 20 row-level shuffles and reported p = 0.048, which is simply the smallest value 20 shuffles can produce.

### What moved: the sample, not the country

A shift in Province admits two readings. People moved between provinces, or the mix of people the survey managed to interview changed. `demo/qlfs_province_check.py` separates them by comparing each province's share of the *respondents* with its share of the *population*, the latter using Stats SA's survey weights, which are benchmarked to independent population estimates.

| Gauteng | 2021 Q4 | 2022 Q1 | 2022 Q2 | 2022 Q3 | 2022 Q4 | 2023 Q1 |
|---|---|---|---|---|---|---|
| Share of respondents | 15.0% | 15.7% | 22.8% | 23.9% | 24.2% | 24.3% |
| Share of population (weighted) | 27.2% | 27.2% | 27.2% | 27.2% | 27.2% | 27.2% |
| Respondents | 3,691 | 4,888 | 8,185 | 9,488 | 9,963 | 10,064 |

The population did not move: no province's weighted share changes by more than 0.1 points across the six quarters. The sample did. In the last telephone quarter Gauteng supplied 15% of respondents against 27% of the population; a year after face-to-face interviewing resumed it supplied 24%, and its respondent count had nearly tripled while the survey as a whole grew by two thirds. Eastern Cape, KwaZulu-Natal and Limpopo, over-represented under telephone collection, fell back correspondingly.

So the drift is real and it is not in the world. The survey's coverage of the country changed, in step with the change of collection mode, and the model's inputs changed with it. Three things follow.

- **The reference quarter was the unrepresentative one.** A model trained on 2021 Q4 learned from a sample in which the country's largest province was under-represented by nearly half. The later quarters are closer to the truth than the baseline is.
- **PSI called this stable.** Gauteng's share of respondents rose by nine points and Province's PSI peaked at 0.074. The 0.10 convention is not sensitive to a change of that size spread over nine categories. The multivariate test was, mildly, and attribution pointed at the right column.
- **Timing fits the mode change but does not prove it.** The jump comes in 2022 Q2 rather than Q1. Half of the 2022 Q1 households were carried over from the telephone quarter through the rotating panel, which would delay the effect by about that much, but this analysis cannot rule out some other reason for response to recover in the same months.

**What is still limited.** The QLFS is a rotating panel: a sampled dwelling stays in for four consecutive quarters. In this data 48% of 2022 Q1's households were already in the reference quarter, 23% of Q2's and 9% of Q3's, so those quarters are not independent of the reference and "the finding repeats across quarters" is partly the same households counted again. The permutation test handles clustering within a quarter, not overlap between quarters, and only 2023 Q1 (no overlap) was permutation-tested.

Reproduce with `python demo/permutation_check.py` (about 30 minutes) and `python demo/qlfs_province_check.py`.

### Data quality note

The 2022 Q1 release ships `Status` as text rather than numeric, using `1.797…e+308` (the IEEE double maximum) as a missing-value sentinel. This silently forces the column to object dtype, so a `== 1` comparison matches nothing and the quarter reports a 0% employment rate. `demo/run_qlfs.py` coerces the column and drops the sentinel. Worth knowing for anyone else using this release.

### Reproducing

The microdata is not committed — see [data/README.md](data/README.md) for the six files and where to get them, then:

```bash
python demo/run_qlfs.py
```

## Usage

```python
from valorian import ModelMonitor, measure_baseline

# Score the model on held-out rows and keep the score's own interval, so a
# drop is only "confirmed" if it beats the noise in both numbers.
baseline = measure_baseline(holdout_y, model.predict_proba(holdout_X)[:, 1])

monitor = ModelMonitor(
    model_name="credit-default-v1",
    reference=training_df[FEATURES],   # frozen at training time
    categorical=["province"],
    baseline_score=baseline,           # or a plain float, treated as exact
    metric="roc_auc",
    multivariate=True,                 # optional — also test the joint distribution
)

report = monitor.check(
    live_df,
    batch_label="2026-08",
    y_true=outcomes,              # optional — omit for input-only monitoring
    y_pred_proba=predictions,
)

print(report.summary())
report.status            # 'ok' | 'warning' | 'critical'
report.health            # {'data_quality': 'healthy', 'input_shift': 'stable',
                         #  'performance': 'degraded'}
report.quality.issues    # e.g. ['monthly_income: null rate 0.4% -> 31.0% (+30.6 points)']
report.drifted_features  # ['monthly_income', 'province']
report.performance       # {..., 'ci_low': 0.569, 'ci_high': 0.618, 'confirmed': True}
report.multivariate      # MultivariateDrift(auc=0.507, separability='indistinguishable', ...)
```

Every run is written to SQLite, so drift is a trend you can plot rather than a one-off number:

```python
monitor.store.history("credit-default-v1")
monitor.store.feature_history("monthly_income")
```

### When the training data cannot travel with the model

`ReferenceProfile` keeps only bin edges, counts, category shares and extremes, and saves them to a small JSON file:

```python
from valorian import ReferenceProfile

ReferenceProfile.from_frame(training_df[FEATURES]).save("reference.json")   # once, at training time

check = ReferenceProfile.load("reference.json").check(batch)                # wherever the model runs
check.status             # 'familiar' | 'unfamiliar' | 'insufficient_evidence'
check.detectable_psi     # the smallest shift a batch this size could have revealed
check.unfamiliar_rows    # which rows hold a value the reference does not cover
```

It is built for small batches too. On three-feature synthetic data, unchanged batches were called unfamiliar about 5% of the time at 30, 45 and 100 rows, and a shift of one standard deviation was caught 98% of the time at 30 rows. A shift of half a standard deviation was caught only 44% of the time at 30 rows, which is why the check reports what it could have seen. Below 30 rows it does not judge the batch at all.

A profile is a summary, not an anonymisation guarantee. Category names and two near-extreme values per numeric feature are stored as they are, so leave out any column that identifies people.

### When the outcomes arrive later

For credit, churn or fraud the outcome is not known when the batch is scored. Log the predictions with an ID, and attach outcomes as they come in:

```python
# August: score the batch. No outcomes exist yet.
monitor.check(
    live_df,
    batch_label="2026-08",
    y_pred_proba=predictions,
    prediction_ids=live_df["application_id"],
    cohorts=live_df["province"],          # optional
)                                         # performance: not_observed

# November: some outcomes are in.
monitor.record_outcomes(ids, outcomes)    # {'recorded': 1140, 'duplicates': 0,
                                          #  'conflicts': 0, 'unknown': 3, ...}
result = monitor.evaluate("2026-08")
print(result.summary())
```

`demo/run_delayed_labels.py` runs this on the credit model with the concept drift from the main demo planted in the batch, and outcomes arriving the way they do for loans: a default is known when it happens, a good loan only at maturity. At scoring time the batch is `ok` — the inputs look normal and there is nothing else to go on. Seventy-five days in:

```
Labels: 822 of 3,000 predictions (27%), median delay 75 days
roc_auc: not judged — labels contain a single class
Run status: WARNING
```

Every outcome known so far is a default, because nothing has matured. After maturity:

```
Labels: 3,000 of 3,000 predictions (100%), median delay 200 days
roc_auc: 0.6697 -> 0.6206 (-7.3%)  [DEGRADED]
Run status: CRITICAL

cohort                  n    score  status
Eastern Cape          293   0.5594  degraded
Gauteng              1253   0.6431  within_tolerance
KwaZulu-Natal         551   0.5802  degraded
Limpopo               304   0.6448  within_tolerance
Western Cape          599   0.6220  degraded
```

`evaluate` updates the stored run, so a batch that was `ok` when it was scored turns `critical` six months later. That is the right answer arriving late rather than a wrong one arriving on time.

Early outcomes are not always all one class, and the mixed case is the dangerous one. The first failures to surface tend to be the ones the model ranked most confidently, so a metric on them flatters the model; the test suite builds that case and the partial-label AUC comes out more than 0.05 above the truth. Until 80% of a batch has an outcome (`min_label_coverage`) the metric is therefore shown as "so far" and the verdict is `insufficient_evidence`, never `within_tolerance`.

Re-sending a file is safe: predictions and outcomes already on file are counted as duplicates and left alone. An outcome that contradicts an earlier one is reported as a conflict and the original kept unless `overwrite=True`.

### Before any outcome arrives: a forecast

Logging predictions and waiting for outcomes gives the right answer late. `PerformanceEstimator` gives a provisional one on the day the batch is scored: a forecast of the model's ROC-AUC with a 95% range, from the predictions alone.

```python
from valorian import PerformanceEstimator

est = PerformanceEstimator().fit(y_holdout, p_holdout)   # held-out reference rows
forecast = est.estimate(p_live)                           # no outcomes needed
print(forecast)   # Estimated roc_auc 0.7477 (-0.8% vs baseline), 95% range 0.7366 to 0.7596, n=41,443

# months later, once the outcomes are in
check = forecast.check_realised(realised_auc)
print(check.verdict)   # consistent: the inputs explain the performance
```

It calibrates the model's scores on held-out reference data (Platt scaling), simulates each row's outcome from its calibrated probability, and scores the model against each simulation. Each of 200 simulations refits the calibration on a bootstrap resample, so the range carries calibration uncertainty as well as label noise. The idea follows confidence-based performance estimation, introduced in NannyML.

The forecast assumes the relationship between inputs and outcome is unchanged, so on its own it cannot see concept drift. That assumption is what makes the second step useful: when the outcomes land, a realised score below the range is direct evidence that the relationship moved.

`demo/build_evidence.py` runs it on both validation series:

- **QLFS, five real quarters:** the realised ROC-AUC landed inside the label-free range every time, through the sample shift described below.
- **Synthetic:** the input-shift months were consistent and only the concept-drift month fell outside, at 0.593 against a range of 0.613 to 0.690.
- **Synthetic June:** ROC-AUC 0.619 (interval 0.593 to 0.648) against a baseline of 0.653 measured on 1 800 held-out rows (interval 0.623 to 0.680). Scored on 200 000 fresh rows under June's conditions, the same model's true AUC is 0.665: June was an unlucky batch. With the baseline treated as exact, the measured-performance check confirmed a drop that is not there. Given the baseline as a `Baseline` from `measure_baseline`, it counts the noise in both numbers and calls the drop possible noise, while August's real drop stays confirmed. The forecast called June consistent throughout.

The first version calibrated with isotonic regression and was dropped: its staircase followed noise in the reference sample and biased forecasts upward by about 0.008 AUC on clean 50 000-row batches, enough to fall outside its own range on a healthy model.

The same script renders `docs/index.html` (an animated web dashboard that replays both series) and `docs/report.html` from one evidence file, so the figures in each cannot drift apart. For the QLFS it measures the baseline on held-out households, kept whole: 0.7535, against the in-sample 0.7579 above.

### Cohorts

An overall metric is an average, and an average can hold while one group inside it gets much worse. Pass `cohorts=` and the report carries a per-cohort table with intervals:

```python
monitor = ModelMonitor(..., cohort_baselines={"Gauteng": 0.71, "Limpopo": 0.64})
report = monitor.check(live_df, y_true=outcomes, y_pred_proba=predictions,
                       cohorts=live_df["province"])
report.cohorts     # cohort, n, current, ci_low, ci_high, baseline, status
```

A cohort is judged only against **its own** baseline. A model is routinely better on some groups than others, so measuring every cohort against the overall baseline would report the weaker ones as degraded forever. A cohort with no baseline gets its metric and interval and the status `no_baseline`.

---

## Quick start

```bash
git clone https://github.com/Don4chnge/valorian-intelligence
cd valorian-intelligence
pip install -r requirements.txt

python demo/run_demo.py     # generates valorian.db and prints six reports
streamlit run app.py        # dashboard over the results
pytest -q                   # 212 tests
```

---

## Project layout

```
valorian/
  quality.py       schema and null-rate checks — what drift statistics cannot see
  drift.py         PSI, KS, chi-square — feature-level data drift
  profile.py       saved reference summaries, and checks on small batches
  multivariate.py  domain-classifier test for shifts in the joint distribution
  performance.py   baseline comparison, evidence floors, intervals, cohorts
  driftscore.py    0-100 composite score, with an inputs-only mode
  monitor.py       ModelMonitor orchestrator, health dimensions, status rules
  store.py         SQLite persistence and history queries
  estimation.py    performance forecast before outcomes, and the realised check
demo/run_demo.py   six months of simulated production with injected drift
demo/run_qlfs.py   the same monitoring on real Stats SA labour force data
demo/run_delayed_labels.py   outcomes arriving months after the predictions
demo/qlfs_province_check.py  is the Province drift in the population or the sample?
demo/build_evidence.py  both series plus the forecast; renders docs/index.html
                   and docs/report.html from docs/data/evidence.json
benchmarks/        false-positive and detection rates across seeds and sample
                   sizes, with Evidently run on the same samples
tests/             227 tests, including "does not fire on clean data" and
                   "never reports unmeasured performance as healthy"
app.py             Streamlit dashboard, organised around the three questions
```

---

## Limitations

Stated plainly, because a monitoring tool that oversells itself is a liability:

- **Concept drift detection needs labels, so it runs on a lag.** You learn that August's predictions were wrong only once August's outcomes arrive. For credit or churn that lag can be months. Input drift is the early warning; performance drift is the confirmation. The forecast narrows the gap for decay the inputs explain, but by construction it cannot see a changed input-to-outcome relationship until outcomes arrive.
- **Label coverage guards against biased early outcomes; it does not correct for them.** At 80% coverage the missing fifth can still differ from the rest, and nothing here models *why* an outcome is late. The delayed-label path has been tested on constructed cases only, not on a real portfolio with real maturation.
- **Cohort verdicts are corrected for how many cohorts there are, conservatively.** A cohort's drop is `confirmed` only if an interval widened for the number of cohorts judged still excludes its baseline. With twenty unchanged cohorts of 150 rows, at least one was falsely confirmed in 8 of 15 batches without the correction and none with it. The price is power on small cohorts, and the widening rests on a normal approximation. Cohort baselines have to be supplied — nothing estimates them.
- **One cohort label per prediction.** Intersections (province × product) have to be built into the label by the caller.
- **PSI is sensitive to bin count and to small samples.** The noise floor stops small batches raising false alarms, but it does so by demanding a larger shift before anything is flagged: at 200 rows a side a mean shift of a quarter of a standard deviation is caught about a third of the time. Ten quantile bins is a convention, not a derived optimum.
- **Small shifts on large batches are reported as stable.** That is what an effect-size threshold means, and it is a choice. In the benchmark a 0.25 sd mean shift is caught by a KS test every time from 1,000 rows up and by Valorian never at 5,000. The KS and chi-square p-values are reported alongside for anyone who needs that sensitivity.
- **The out-of-range check only sees the far tails.** It counts values beyond the reference's outermost 0.1% at each end. A shift that thickens the tails without reaching that far, or that hollows out the middle, is left to PSI.
- **A hundred labels is a floor, not a recommendation.** In the benchmark an unchanged model was flagged `degraded` in 18% of batches of 100 labelled rows and 13% of batches of 300; requiring `confirmed` cut that to 2%. From 1,000 labels up the false-alarm rate was 1% or less.
- **The per-feature tests look at one feature at a time.** A shift in the *correlation* between two features — each individually stable — is invisible to them. `ModelMonitor(multivariate=True)` adds the joint-distribution test, but it is off by default because it fits a forest per batch, and it does not feed the DriftScore.
- **Only clear multivariate separability changes the status.** An AUC of 0.65 or more with every feature individually stable lifts input shift to `watch`. Mild separability (0.55–0.65) is reported and stored but does not, because at production sample sizes a classifier finds that much between almost any two real batches. Those cutoffs are conventions.
- **Multivariate attribution splits credit unreliably between correlated features.** Shuffling one of two correlated features leaves the classifier the other to fall back on, so both can look less important than they are. Province and geography type are related in the QLFS, so their individual shares are rougher than the ranking.
- **A plain-float baseline is treated as exact.** `confirmed` then counts only the noise in the *current* batch, which can confirm a drop that is not there when the baseline came from a holdout of similar size: synthetic June did exactly that. Pass a `Baseline` from `measure_baseline` and the gap is tested against the noise of both scores (a normal approximation to the two bootstrap intervals). Neither form corrects a baseline measured on training data, which is optimistic, and both intervals assume independent rows.
- **The interval informs; it does not overrule.** A drop past the threshold is still reported as `degraded` when its interval includes the baseline. The alert says it may be noise, and `confirmed` is `False`.
- **Data-quality checks compare against the reference frame, not a declared contract.** Renamed columns show up as one missing plus one extra; value ranges and invalid categories are not validated.
- **The thresholds are conventions, not laws.** 0.10 and 0.25 come from credit risk practice. Any serious deployment should calibrate them against its own history of what did and did not turn out to matter.
- **The headline demo uses synthetic data.** That is deliberate — it is the only way to have ground truth about drift — but performance on synthetic data is not evidence of performance on real data. The QLFS run above is one real-data check; it is a single dataset in which nothing broke, so it shows the detector stays quiet, not that it catches real failures.
- **The forecast needs a calibrated, out-of-sample reference.** Calibrate it on rows the model was not trained on. It is ROC-AUC only in the tests so far, and on the QLFS it has been checked in one direction: it stayed consistent when nothing broke.
- **Alpha software.** Local SQLite, no ingestion API, no access control. Not production-ready.

---

## Roadmap

See [ROADMAP.md](ROADMAP.md).

---

Built by **Thabang Manyama** — BSc Information Technology: Data Science, EDUVOS.
