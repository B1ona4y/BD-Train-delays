# Problem framing: which question can the model really answer?

A "right" question is one the model can answer **better than a simple rule**.
This document checks the first question (regression of the delay) against this definition,
looks at the alternatives, and proposes a new framing.

k is the horizon: the forecast is for stop N+k (see [horizons.md](horizons.md)).
The test days 26–28 Nov are not used in this document. All dates here are from the split before
3 Dec (fit 17–24 Nov, validation 25 Nov, test 26–28 Nov); the current split is in
[decisions.md](decisions.md#2-train-and-test-are-split-by-date-not-randomly).

Where the numbers come from:

- section 1: the regression in the project pipeline ([horizons.md](horizons.md));
- sections 2 and 4: counts in the features of the fit and validation days (17–25 Nov), no model;
  each table says which days it uses;
- sections 3 and 4 (predictability): an **exploratory** check with scikit-learn, trained on
  17–24 Nov and evaluated on 25 Nov. It is not part of the repository. The chosen framing was then
  built with Spark MLlib and gave the same picture, also on the test days: see
  [classifiers.md](classifiers.md).

## 1. Starting point: regression of the delay

The first models answer **"what will the arrival delay at N+k be, in minutes?"**.
They are compared with the baseline **"the delay will not change"**.

At every horizon k = 1…10 the result is the same: the models are **worse than the baseline on MAE**
(+5…7%) and only slightly better on RMSE (−2…5%). Details are in [horizons.md](horizons.md).

## 2. Where the error is

Most hops are calm: on 78% of hops (k = 1) the delay changes by at most 0.5 min. The error of the
baseline comes almost entirely from a few hops where the delay suddenly **grows**:

| Event between N and N+k | k = 1: share of hops | k = 1: share of baseline MSE | k = 3 | k = 5 | k = 10 |
|---|---|---|---|---|---|
| delay grows by ≥ 3 min | 1.2% | **76%** | 5.6% | 9.7% | 17.3% |
| delay grows by ≥ 5 min | 0.55% | 74% | 2.9% | 5.3% | 10.1% |
| delay grows by ≥ 10 min | 0.16% | 69% | 1.0% | 1.9% | 4.0% |
| train becomes late (< 6 → ≥ 6 min) | 0.60% | 54% | 2.7% | 4.6% | 8.4% |
| train recovers ≥ 3 min | 0.77% | 15% | 3.2% | 5.1% | 8.1% |

(k = 3, 5, 10 columns: share of hops. Fit and validation days together.)

**1.2% of hops cause three quarters of the squared error.** A regression model spends almost all of
its effort on the other 99%, where the baseline is already almost exact. The useful information is in
the rare growth events.

## 3. Can the growth events be predicted?

For every event a classifier was trained on the fit days and evaluated on the validation day
(exploratory: scikit-learn `HistGradientBoostingClassifier`, the same features as the regression,
see [features.md](features.md)). It was compared with the best **simple rule**, a single
feature used as a risk score. For growth events this is almost always `edge_share_gain_3min`:
"on this segment trains often lose 3+ minutes".

How to read the metrics:

- **ROC-AUC**: how well the model ranks risky trains above safe ones. 0.5 = coin, 1 = perfect.
- **PR-AUC**: the same, but for rare events. A random guess gets PR-AUC equal to the event rate,
  so it must be compared with the rate and with the rule.
- **Precision at 30% recall**: if we want to catch 30% of the events, which share of the alarms is right.

| k | Event: delay grows by | Rate | ROC-AUC | PR-AUC model | PR-AUC rule | Precision at 30% recall |
|---|---|---|---|---|---|---|
| 1 | ≥ 3 min | 1.4% | 0.91 | 0.21 | 0.19 | 27% |
| 1 | ≥ 5 min | 0.65% | 0.92 | 0.13 | 0.13 | 18% |
| 3 | ≥ 3 min | 6.2% | 0.82 | **0.29** | 0.23 | 36% |
| 3 | ≥ 5 min | 3.5% | 0.82 | **0.19** | 0.15 | 24% |
| 3 | ≥ 10 min | 1.3% | 0.79 | 0.069 | 0.070 | 9% |
| 3 | ≥ 15 min | 0.7% | 0.81 | 0.041 | 0.034 | 6% |
| 5 | ≥ 3 min | 10.5% | 0.78 | **0.33** | 0.27 | 40% |
| 5 | ≥ 5 min | 6.3% | 0.77 | **0.24** | 0.18 | 29% |
| 5 | ≥ 10 min | 2.4% | 0.77 | 0.100 | 0.084 | 13% |
| 5 | ≥ 15 min | 1.4% | 0.76 | 0.049 | 0.049 | 7% |
| 10 | ≥ 3 min | 18.2% | 0.74 | 0.40 | 0.34 | 47% |
| 10 | ≥ 5 min | 11.5% | 0.74 | 0.29 | 0.23 | 35% |

Findings:

1. **There is a real signal.** ROC-AUC is 0.74–0.92, and PR-AUC is 2–21 times the event rate.
2. **Growth by 3+ or 5+ minutes: the model beats the simple rule** by 20–30% on PR-AUC for
   k = 3…10. At k = 1 the model is barely better than the rule.
3. **Growth by 10+ or 15+ minutes: the model is not better than the rule**, and only 6–13% of the
   alarms would be right. A likely reason (not checked: the data has no causes of delays) is that
   such jumps come from breakdowns, accidents or waiting for another train.
4. Much of the predictable part is **systematic**: a single feature, the share of trains that lost
   time on this segment on earlier days, is already a strong rule. A possible explanation, which we
   cannot check with this data, is a timetable that is too tight on some segments.

## 4. Does "how much" matter? The 6-minute threshold

A fixed threshold mixes small and large delays. Example: "the train becomes late (≥ 6 min) at N+3".
For the trains where this happened (23,329 rows, fit and validation days), the delay at N+3 was:

| Delay at N+3 | Share |
|---|---|
| 6–10 min | **67%** |
| 10–15 min | 18% |
| 15–30 min | 11% |
| 30+ min | 4% |

Predictability falls with the size of the jump. For trains that are on time now (< 6 min), k = 3
(exploratory classifier, validation day):

| Question: delay at N+3 will be … | Rate | ROC-AUC |
|---|---|---|
| ≥ 6 min | 3.5% | 0.85 |
| ≥ 10 min | 1.2% | 0.82 |
| ≥ 15 min | 0.6% | 0.79, but PR-AUC only 0.023 |
| ≥ 30 min | 0.2% | **0.52 = coin** |

Large delays are mostly a **continuation of an existing delay**, not a sudden jump
(k = 3, fit and validation days):

| Now at N | At N+3: < 6 min | 6–15 | 15–30 | 30+ |
|---|---|---|---|---|
| on time (< 6 min) | 96.9% | 2.6% | 0.3% | 0.1% |
| already late (≥ 6 min) | 10.5% | 53.8% | 22.1% | **13.6%** |

For a train that is already late, its current delay already predicts the future delay well,
and that is the baseline.

A fixed absolute threshold also means different things for different trains. So the new framing asks
about the **change** of the delay, which works the same for a train that is 2 min late and one that
is 25 min late.

## 5. New framing

**Situation.** A train leaves stop N. Its current delay is known, everything before N is known,
and after N only the timetable is known.

**Question.** *Will the delay of this train grow over the next k stops, and by how much?*

**Answer: two parts.**

1. **Expected delay at N+k, in minutes = the current delay** (the baseline). The regression showed
   that this can hardly be improved on average.
2. **Risk of growth: probability that the delay grows by**
   - **≥ 3 min** (main output),
   - **≥ 5 min**.

   These are two binary classifiers (or one model with cumulative classes). Categories +10 and more
   are **not** given as a forecast, because the model is not better than a simple rule there (section 3).

Illustration (made-up numbers):

> Now +4 min. At the stop 3 stations ahead: expected about +4 min.
> Risk of losing 3+ more minutes: 40% (high: trains often lose time on this segment);
> 5+ minutes: 20%.

**Horizon.** k = 3 as the main option: events are frequent enough (6% for +3 min), the model
clearly beats the rule, and a forecast three stops ahead is useful for passengers. k = 1 is too short
(the rule is almost as good), and with k = 10 half of the data is lost (see [horizons.md](horizons.md)).

**What the model is for.** A ranked list of "trains at risk", for example on the dashboard,
**not** a promise that a given train will be late. With 30% of the events caught, about one alarm in
three is right (k = 3, +3 min).

## 6. How to evaluate the new task

- **Main metric: PR-AUC**, because the events are rare. Also report precision at a fixed recall
  (for example 30%), which answers "how many alarms are right".
- **Baselines** (the model must beat them):
  - a random guess: PR-AUC = event rate;
  - the best single-feature rule: `edge_share_gain_3min`, the share of trains that lost 3+ min on
    this segment on earlier days;
  - for the "becomes late" variant also the current delay as the risk score.
- Accuracy is useless here: "nothing will happen" is right 94% of the time at k = 3.
- The minute forecast (part 1 of the answer) is still evaluated with MAE/RMSE against the baseline.

## 7. Limitations

- **One validation day.** Differences of a few percent can be noise. Before final conclusions,
  check on more days, for example with a rolling split by day.
- **Exploratory check.** The classifiers in sections 3 and 4 were trained with scikit-learn
  (`HistGradientBoostingClassifier`) only to check quickly whether the question can be answered.
  The MLlib models built afterwards confirm it: for k = 3, growth ≥ 3 min, MLlib GBT reaches
  PR-AUC 0.287 on the validation day (0.29 here) and 0.285 on the test days
  ([classifiers.md](classifiers.md)).
- **No hyperparameter tuning.** No class weights either, on purpose: they would make the predicted
  probabilities too high.
- **No data about causes** (breakdowns, works, weather alerts), so large sudden jumps stay
  unpredictable with this data.
- The 6-minute threshold follows the punctuality definition used in Poland (delay up to 5 min 59 s
  counts as on time). The source should be confirmed for the report.

## 8. Status

1. ✅ Label "growth ≥ 3 / 5 min": computed in `src/models/classification/train_classifiers.py` from the existing target,
   no new column in the features.
2. ✅ MLlib classifiers (Logistic Regression, Random Forest, GBT) for k = 1, 2, 3, 5, 10, without
   class weights (see section 7).
3. ✅ Evaluation with PR-AUC, ROC-AUC, precision at 30% recall and calibration against a random
   guess and five simple rules; final check of k = 3 GBT on the test days, again with 66 days of data
   (29 Nov – 2 Dec: +27% PR-AUC over the best rule for growth ≥ 3 min).
   Results: [classifiers.md](classifiers.md).
4. ✅ Show the risk on the dashboard: the live tab lists the trains with the highest risk of growth
   (README, steps 11–12).
