# Prediction horizon: next stop (N+1) or several stops ahead (N+k)?

## Question

The first models predict the arrival delay at the **next** stop only (N → N+1).
On the validation day (first run, `src/models/regression/train_models.py`) they did not beat the simplest forecast,
*"the delay will not change"* (the **baseline**):

| Model | MAE, min | RMSE, min |
|---|---|---|
| Baseline | **0.398** | 2.017 |
| Linear Regression | 0.446 | **1.928** |
| Random Forest | 0.418 | 1.939 |
| GBT | 0.461 | 2.226 |

The reason: on about **78% of hops the delay changes by at most 0.5 min**. There the baseline is
almost exact (MAE 0.009 min), while every regression model predicts a small change and
loses a little. On the hops where the delay does change, the models are 10–14% better than the
baseline, but these hops are too few to win on average.

Over several stops the delay changes more often and by more minutes. So the baseline should be
weaker, and the model has more to win. A forecast for a stop further ahead is also more useful
for a passenger. **We check for which horizon k the model gains the most over the baseline.**

## Method

One row of the data is now **stop N of a trip → arrival delay at stop N+k**.
The model is still used at the moment the train leaves N. The rest of the pipeline is unchanged,
so the horizons can be compared directly. Horizons compared: **k = 1, 2, 3, 5, 10**.
k = 1 is the original task and is rebuilt with the same code as a control.

### What changes in the data

| Part | k = 1 (before) | k > 1 |
|---|---|---|
| Pairs (`build_pairs.py --horizon k`) | stop N and N+1 | stop N and N+k; **all stops between them must be in the data**, otherwise the row is dropped |
| Target `target_next_arrival_delay_min` | arrival delay at N+1 | arrival delay at N+k (name kept, so the other scripts work unchanged) |
| Baseline | delay at N+1 = current delay at N | delay at N+k = current delay at N |
| Rows | ~1.32 M pairs | fewer: the last k stops of each trip have no target, and a missing stop anywhere in the chain removes the row |

Pairs with a complete chain in `model_stops` (before removing rows without a target):

| k | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| pairs | 1,321,311 | 1,237,026 | 1,155,234 | 997,274 | 664,198 |

A trip has 17 stops on average (median 15), so even k = 10 keeps half of the data.

### What changes in the features

`build_features.py` is **not changed**: every feature is computed from the pair
"current stop → target stop", so with k > 1 it describes the segment N → N+k:

| Feature | Meaning with k > 1 |
|---|---|
| `next_station_id` | station of stop N+k |
| `scheduled_travel_min` | planned time from leaving N to arriving at N+k, **including the planned stops in between** |
| `edge_recent_trains`, `edge_recent_delay_change` | other trains that already arrived at N+k from N in the last hour, and how many minutes they lost on this segment |
| `edge_history_hops`, `edge_typical_delay_change`, `edge_share_gain_3min` | how the segment N → N+k usually behaves on earlier fit days. Fewer trains share a longer segment, so this history is sparser |
| `stops_to_end` | still counted from N; now always ≥ k |
| all features about stop N and earlier (delays, trip history, weather at N, station load, time) | unchanged |

The rules against leaking the target stay the same: other trains count only if they arrived at
N+k **before** our train leaves N, and segment history uses only days before the row's day and
up to the last fit day.

### Training and evaluation

For every k: the same three models (Linear Regression, Random Forest, GBT) with the same
hyperparameters as for N+1. They predict the **change** of the delay, and the forecast is
current delay + predicted change. Split by date from `src/common/split_dates.py`, as it was at the
time: fit 17–24 Nov, validation 25 Nov, test 26–28 Nov (**not used here**). A rerun with the split of
3 Dec is at the end: [Rerun on the new split](#rerun-on-the-new-split-3-dec). `train_models.py --input` drops the test
days itself, the same rule as in `notebooks/split_train_test.ipynb`.

**How to compare horizons.** The error in minutes always grows with k, because the further stop is
harder to predict, so MAE at k = 5 cannot be compared with MAE at k = 1. Each model is compared with
the **baseline of the same k**, in percent: `(model − baseline) / baseline`. Minus means
the model is better.

### Limitations

- Validation is **one day** (25 Nov). Differences of a few percent can be noise.
- The rows differ between horizons: with larger k, short trips and trips with gaps drop out,
  so longer trains have more weight.
- The hyperparameters were not tuned for any k.
- One model is trained per k. A single model for all horizons (k as a feature) is not tested here.

## How to run

The containers must be up, and `clean_data.py` must be done (`data/clean/model_stops.parquet`).
The main pipeline in `data/clean/` and `data/model/` is not changed; every k writes into
`data/horizons/k<k>/`.

```bash
bash scripts/run_horizons.sh          # k = 1 2 3 5 10, about 10-15 min per k
python src/models/regression/summarize_horizons.py      # on the host (.venv): writes the tables below
```

## Results

_The tables below are from the split before 3 Dec (validation 25 Nov); the text of this document describes them. `data/horizons/` now holds the rerun of 3 Dec, so running `summarize_horizons.py` again would put the new numbers here: see [Rerun on the new split](#rerun-on-the-new-split-3-dec)._

<!-- RESULTS:START -->
_Generated by `src/models/regression/summarize_horizons.py` on 2026-12-01 15:58 UTC. Validation day(s) only; the test days were not used._

### Data per horizon

| k | Fit rows | Validation rows | Hops with change ≤ 0.5 min | Mean abs. change, min | Baseline MAE | Baseline RMSE |
|---|---|---|---|---|---|---|
| 1 | 885,291 | 114,921 | 77.8% | 0.40 | 0.398 | 2.017 |
| 2 | 828,861 | 107,636 | 64.9% | 0.79 | 0.788 | 3.186 |
| 3 | 774,089 | 100,552 | 56.7% | 1.13 | 1.127 | 4.039 |
| 5 | 668,290 | 86,820 | 46.6% | 1.73 | 1.729 | 5.393 |
| 10 | 445,071 | 57,770 | 35.7% | 2.87 | 2.867 | 7.758 |

### All models

| k | Model | MAE | RMSE | R² | MAE vs baseline | RMSE vs baseline |
|---|---|---|---|---|---|---|
| 1 | Linear Regression | 0.446 | 1.928 | 0.9813 | +12.1% | -4.4% |
| 1 | Random Forest | 0.420 | 1.942 | 0.9810 | +5.4% | -3.7% |
| 1 | GBT | 0.467 | 2.249 | 0.9745 | +17.4% | +11.5% |
| 2 | Linear Regression | 0.852 | 3.081 | 0.9532 | +8.1% | -3.3% |
| 2 | Random Forest | 0.837 | 3.116 | 0.9522 | +6.2% | -2.2% |
| 2 | GBT | 0.841 | 3.090 | 0.9530 | +6.7% | -3.0% |
| 3 | Linear Regression | 1.206 | 3.911 | 0.9263 | +7.0% | -3.2% |
| 3 | Random Forest | 1.266 | 4.071 | 0.9202 | +12.3% | +0.8% |
| 3 | GBT | 1.226 | 3.997 | 0.9230 | +8.7% | -1.0% |
| 5 | Linear Regression | 1.834 | 5.214 | 0.8751 | +6.1% | -3.3% |
| 5 | Random Forest | 1.824 | 5.234 | 0.8742 | +5.5% | -2.9% |
| 5 | GBT | 1.885 | 5.656 | 0.8531 | +9.0% | +4.9% |
| 10 | Linear Regression | 3.038 | 7.463 | 0.7720 | +6.0% | -3.8% |
| 10 | Random Forest | 3.005 | 7.412 | 0.7751 | +4.8% | -4.5% |
| 10 | GBT | 3.010 | 7.476 | 0.7712 | +5.0% | -3.6% |

Minus = the model is better than the baseline.

### Best model per horizon

| k | Best model (by MAE) | MAE vs baseline | RMSE vs baseline | Beats baseline on MAE | Beats baseline on RMSE |
|---|---|---|---|---|---|
| 1 | Random Forest | +5.4% | -3.7% | no | yes |
| 2 | Random Forest | +6.2% | -2.2% | no | yes |
| 3 | Linear Regression | +7.0% | -3.2% | no | yes |
| 5 | Random Forest | +5.5% | -2.9% | no | yes |
| 10 | Random Forest | +4.8% | -4.5% | no | yes |

### MAE on hops where the delay stayed the same (|change| ≤ 0.5 min) and changed

| k | Baseline MAE, unchanged | Linear Regression MAE, unchanged | Random Forest MAE, unchanged | GBT MAE, unchanged | Baseline MAE, changed | Linear Regression MAE, changed | Random Forest MAE, changed | GBT MAE, changed |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.009 | 0.131 | 0.090 | 0.156 | 1.761 | 1.552 | 1.574 | 1.557 |
| 2 | 0.009 | 0.214 | 0.194 | 0.248 | 2.230 | 2.033 | 2.028 | 1.939 |
| 3 | 0.010 | 0.295 | 0.394 | 0.410 | 2.590 | 2.398 | 2.408 | 2.294 |
| 5 | 0.009 | 0.484 | 0.531 | 0.641 | 3.230 | 3.013 | 2.954 | 2.971 |
| 10 | 0.008 | 0.929 | 1.048 | 1.116 | 4.458 | 4.211 | 4.094 | 4.063 |
<!-- RESULTS:END -->

## Conclusions

1. **The baseline does get weaker with k, as expected.** The share of hops where the delay stays
   the same falls from 78% (k = 1) to 36% (k = 10), and the baseline MAE grows from 0.40 to 2.87 min.
2. **But the models do not gain more over it.** At every horizon all models are **worse than the
   baseline on MAE** (best model +4.8% … +7.0%) and **slightly better on RMSE** (−2.2% … −4.5%).
   There is no clear trend with k: the differences between horizons are 1–2 percentage points,
   which is within the noise of one validation day. The k = 1 control reproduces the first run.
3. **Why: the models never predict "no change".** On hops where the delay really stays the same,
   the baseline is almost exact (MAE ≈ 0.01 min), while the models predict a small change, and that
   error grows with k (lowest among the models: 0.09 min at k = 1, 0.93 min at k = 10). On hops where
   the delay changes, the models are 5–12% better than the baseline at every k, but this does not
   make up for the loss on the unchanged hops. Example, k = 10, Random Forest: the unchanged hops
   (36%) add about +0.37 min to the MAE, the changed hops (64%) take away about −0.23 min.
4. **The cause is the loss function, not the horizon.** All three models minimise the *squared*
   error, so they predict the *average* change of delay for similar trains. Because of rare large
   delays this average is above zero, even when for most such trains the delay does not change
   (the *median* change is 0). The squared error is exactly what RMSE measures, so the models win
   on RMSE and lose on MAE at every k.

**Decision.** A longer horizon alone does not make the regression beat the baseline.
The options at this point were a loss that matches MAE (`GBTRegressor(lossType="absolute")`,
`LinearRegression(loss="huber")`) or a two-step model. Before improving the regression, we checked
whether it answers the right question at all ([problem_framing.md](problem_framing.md)):

- the minute forecast stays the baseline: the current delay;
- the model answers a new question instead: **the chance that the delay grows by ≥ 3 (or 5) minutes
  by stop N+k**. This classifier beats the best simple rule at every horizon, and for k = 3 also on
  the test days ([classifiers.md](classifiers.md)).

The regression results above stay as the reason for this change. The features of every horizon built
here (`data/horizons/k<k>/features.parquet`) are reused by the classifiers.

## Rerun on the new split (3 Dec)

After 29 Nov – 1 Dec were added, the split was moved to fit 17–25 Nov, validation 26–28 Nov
([decisions.md](decisions.md#why-these-dates)), and the regression was run again for every k with the
same parameters. The picture is the same: on MAE every model is worse than the baseline at every k,
on RMSE the best model is a little better.

| k | Baseline MAE, min | Best model on MAE | MAE vs baseline | Best model on RMSE: RMSE vs baseline |
|---|---|---|---|---|
| 1 | 0.368 | Random Forest, 0.388 | +5.6% | GBT, −7.3% |
| 2 | 0.743 | GBT, 0.788 | +6.0% | Linear Regression, −4.2% |
| 3 | 1.068 | Random Forest, 1.134 | +6.2% | Linear Regression, −3.5% |
| 5 | 1.628 | GBT, 1.688 | +3.7% | Linear Regression, −4.0% |
| 10 | 2.671 | GBT, 2.766 | +3.6% | Random Forest, −5.7% |

Validation is now three days, 26–28 Nov. The numbers are in `data/horizons/k<k>/model/validation_metrics.json`.

## Rerun with 66 days (3 Dec, k = 3 only)

With 66 days of data (28 Sep – 2 Dec) the split is fit 28 Sep – 18 Nov, validation 19–28 Nov
([decisions.md](decisions.md#why-these-dates)). The regression was run again only for k = 3, with the same
parameters (4,945,342 fit rows, 953,954 validation rows). The picture does not change:

| Model | MAE, min | MAE vs baseline | RMSE, min | RMSE vs baseline |
|---|---|---|---|---|
| Baseline "the delay will not change" | 1.037 | | 3.733 | |
| Random Forest | 1.079 | +4.0% | 3.614 | −3.2% |
| GBT | 1.084 | +4.5% | 3.571 | −4.3% |
| Linear Regression | 1.123 | +8.3% | 3.626 | −2.9% |

The other horizons were not run again with 66 days.
