# Changelog

Changes of the data, the split and the model, with their effect. Earlier work is described in
[docs/](docs/) and in the git history.

## 2026-12-15: unused code removed

### Code
No change of the data, the models or the metrics.
- `train_classifiers.py`: `--class-weight`, `--recall`, `--lr-max-iter`, `--lr-reg-param`, `--rf-num-trees`,
  `--rf-max-depth` and `--max-bins` are removed. Every saved run used their defaults, which are now constants.
  `classifier_metrics.json` no longer has `class_weight` and `weights`. The options of the
  [parameter search](docs/classifiers.md#parameter-search-3-dec) stay.
- `train_models.py`: the parameters of the three models are constants (`PARAMETERS`), not options.
- `analyze_model_errors.py` is deleted: no step used it.
- `clean_data.py`, `build_pairs.py`: `--master` is removed; like the other scripts they read `SPARK_MASTER`.
  In `clean_data.py` a step that was written twice is there once.
- `feature_importance.py` uses `prepare_features` of `preprocessing.py` instead of its own copy.
- `requirements.txt`: packages that no code imports are removed (`gtfs-realtime-bindings`, `requests`,
  `matplotlib`, `seaborn`, `python-dotenv`).

### Corrected in the docs
- The final check for growth ≥ 5 min was finished on 4 Dec (GBT 0.230, rule 0.168: +37%), but the README and
  `docs/classifiers.md` still said that it was missing. The streaming scorer and the Model tab use it.

## 2026-12-14: feature importance on 66 days

### Code
- `src/models/classification/feature_importance.py` now uses a sample of about 100,000 validation rows
  (`SAMPLE_ROWS`). The driver holds `BATCH_SIZE` shuffled copies of the rows at once: 8 copies of 100,000 rows is
  the size of the earlier run that worked, and the 942,559 rows of the 10 validation days would need about
  ten times more memory. The sample takes the same share of every day, and the rows are picked by a hash
  of their key, so every run and every threshold uses the same rows. The output gets `sample_rows` and
  `validation_rows_all`.
- The same script now stops before any work when the model of a threshold in `--thresholds` is missing.
  Before, it failed only after the first threshold, without saving anything.
- Only three options are left: `--input`, `--model-dir` and `--thresholds`. The sample size, the batch size
  and the seed are constants in the script. `--model` (always GBT), `--repeats` (always 1),
  `--no-permutation` and `--output` were not used and are removed; the output no longer has `repeats`
  and `pr_auc_drop_std`.

### Results
- **GBT trained again, for the feature importance**: k = 3, growth ≥ 3 min, depth 7, 100 iterations, on
  the features without the duplicate trains
  ([decision 7](docs/decisions.md#7-reissued-duplicate-trips-with-different-trip_id-are-quarantined-in-clean_datapy))
  and with the current split: fit 28 Sep – 18 Nov (4,917,935 rows), validation 19–28 Nov (942,559 rows).
  The models in `classifier/` could not be used: they were trained on 17–25 Nov, which are now partly
  validation days. On the validation days GBT has PR-AUC **0.306**, the rule 0.256: **+20%**, better on
  each of the 10 days (+12% … +43%). Training took 55 min. Saved in `data/horizons/k3/classifier_dedup/`.
- **Feature importance** on 100,000 of the validation rows (161 s): shuffling the segment history costs
  **59%** of the PR-AUC (2 Dec: 48%), `edge_share_gain_3min` alone 57%; then the current delay 13%,
  the route 12%, the trip history 8% and the timetable pace 8%. The weather gives about 0, but the fit
  days had almost no snow (snow on the ground for 0.6% of the rows, 19% on the validation days), so the
  model could not learn it. Details: [classifiers.md](docs/classifiers.md#feature-importance-on-66-days-14-dec).

### Not done yet
- The dashboard still reads `classifier/`: its Model tab shows the importance of 2 Dec.
- Growth ≥ 5 min: there is no model in `classifier_dedup/`, so its importance is still the one of 2 Dec.

## 2026-12-04: 66 days of data, final check on the test days

### Data
- New raw data: **28 Sep – 2 Dec 2026, 66 days** (`data/dirty/pl-polish-trains-TripUpdate-<date>.parquet`,
  94 MB). It replaces the 15 files `date=<date>.parquet` (17 Nov – 1 Dec); a copy of them is kept locally
  in `data/archive/dirty_15days/` (not in git).
- Step 3: 7,824,418 raw rows → **7,780,489 clean stops** (43,929 rows with conflicting versions set aside,
  no exact duplicates). Pairs (k = 1): **7,199,845**. Features for k = 3: **6,296,169** rows.
- Weather and station coordinates downloaded again for all 66 days.
- Built again: `data/clean/` (k = 1) and `data/horizons/k3/`. `data/horizons/k1`, `k2`, `k5` and `k10`
  still hold the 15 days.
- **The same train under two numbers.** On a few days the source publishes some trains twice, with
  another `trip_id`: the same stops, the same timetable, (almost) the same delays. 1,853 of 461,688 trains
  (0.4%), almost all on 29 Nov (8.7% of the trains), 21 Nov (7.6%), 16 Nov (7.2%) and 13 Oct (2.7%),
  for every carrier. They are not removed yet; the final check does not change without them
  ([L3](docs/decisions.md#l3-some-trains-appear-twice-under-another-trip_id)).

### Split
- `src/common/split_dates.py`: `VALIDATION_START` 26 Nov → **19 Nov**. Now **fit 28 Sep – 18 Nov (52 days),
  validation 19–28 Nov (10 days), test 29 Nov – 2 Dec (4 days)**: 78.6% / 15.2% / 6.2% of the pairs (k = 1).
  The test days are the unused test days of 3 Dec plus the new 2 Dec
  ([decisions.md](docs/decisions.md#why-these-dates)).

### Code
- `src/models/classification/train_classifiers.py` ran out of memory on 66 days
  (`Java heap space`, then executors killed). The rows are now split into parts of 25,000 rows, and the fit
  and evaluated rows are cached on disk instead of in memory
  ([decision 6](docs/decisions.md#6-classifier-rows-are-split-into-small-parts-and-cached-on-disk)).
  Training ran with 10 GB for Docker; the demo needs 6 GB (README, step 11).
- `scripts/pack_demo.sh`: packs the code and the results the demo reads, to show the demo on another
  computer without training (README, [Demo on another computer](README.md#demo-on-another-computer-no-training)).

### Results
**Final check on the test days** (k = 3, growth ≥ 3 min), run once. GBT with depth 7 and 100 iterations
(the winner of the search of 3 Dec), trained on 28 Sep – 28 Nov (5,899,296 rows), evaluated on
29 Nov – 2 Dec (392,207 rows, 5.85% events):

| | PR-AUC | ROC-AUC | Right alarms at 30% recall |
|---|---|---|---|
| Random guess | 0.059 | 0.500 | 5.9% |
| Rule `edge_share_gain_3min` | 0.246 | 0.795 | 29.6% |
| **GBT** | **0.314** | **0.838** | **39.2%** |

- **+27% PR-AUC over the rule** (+0.068, 95% interval [+0.062, +0.074]), better on each of the 4 days
  (+23% … +32%). With 15 days the same settings gave +20% on the validation days 26–28 Nov. These are
  other days, so the two numbers cannot be compared directly.
- The chances are honest from 5% to 50% (at most 1.1 points from the real frequency). The lowest group is
  still too high (predicted 1.6%, real 0.7%). Brier score 0.047.
- Details: [classifiers.md](docs/classifiers.md#final-check-on-the-test-days-29-nov--2-dec).
- **Growth ≥ 5 min was not checked**: the run was stopped while it trained that model. The script writes
  `test_metrics.json` only at the end of a run, so for ≥ 3 min it was rebuilt from the saved predictions
  with the script's own metric functions (the same numbers as printed by the run).
- Regression of the delay (k = 3, validation 19–28 Nov): still worse than "the delay will not change" on MAE
  (best: Random Forest, 1.079 vs 1.037 min, +4.0%), a little better on RMSE (GBT, −4.3%).

### Demo
- The streaming scorer uses the new model for growth ≥ 3 min (`data/horizons/k3/classifier_test/`) and,
  for ≥ 5 min, the model of 3 Dec (`classifier/`: 15 days, depth 5, 50 iterations). The two models come
  from different runs, so for about half of the trains the chance of ≥ 5 min is higher than the chance of
  ≥ 3 min. This happens mostly at chances of 2–5%; among the 50 riskiest trains it happened once in a
  test run. With two models of one run it was 1% of the rows.
- The Model tab of the dashboard shows the new check for growth ≥ 3 min. For ≥ 5 min it shows
  "Brak wyników". The horizons and the feature importance there are still from 15 days.
- The checks of the old split (`classifier_test/`, `classifier_test_upgrade/`, test 26–28 Nov) moved to
  `data/archive/before_66days/` (local).

### Not done yet
- Final check for growth ≥ 5 min (step 10 with `--thresholds 5`, about 2–3 hours with 10 GB for Docker).
  It writes `test_metrics.json` again with only ≥ 5 min, so keep the ≥ 3 min block and merge them.
  Then the scorer uses two models of one run.
- Step 9 (`run_classifiers.sh`) and the horizons (`run_horizons.sh`) on 66 days. The run of step 9 was
  stopped (out of memory, then out of disk space). The tables in `docs/classifiers.md` are still from
  15 days, but that run overwrote the Logistic Regression and Random Forest of `classifier/grow_3min/`.
- Remove the duplicate trains in `clean_data.py`, then run all steps again.
- Still open from 3 Dec: depth 7 and 100 iterations as the defaults, calibration of the lowest chances,
  feature importance on the new validation days.

## 2026-12-03: new split, more data, GBT parameter search

### Data
- Raw data for **29 Nov – 1 Dec 2026** (`data/dirty/`): 15 days in total, 1,654,171 pairs (k = 1).
- Weather and station coordinates downloaded again up to 2 Dec (`data/weather/`). The weather of
  17–28 Nov did not change; 29 Nov got the final values instead of the preliminary ones.
  One station (Stara Łubianka) is no longer found in OpenStreetMap.

### Split
- `src/common/split_dates.py`: **fit 17–25 Nov, validation 26–28 Nov, test 29 Nov – 1 Dec**
  (before: fit 17–24 Nov, validation 25 Nov, test 26–28 Nov). The old test days had been used twice,
  and one validation day was too noisy to compare model settings.
  Why: [decisions.md](docs/decisions.md#why-these-dates).
- All steps run again for k = 1, 2, 3, 5, 10: clean data, pairs, features, split notebook,
  classifiers, regression. The results of the old split are kept locally in
  `data/archive/split_val_2026-11-25/` (not in git).

### Code
- `src/models/classification/train_classifiers.py`: new options for the parameter search, off by default:
  `--gbt-subsampling-rate`, `--gbt-feature-subset`, `--date-half-life` (recent days count more),
  `--seed`. With the defaults the model is the same as before (checked: identical PR-AUC).

### Results (k = 3, PR-AUC on 26–28 Nov; growth ≥ 3 min / ≥ 5 min)
- **New reference**, GBT depth 5, 50 iterations: 0.302 / 0.221, **+16% / +25%** over the best rule,
  better on each day and at every horizon. One validation day (25 Nov) had shown +31% / +34%.
- **One more day of data** (fit up to 25 Nov instead of 24 Nov): **+3% / +8%**.
- **Parameter search**, details in [classifiers.md](docs/classifiers.md#parameter-search-3-dec):

  | Tried | Effect | Kept |
  |---|---|---|
  | Depth 7 instead of 5 | +0.0065 | yes |
  | 100 iterations instead of 50 | +0.0048 on top | yes |
  | Depth 6; depth 9 | noise; worse than 7 | no |
  | 200 iterations, step 0.05 | noise, 2.4 times slower | no |
  | 70% of the rows per tree | −0.0039 | no |
  | At least 100 rows per leaf | noise | no |
  | Random part of the features per split (sqrt, 0.5) | noise, depends on the seed | no |
  | Higher weight for recent days | −0.006 … −0.007 | no |
  | Average of GBT and Random Forest | no gain | no |
  | 8 Spark cores instead of 4 | not faster, model shifts by −0.002 | no |

  Winner **depth 7, 100 iterations**: 0.3015 → **0.3128** (+3.7%) / 0.2210 → **0.2262** (+2.4%),
  **+20% / +28%** over the rule. It was chosen out of 13 variants on these days, so the gain is a
  little optimistic.

### Not done yet
- Make depth 7 and 100 iterations the defaults after checking them for every k (the tables in
  `docs/classifiers.md` still use depth 5, 50 iterations).
- Calibration of the probabilities: the lowest chances are too high (predicted 3.3%, really 1.6% at k = 3).
- Feature importance (`feature_importance.py`) on the new validation days: `data/horizons/k3/classifier/feature_importance_gbt.json`
  and its table in `docs/classifiers.md` are still from the old split.
- Final check on the test days 29 Nov – 1 Dec, once. The dashboard and the streaming scorer still use
  the model of the old split (`data/horizons/k3/classifier_test_upgrade/`).
