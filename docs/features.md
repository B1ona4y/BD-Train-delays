# Features for the model

This page is for whoever writes the model. It describes what one row of the data is,
what every feature means, when it is empty, and what to watch out for.
How to create the data is in the [README](../README.md); why things were done this way
is in [decisions.md](decisions.md).

Contents:
1. [What one row is](#1-what-one-row-is)
2. [Files and how to read them](#2-files-and-how-to-read-them)
3. [Target and the baseline to beat](#3-target-and-the-baseline-to-beat)
4. [Train, validation and test](#4-train-validation-and-test)
5. [All features](#5-all-features)
6. [Empty values](#6-empty-values)
7. [Rules: what the model may not see](#7-rules-what-the-model-may-not-see)
8. [Things to watch out for](#8-things-to-watch-out-for)
9. [A Pipeline to start from](#9-a-pipeline-to-start-from)

## 1. What one row is

**One row is one hop of one train: it leaves stop N and arrives at the next stop N+1.**
The model is used at the moment the train leaves N and predicts the arrival delay at N+1.

```
         stop N-3 ... stop N-1        stop N                 stop N+1
past:    delays of this train   |  arrival + departure  |   ← we predict the arrival delay here
                                |  delay are known      |
```

So everything about stop N and earlier is known, and about stop N+1 only the timetable is known.
All features follow this rule (see [section 7](#7-rules-what-the-model-may-not-see)).

A row exists only if N and N+1 are true neighbours in the timetable (`stop_sequence` N and N+1,
no stop missing in between) and the arrival delay at N+1 is known. Cancelled trips, skipped
stops and delays that are not from the live feed were removed earlier, in `clean_data.py`.

This describes the default horizon k = 1. `build_pairs.py --horizon k` builds rows N → N+k
instead; then "next" in column names means stop N+k. See [horizons.md](horizons.md).

The key of a row is `service_date` + `trip_id` + `stop_sequence`.

## 2. Files and how to read them

All files are in `data/clean/` (container path `/opt/project/data/clean/`):

| File | Created by | What it is |
|---|---|---|
| `features.parquet` | `src/etl/build_features.py` (step 5) | all rows: features + target |
| `train.parquet` | `notebooks/split_train_test.ipynb` (step 6) | fit + validation days |
| `test.parquet` | `notebooks/split_train_test.ipynb` (step 6) | test days, only for the final check |

Work with `train.parquet` and `test.parquet`, so every model uses exactly the same rows.

The lists of columns are defined in `src/etl/build_features.py`. Import them instead of typing
the names again (`src` is on the Python path of the Jupyter container):

```python
from etl.build_features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, FEATURES, TARGET
from common.split_dates import VALIDATION_START, TEST_START
```

Columns of the files:

| Columns | Count | Use |
|---|---|---|
| `CATEGORICAL_FEATURES` | 6 | features, text |
| `NUMERIC_FEATURES` | 44 | features, numbers |
| `TARGET` = `target_next_arrival_delay_min` | 1 | what we predict |
| `service_date`, `trip_id`, `target_outlier` | 3 | **not** features (see below) |

## 3. Target and the baseline to beat

`target_next_arrival_delay_min`: the arrival delay at stop N+1, in minutes
(negative = the train came early). It comes from the live data of the carriers.
With `build_pairs.py --horizon k` it is the arrival delay at stop N+k ([horizons.md](horizons.md)).
The classifiers have no column of their own: `src/models/classification/train_classifiers.py` computes their label from
this target, "the delay grows by ≥ 3 (or 5) min" = target − current delay ≥ 3 ([classifiers.md](classifiers.md)).

The simplest possible forecast is **"the delay will not change"**: the arrival delay at N+1
equals the departure delay at N (`departure_delay_min`). Most hops are short and the delay
really changes little: this baseline is within 1 minute of the target for **94.5%** of the rows.
On the validation days its MAE is about 0.37 minutes. **A model is useful only if it
beats this baseline on the validation days.** Compute the baseline with the same metric (MAE, RMSE)
on the same rows as the model.

Because the delay changes little, it may be easier to predict the **change** instead:
`target - departure_delay_min`, and then add `departure_delay_min` back.
When `departure_delay_min` is empty (0.3% of rows), use `arrival_delay_min` instead;
with this rule the baseline exists for every row.

`target_outlier` is `true` when the target is more than 60 minutes away from zero
(early or late): 0.5% of the rows. These rows are kept, because big delays are real. The column is for
**evaluation only**: for example, to report the error with and without these rows.
It is computed from the target, so it must never be a feature.

## 4. Train, validation and test

The split is by date (why: [decision 2](decisions.md#2-train-and-test-are-split-by-date-not-randomly)).
The dates are set only in `src/common/split_dates.py`:

| Part | Days (now) | Use |
|---|---|---|
| fit | before `VALIDATION_START` (28 Sep – 18 Nov) | training model variants |
| validation | from `VALIDATION_START` until the test (19–28 Nov) | comparing variants, choosing settings |
| test | from `TEST_START` (29 Nov – 2 Dec) | the final check, **once** |

- **train** = fit + validation. After choosing the settings on validation, train the final model on train.
- Do **not** look at the test to choose a model, features or settings. Otherwise the test result is too good.
- Do not split randomly and do not use cross-validation with random folds: neighbouring rows
  of one trip are almost the same, so a random split leaks the answer.
- If you change the dates in `src/common/split_dates.py`, rerun step 5 and step 6:
  the edge history features depend on the last fit day.

## 5. All features

"Known when" means: at what moment the value is known. Everything is known at the latest
when the train leaves stop N, so the model can use it in a real forecast.

### 5.1 Categories (text) — 6

The Pipeline has to turn them into numbers (for example `StringIndexer`).

| Feature | Meaning | Example | Different values |
|---|---|---|---|
| `route_base` | route without the `_BUS` ending | `KM_R2` | 148 |
| `carrier` | carrier, the first part of the route | `KM` (Koleje Mazowieckie), `IC`, `PR` | 13 |
| `station_id` | station number of stop N | `33605` (Warszawa Centralna) | 2,929 |
| `next_station_id` | station number of stop N+1 | | 2,929 |
| `first_station_id` | first station of the trip | | 425 |
| `last_station_id` | last station of the trip | | 434 |

A station number is the part of `stop_id` before the first `_`: `37796_RAIL_1_1` → `37796`,
so all platforms of one station get the same number. `route_base` is `unknown` when the route is empty.

### 5.2 Timetable and type of train — 8

All known in advance from the timetable.

| Feature | Unit | Meaning |
|---|---|---|
| `is_bus` | 0/1 | 1 if a bus replaces the train (route ends with `_BUS`) |
| `stop_sequence` | number | position of stop N in the trip (0, 1, 2, ...) |
| `departure_hour` | 0–23 | hour of the planned departure from N, local time |
| `day_of_week` | 1–7 | Spark numbering: **1 = Sunday**, 2 = Monday, ..., 7 = Saturday |
| `scheduled_travel_min` | minutes | planned time from leaving N to arriving at N+1 |
| `scheduled_dwell_min` | minutes | planned stop at N (arrival → departure), 0 = no stop |
| `scheduled_travel_ratio` | ratio | `scheduled_travel_min` / the median planned time of all trains on the same N → N+1. Above 1 = this train has more time than usual (a slow train, it can make up minutes), below 1 = less (an express) |
| `scheduled_speed_kmh` | km/h | straight-line distance N → N+1 / planned time. Empty when a station has no coordinates (the weather file) |

The median of `scheduled_travel_ratio` is taken over all days: it uses only the timetable,
which is known in advance, like the network load in 5.6.

### 5.3 Current delay of the train — 2

The most important features: the target is usually close to them.

| Feature | Unit | Meaning |
|---|---|---|
| `arrival_delay_min` | minutes | arrival delay at stop N |
| `departure_delay_min` | minutes | departure delay from stop N |

Negative = early. Empty at the first stop (no arrival) and when the feed has no value.

### 5.4 Trip history: what happened to this train before — 3

"Change" means how many minutes the train **lost** (positive) or **made up** (negative).

| Feature | Formula | Meaning |
|---|---|---|
| `prev_hop_delay_change` | arrival delay at N − departure delay at N-1 | minutes lost on the previous hop |
| `dwell_delay_change` | departure delay at N − arrival delay at N | minutes lost while standing at N |
| `delay_change_3_stops` | departure delay at N − departure delay at N-3 | minutes lost over the last 3 hops |

Empty when an earlier stop is missing (the start of the trip, or a gap in the stop numbers)
or one of the delays is empty. Empty is **not** the same as 0 ("no change").

### 5.5 Other trains in the last hour — 4

Problems on the line (a breakdown, works, a slow train ahead) show up in the delays of other trains.
"The last hour" ends at the moment our train really leaves N (planned departure + delay),
and only events **before** this moment are used. Our own train is not counted.

| Feature | Meaning |
|---|---|
| `edge_recent_trains` | how many other trains arrived at N+1 from N in the last hour |
| `edge_recent_delay_change` | their average minutes lost on this hop |
| `station_recent_trains` | how many other trains left stop N in the last hour |
| `station_recent_dwell_change` | their average minutes lost while standing at N |

The counts are 0 when there were no other trains. The averages are then empty:
there is nothing to average.

**The train ahead — 4.** The train that left N towards the same next stop N+1 last before ours
(within the last hour). A slow train close ahead blocks the line.
For k > 1 this is the first hop N → N+1 of the way to N+k.

| Feature | Meaning |
|---|---|
| `ahead_gap_min` | how many minutes earlier it really left N |
| `ahead_delay_min` | its delay when it left N |
| `ahead_arrived` | 1 if it already arrived at N+1 when our train leaves, 0 if it is still on the hop |
| `ahead_hop_change` | minutes it lost on N → N+1; only when it already arrived, otherwise empty |

All four are empty when no other train left N towards N+1 in the last hour.

**Every hop of the way, last hour — 3.** For k > 1, `edge_recent_*` looks at trains that went the whole
way N → N+k, so that news is old. These look at every single hop N+j → N+j+1 between N and N+k
and at other trains that already arrived at its end. For k = 1 there is one hop, the same as `edge_recent_*`.

| Feature | Meaning |
|---|---|
| `path_recent_max_change` | the largest average loss on one hop: the worst place right now |
| `path_recent_sum_change` | the average losses of the hops with news, added up |
| `path_recent_trains` | how many observations there are (0 = no news, then the two above are empty) |

### 5.6 Network load — 2

From the timetable of **all** trains (also cancelled ones and duplicates), so known in advance.
Our own train is counted too, so the values are at least 1.

| Feature | Meaning |
|---|---|
| `station_trains_per_hour` | different trains planned at station N in the same clock hour |
| `station_trains_per_day` | different trains planned at station N on this service day (also shows how big the station is) |

### 5.7 Typical behaviour of the hop on earlier days — 4 + 5

How the hop N → N+1 usually behaves. A row of day D uses only days **before** D, and only days up to
`FIT_END` (the last fit day). So no validation or test day is ever used, and the first day has no history
(details: [decision 3](decisions.md#3-edge-history-uses-only-earlier-days)).

| Feature | Meaning |
|---|---|
| `edge_history_hops` | how many hops on earlier days the two values below are based on (0 = none) |
| `edge_typical_delay_change` | average minutes lost on this hop |
| `edge_share_gain_3min` | share of hops (0–1) where the train lost at least 3 minutes |
| `edge_share_recover_3min` | share of hops (0–1) where the train made up at least 3 minutes |

The averages are empty when `edge_history_hops` < 10: with so few hops an average is just noise.
So they are empty for all rows of the first day (28 Sep: no earlier day), for 16% of the second day and
for at most 2.5% of the later days (2.0% of all rows of the 66 days).

**Every single hop of the way.** With k > 1 the features above describe the pair (N, N+k) as a whole.
These use the same rules, but for every single hop N → N+1, ..., N+k-1 → N+k separately
(taken from `model_stops.parquet`), and add them up. For k = 1 they repeat the features above.

| Feature | Meaning |
|---|---|
| `path_min_history_hops` | the smallest number of earlier hops of one of the single hops |
| `path_typical_delay_change` | minutes usually lost on the whole way: running on every hop + standing at the stops in between (a stop without history counts as 0); empty if a hop has too little history |
| `path_max_share_gain_3min` | the worst single hop: the largest share of trains that lost 3+ minutes on it |
| `path_chance_any_gain_3min` | 1 − (1 − p₁)(1 − p₂)…: the chance to lose 3+ minutes on at least one hop, if the hops were independent; empty if a hop has too little history |
| `path_worst_hop` | where that worst hop is: 1 = right after N |

### 5.8 Position in the trip — 1

| Feature | Meaning |
|---|---|
| `stops_to_end` | how many stops come after N in the timetable; 1 = N+1 is the last stop |

Trains near the end of the trip often make up time (the timetable has a reserve there).

### 5.9 Passenger demand — 3

There is no data about passengers, so these are simple signs of crowded trains.

| Feature | Meaning |
|---|---|
| `is_commuter_peak` | 1 if the train leaves 6:00–9:00 or 15:00–18:00 on Monday–Friday |
| `at_big_city` | 1 if stop N is in one of the 12 largest cities of Poland |
| `to_big_city` | 1 if the last stop of the trip is in one of these cities |

A station is in a city if its name starts with the city name ("Warszawa Wschodnia" → Warsaw).

### 5.10 Weather at stop N — 5

The weather at stop N in the last full hour before the train really leaves N
(for a departure at 14:37: the values at 14:00). Source: Open-Meteo (ERA5 reanalysis, ~25 km grid);
stations were found in OpenStreetMap by name (details: [decision 4](decisions.md#4-weather-is-taken-at-stop-n-in-the-hour-before-the-departure)).

| Feature | Unit | Meaning |
|---|---|---|
| `weather_temperature_c` | °C | temperature at 2 m at 14:00 |
| `weather_precipitation_mm` | mm | rain + snow (as water) from 13:00 to 14:00 |
| `weather_snowfall_3h_cm` | cm | fresh snow from 11:00 to 14:00 |
| `weather_snow_depth_cm` | cm | snow lying on the ground at 14:00 |
| `weather_wind_gust_kmh` | km/h | strongest gust from 13:00 to 14:00 |

Empty (about 0.5% of rows) when the station has no coordinates: most foreign stations and
8 Polish names that exist in several places. All 5 are empty together.

## 6. Empty values

Empty values were **not** filled in on purpose: empty often means something different from 0.
The Pipeline has to handle them (see [section 9](#9-a-pipeline-to-start-from)).

Empty values and ranges for 17–26 Nov (1,115,191 rows, a run of step 5 with the dates of that time).
With 66 days (28 Sep – 2 Dec, 7,199,845 rows) the shares stay within 0.4 points of the table, except:
- the segment history (`edge_typical_delay_change`, `edge_share_gain_3min`): 2.0% empty instead of
  12.7%, because many more earlier days are known;
- `to_big_city`: 2.1% empty, together with `last_station_id` (the last stop of the trip is unknown).

| Feature | Empty | Empty % | Min | Median | Max | Why empty |
|---|---:|---:|---:|---:|---:|---|
| `is_bus` | 0 | 0% | 0 | 0 | 1 | |
| `stop_sequence` | 0 | 0% | 0 | 9 | 78 | |
| `departure_hour` | 0 | 0% | 0 | 13 | 23 | |
| `day_of_week` | 0 | 0% | 1 | 4 | 7 | |
| `scheduled_travel_min` | 0 | 0% | 0.5 | 3.5 | 262 | |
| `scheduled_dwell_min` | 0 | 0% | 0 | 0.5 | 63 | |
| `arrival_delay_min` | 63,736 | 5.7% | −98 | 1 | 698 | first stop of a trip, or no value in the feed |
| `departure_delay_min` | 3,376 | 0.3% | −65 | 0.3 | 698 | no value in the feed |
| `prev_hop_delay_change` | 72,263 | 6.5% | −110 | 0 | 322 | no stop N-1, or a delay is empty |
| `dwell_delay_change` | 67,112 | 6.0% | −236 | 0 | 697 | a delay at N is empty |
| `delay_change_3_stops` | 211,384 | 19.0% | −133 | 0 | 697.5 | fewer than 3 stops before N, or a gap |
| `edge_recent_trains` | 0 | 0% | 0 | 1 | 20 | |
| `edge_recent_delay_change` | 462,462 | 41.5% | −78 | 0 | 233 | no other train on this hop in the last hour |
| `station_recent_trains` | 0 | 0% | 0 | 2 | 57 | |
| `station_recent_dwell_change` | 188,037 | 16.9% | −174 | 0 | 198 | no other train left N in the last hour |
| `station_trains_per_hour` | 0 | 0% | 1 | 3 | 56 | |
| `station_trains_per_day` | 0 | 0% | 1 | 53 | 914 | |
| `edge_history_hops` | 0 | 0% | 0 | 79 | 1,941 | |
| `edge_typical_delay_change` | 141,370 | 12.7% | −60 | 0 | 59.9 | fewer than 10 hops on earlier fit days |
| `edge_share_gain_3min` | 141,370 | 12.7% | 0 | 0 | 1 | the same |
| `stops_to_end` | 0 | 0% | 1 | 10 | 79 | |
| `is_commuter_peak` | 0 | 0% | 0 | 0 | 1 | |
| `at_big_city` | 0 | 0% | 0 | 0 | 1 | |
| `to_big_city` | 0 | 0% | 0 | 0 | 1 | |
| `weather_temperature_c` | 5,822 | 0.5% | −12.4 | 2.5 | 14.7 | station without coordinates |
| `weather_precipitation_mm` | 5,822 | 0.5% | 0 | 0 | 6.5 | the same |
| `weather_snowfall_3h_cm` | 5,822 | 0.5% | 0 | 0 | 4.9 | the same |
| `weather_snow_depth_cm` | 5,822 | 0.5% | 0 | 0 | 31 | the same |
| `weather_wind_gust_kmh` | 5,822 | 0.5% | 0.7 | 30.6 | 82.4 | the same |
| **target** | 0 | 0% | −65 | 0.3 | 698 | rows without a target are removed |

The categories are never empty: an empty station number would only come from an empty `stop_id`,
and there is none in the pairs.

## 7. Rules: what the model may not see

A feature may only use what is known when the train leaves stop N. The current features follow
these rules. Keep them when you add new ones:

1. **Never use the target or anything computed from it in the same row**: `target_outlier`,
   the real arrival time at N+1, the delay at N+2 and so on.
2. **Other trains only from the past**: only events before the moment our train leaves N.
3. **Statistics over days only from the fit days and only from earlier days**
   (like the edge history). An average over all data, including validation and test, leaks the answer.
   The only exception is the timetable (network load, `scheduled_travel_ratio`): it is known in advance.
4. **Do not fit anything on validation or test**: `StringIndexer`, `Imputer`, scaling and so on are
   fitted on the training part only. A `Pipeline` does this for you if you call `fit` on the training data.
5. `service_date` and `trip_id` are not features. `day_of_week` is the feature for the day.

## 8. Things to watch out for

- **Station numbers have 2,929 values.** Tree models in MLlib treat indexed categories as
  categories and then need `maxBins` at least as large as the number of values, otherwise `fit` fails
  with "DecisionTree requires maxBins ... to be at least as large as the number of values in each
  categorical feature". Options: a large `maxBins` (slower), leave the station numbers out at first
  (the edge history and network load already describe the station), or use them only in a linear model
  with `OneHotEncoder`.
- **New categories in validation and test.** In 17–26 Nov, 2 routes (0.25% of rows) appear only
  from 23 Nov, and new days can bring more. Use `StringIndexer(handleInvalid="keep")`,
  otherwise the transform fails on a value it has not seen.
- **`VectorAssembler` fails on empty values** by default. Fill them first, or set `handleInvalid`.
- **Weather in fit and test differs.** Fit days were mostly warm, validation and test days mostly frosty,
  and the test days have no snow ([L2](decisions.md#l2-fit-days-were-warm-the-cold-came-later)).
  Do not expect much from the weather features, and do not trust the validation days alone to judge them.
- **Day of the week.** With 66 days each weekday appears 9 or 10 times, and validation (19–28 Nov) has
  every day of the week; the test has only Sunday to Wednesday. With the 15 days before, each weekday
  appeared only two or three times, so `day_of_week` could not be checked well (on the old single
  validation day it had one value, so `src/models/classification/feature_importance.py` showed 0 for it).
- **Big delays.** Some targets are hundreds of minutes. RMSE is very sensitive to them,
  MAE less. Report both, and also without `target_outlier` rows.
- **Wrong last station for a few international trains** (9 rows,
  [L1](decisions.md#l1-wrong-last-station-for-some-international-trains)). Negligible.
- **Similar features.** `arrival_delay_min` and `departure_delay_min` differ by at most 1 minute in 89% of rows;
  `dwell_delay_change` is their difference. This is fine for trees, but matters for a linear model.

## 9. A Pipeline to start from

A minimal example (MLlib, gradient-boosted trees) that follows the rules above.
It predicts the **change** of the delay and adds it to the current delay (see [section 3](#3-target-and-the-baseline-to-beat)).
It is a starting point, not a tuned model: with few trees it is still worse than the baseline.

```python
from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql import functions as F

from etl.build_features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from common.split_dates import VALIDATION_START

train = spark.read.parquet("/opt/project/data/clean/train.parquet")
is_validation = F.col("service_date") >= F.lit(VALIDATION_START)
fit_data, validation = train.filter(~is_validation), train.filter(is_validation)

# Start without the station numbers: too many values for the trees (see section 8).
categories = ["route_base", "carrier"]
numbers = NUMERIC_FEATURES

def prepare(df):
    """Add the current delay, the label (change of the delay) and the numbers as double."""
    current_delay = F.coalesce(F.col("departure_delay_min"), F.col("arrival_delay_min")).cast("double")
    return (df.withColumn("current_delay", current_delay)
            .filter(F.col("current_delay").isNotNull())
            .withColumn("label", F.col(TARGET) - F.col("current_delay"))
            .select("*", *[F.col(c).cast("double").alias(f"{c}_num") for c in numbers]))

indexer = StringIndexer(inputCols=categories, outputCols=[f"{c}_index" for c in categories],
                        handleInvalid="keep")
# The median comes from the training part only (Pipeline.fit sees only fit_data).
imputer = Imputer(inputCols=[f"{c}_num" for c in numbers], outputCols=[f"{c}_filled" for c in numbers],
                  strategy="median")
assembler = VectorAssembler(inputCols=[f"{c}_index" for c in categories] + [f"{c}_filled" for c in numbers],
                            outputCol="features")
model = GBTRegressor(featuresCol="features", labelCol="label", maxIter=50, maxDepth=6, maxBins=200)

fitted = Pipeline(stages=[indexer, imputer, assembler, model]).fit(prepare(fit_data))
predictions = (fitted.transform(prepare(validation))
               .withColumn("predicted_delay", F.col("current_delay") + F.col("prediction")))

# The baseline "the delay will not change" is current_delay. Same rows, same metrics.
for name in ["predicted_delay", "current_delay"]:
    for metric in ["mae", "rmse"]:
        value = RegressionEvaluator(labelCol=TARGET, predictionCol=name, metricName=metric).evaluate(predictions)
        print(f"{name:16} {metric}: {value:.3f}")
```

Ideas for the next steps:
- for trees, fill empty values with a value outside the range (for example −999)
  instead of the median, so the model can see that a value was missing;
- add the station numbers back with a large `maxBins`, and check on validation if it helps;
- try other losses or a model per group of trains (`carrier`), and more trees;
- look at the errors per carrier, per hour and for `target_outlier` rows.
