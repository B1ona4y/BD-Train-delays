# Design decisions

1. [Broadcast joins are disabled in `build_features.py`](#1-broadcast-joins-are-disabled-in-build_featurespy)
2. [Train and test are split by date, not randomly](#2-train-and-test-are-split-by-date-not-randomly)
3. [Edge history uses only earlier days](#3-edge-history-uses-only-earlier-days)
4. [Weather is taken at stop N, in the hour before the departure](#4-weather-is-taken-at-stop-n-in-the-hour-before-the-departure)
5. [The model predicts the risk that the delay grows, not the delay in minutes](#5-the-model-predicts-the-risk-that-the-delay-grows-not-the-delay-in-minutes)
6. [Classifier rows are split into small parts and cached on disk](#6-classifier-rows-are-split-into-small-parts-and-cached-on-disk)
7. [Reissued duplicate trips with different `trip_id` are quarantined in `clean_data.py`](#7-reissued-duplicate-trips-with-different-trip_id-are-quarantined-in-clean_datapy)

Known limitations of the data are listed at the end, in [Known limitations](#known-limitations).

## 1. Broadcast joins are disabled in `build_features.py`

**Decision.** `build_features.py` starts Spark with
`spark.sql.autoBroadcastJoinThreshold = -1`, so Spark never uses broadcast joins in this script.

### Problem
After the data grew from 7 days (17–23 Nov, 769,950 pairs) to 10 days
(17–26 Nov, 1,115,191 pairs), step 5 failed while writing `features.parquet`:

```
SparkException: Not enough memory to build and broadcast the table to all worker nodes.
```

### Why it happened
Spark has two main ways to join two tables:

| Join | How it works | When Spark picks it |
|---|---|---|
| Broadcast join | The driver collects the smaller table and sends a full copy to every worker. No shuffle is needed. | The table looks smaller than `autoBroadcastJoinThreshold` (10 MB by default) |
| Sort-merge join | Both tables are split by the join key, sorted and merged on the workers. | Otherwise |

A broadcast join is fast, but the whole table must fit into the **driver's** memory.
In this project the driver has the default 1 GB.

The new features (recent traffic, network load and edge history) join the pairs with
tables built from the pairs themselves or from all stops. With more data, one of these tables became too large to
broadcast, but Spark still chose a broadcast join. Its decision is based on a size
estimate, not on free memory. We did not check which of the joins caused the failure.

### Options we considered
| Option | Why we did not choose it / why we chose it |
|---|---|
| Give the driver more memory (`spark.driver.memory`) | Only moves the limit: it fails again when more days are added. It also needs changes to the Docker setup. |
| Raise or lower the threshold | Depends on the data size, so it can break again for the same reason. |
| **Disable broadcast joins (chosen)** | Every join becomes a sort-merge join. It runs on the workers and can use disk when memory is full, so it works for any data size. |

### Cost
Sort-merge joins need a shuffle, so for small data they can be slower than broadcast joins.
In our case step 5 takes about 1.5 minutes for 1.1 million pairs, which is acceptable.

### How it was checked
- Step 5 finished on the real data: 1,115,191 rows in and out, 25 features.
- A second run into a temporary folder gave exactly the same table
  (compared row by row with pandas).
- The setting only changes **how** Spark joins, not **what** it joins,
  so the features are the same as with broadcast joins.

## 2. Train and test are split by date, not randomly

**Decision.** `notebooks/split_train_test.ipynb` splits the pairs by `service_date`:

| Part | Dates | Used for |
|---|---|---|
| fit | 28 Sep – 18 Nov | training model variants |
| validation | 19–28 Nov | comparing the variants |
| test | 29 Nov – 2 Dec | the final check only |

The dates are set in one place, `src/common/split_dates.py`. Both `build_features.py` and the notebook
read them from there, so the split and the features cannot use different dates.
`build_features.py` learns the history of earlier days only until the last fit day `FIT_END` (see below).

### Why not a random split
1. **Neighbouring rows of one trip are almost the same.** One row is one hop of one train.
   The current delay in row N+1 is exactly the target of row N. With a random split,
   row N+1 can be in train and row N in test, so the test checks memory, not prediction.
2. **Rows of one day share events.** A breakdown, works or bad weather affects many trains
   on the same day. With a random split the model would already "know" that day in the test.
3. **Some features look only into the past.** The recent traffic features use other trains of the
   last hour, and the edge history uses whole earlier days. With a random split, targets of test rows
   would end up in features of training rows.
4. **The real task is a forecast.** A model is trained on past days and used on the next day.
   A split by date checks exactly this.

Dropping `day_of_week` would not help: the rows stay connected through the trip and the day.

### Why these dates
After the data grew to 10 days (17–26 Nov), the old dates (test 22–23 Nov) would have put
all new days into the test, so it would be half of the data. They were moved to fit 17–22,
validation 23 and test 24–26 Nov.

After the data grew to 12 days (17–28 Nov), they were moved again, for two reasons:
- the old dates would have put 5 of 12 days into the test;
- the first frost and snow came on 23–24 Nov. With the old dates the fit days had almost
  no frost (see [L2](#l2-fit-days-were-warm-the-cold-came-later)), now these two days are in fit.

These dates kept about 67% / 9% / 24% of the stops for fit / validation / test
(counted on the raw stops; the pairs are split in about the same way).

After the data grew to 15 days (17 Nov – 1 Dec), they were moved again on 3 Dec,
to fit 17–25 Nov, validation 26–28 Nov and test 29 Nov – 1 Dec:
- the test days 26–28 Nov had already been used twice ([classifiers.md](classifiers.md)), so no
  further change of the model could be checked fairly on them. The new test days have not been seen;
- one validation day was too noisy to choose between model settings: the differences we look for are
  0.005–0.01 PR-AUC. With three days a setting has to win on each of them, and the gain over the rule
  is no longer overrated (+16% instead of +31% at k = 3, growth ≥ 3 min);
- the fit days now include one more day, 25 Nov, which alone adds +3% / +8% PR-AUC
  ([classifiers.md](classifiers.md#new-split-3-dec)).

These dates kept 60% / 19% / 20% of the pairs (k = 1: 1,000,212 / 320,853 / 333,106 rows)
for fit / validation / test.

After the data grew to 66 days (28 Sep – 2 Dec), they were moved again on 3 Dec, to fit
28 Sep – 18 Nov, validation 19–28 Nov and test 29 Nov – 2 Dec:
- the test days are the test days of 3 Dec, which had not been used, plus the new 2 Dec;
- validation has 10 days instead of 3, with every day of the week;
- fit has 52 days instead of 9.

The new dates keep 78.6% / 15.2% / 6.2% of the pairs (k = 1: 5,660,456 / 1,091,087 / 448,302 rows)
for fit / validation / test.

### What `FIT_END` has to do with it
The edge history features (`edge_typical_delay_change`, `edge_share_gain_3min`, `edge_history_hops`)
are learned from days up to `FIT_END`. It must be the last **fit** day: then neither the
validation days nor the test days are used to build features. A row also uses only days before
its own day (see [decision 3](#3-edge-history-uses-only-earlier-days)).

### Limitation
28 Sep 2026 is a Monday, so in the 66 days Monday to Wednesday appear 10 times and the other days 9 times.
The validation days (19–28 Nov, Thursday to the Saturday of the next week) have every day of the week;
the test (29 Nov – 2 Dec) is Sunday to Wednesday. With the 15 days before (17 Nov – 1 Dec) each day
appeared only two or three times, so features that depend on the day of the week (`day_of_week`) could
not be checked well; with 66 days this is better, but the test still has only four days of the week.

## 3. Edge history uses only earlier days

**Decision.** The edge history features (`edge_history_hops`, `edge_typical_delay_change`,
`edge_share_gain_3min`) of a row on day D are built only from days **before** D
(and, as before, not after `FIT_END`).

### Problem
Before, a row used all days up to `FIT_END` except its own day. Example for the fit days 17–22 Nov:

| Row of | Days used before | Days used now |
|---|---|---|
| 17 Nov | 18–22 | none |
| 19 Nov | 17, 18, 20–22 | 17, 18 |
| 23 Nov (validation) | 17–22 | 17–22 |

So a training row "knew" how its hop behaved on **later** days. In a real forecast on day D,
the delays of later days are not known yet. This was found in the review of the pull request.

### What it affected
- **Not** the validation and test scores: their rows are after `FIT_END`, so they use only
  earlier fit days, and no validation or test target is used in training. The scores stayed honest.
- The training rows: there the feature came from neighbouring days on both sides, which are
  similar to the row's own day. For validation and test rows it came only from older days.
  The feature meant different things in training and in use, so the model could trust it too much.

### How it works now
1. Sum the hops, delay changes and "gains" per hop and day (as before).
2. For every (hop, day) that has rows, add up the sums of all earlier days of this hop
   with a window that ends one row before the current day.
3. Join these sums to the rows by hop and day.

The minimum of 10 hops stays: with fewer hops on earlier days, the averages stay empty.

### Cost
The first day has no history, and the early days often have too few hops, so these features
are empty for more training rows than before. The Pipeline already handles empty values.

## 4. Weather is taken at stop N, in the hour before the departure

**Decision.** `build_features.py` adds 5 weather features. They describe the weather at stop N
in the last full hour before the train really leaves N:

| Feature | Value at the hour HH:00 | Why it can matter |
|---|---|---|
| `weather_temperature_c` | temperature at HH:00 | frozen switches and doors around 0 °C and below |
| `weather_precipitation_mm` | rain and snow from HH-1 to HH | wet rail, slower braking |
| `weather_snowfall_3h_cm` | fresh snow from HH-3 to HH | snow on switches and tracks builds up |
| `weather_snow_depth_cm` | snow lying at HH:00 | the same, for snow that fell earlier |
| `weather_wind_gust_kmh` | strongest gust from HH-1 to HH | trees on the line, speed limits |

For a departure at 14:37 the values of 14:00 are used, so all of them are already known when
the train leaves. The hour comes from the **real** departure (planned time + delay), as in the
recent traffic features. The values stay raw: the model finds the thresholds itself.

### Where the data comes from
`src/etl/fetch_weather.py` downloads two tables into `data/weather/`. They are committed,
so `build_features.py` does not need the internet and every run uses the same weather.

1. **Coordinates of stations.** The raw data has only station numbers and names. All railway stations
   and halts of Poland are downloaded from OpenStreetMap, and our stations are found by name
   (case, hyphens and spaces are ignored; for "Warszawa Zachodnia (Peron 9)" the name without the
   brackets is tried). Several points with one name are averaged if they are close to each other.
   If they are further apart than 5 km, these are different places (for example two villages
   called "Głuchów"), and the station stays without coordinates.
2. **Weather.** Hourly reanalysis from Open-Meteo (ERA5, a grid of about 25 km), in Polish local
   time like the timetable. Stations are grouped into 0.25° cells, so only 523 places are downloaded,
   not 2,895. Stations in one cell would get almost the same values anyway.

| Stations | Count |
|---|---|
| found | 2,895 |
| not found (mostly abroad: Germany, Czechia, Ukraine, ...) | 211 |
| several places with the same name | 8 |

The tables were downloaded again on 2 Dec, after 29 Nov – 1 Dec were added. The weather of 17–28 Nov
did not change; on 29 Nov the preliminary values were replaced by the final ones. One station
(Stara Łubianka) is no longer found in OpenStreetMap.

### Options we considered
| Option | Why we did not choose it / why we chose it |
|---|---|
| Weather at N+1 at the planned arrival | It is in the future. A real forecast would use a weather **forecast** there, but we would use what really happened, so the scores would look better than they can be. |
| One weather for the whole country per hour | Simple, but the weather in Gdańsk and Kraków is often very different. |
| Coordinates from the PKP PLK API | Needs a registered key. OpenStreetMap is open and matches almost all stations. |
| **Stop N, last full hour (chosen)** | Known at the moment of the forecast, so nothing from the future is used. |

### How it was checked
- Step 5 finished on 17–26 Nov: 1,115,191 rows in and out, 35 features.
- All 5 features were computed again from `data/weather/` with pandas, without the Spark code:
  no row differs.
- The other 30 features did not change (apart from float rounding below 1e-9).
- 0.5% of the rows have no weather, mostly at the stations with ambiguous names.
- Coordinates of big stations (Warszawa Centralna, Kraków Główny, Gdańsk Główny, ...) were checked by hand.

See also [L2](#l2-fit-days-were-warm-the-cold-came-later): the fit days had almost no frost.

## 5. The model predicts the risk that the delay grows, not the delay in minutes

**Decision.** The forecast in minutes is the current delay ("the delay will not change").
The MLlib model (GBT, horizon k = 3 stops) gives the **chance that the delay grows by ≥ 3 min**,
and by ≥ 5 min, by stop N+k.

### Problem

The regression of the delay (Linear Regression, Random Forest, GBT) was worse than "the delay will
not change" on MAE at every horizon k = 1…10 ([horizons.md](horizons.md)). On most hops the delay does
not change, so the baseline is almost exact there, and the models lose a little on every such hop.

### Why this question

- The baseline error comes almost entirely from rare growth events: at k = 1, 1.2% of the hops
  cause 76% of its squared error ([problem_framing.md](problem_framing.md)).
- Growth by 3+ or 5+ min can be ranked well (ROC-AUC 0.82–0.85 at k = 3), better than any simple rule.
- Growth by 10+ min is not better than a simple rule, and jumps of 30+ min are not predictable at all
  with this data, so they are not offered as an answer.
- The change of the delay works the same for a train that is 2 min late and one that is 25 min late,
  unlike a fixed threshold such as "≥ 6 min late".

### Options we considered

| Option | Why not |
|---|---|
| Improve the regression (loss for MAE, two-step model) | It would still answer "how many minutes", where the current delay is almost exact on most hops |
| A longer horizon for the regression | Tried for k = 1…10: no gain over the baseline ([horizons.md](horizons.md)) |
| Categories of the absolute delay (6–10, 10–15, 15–30, 30+ min) | The larger categories cannot be predicted (30+ min: ROC-AUC 0.52) |

### How it was checked

Chosen on the validation day (25 Nov), then checked once on the test days 26–28 Nov
([classifiers.md](classifiers.md)): GBT beats the best simple rule (`edge_share_gain_3min`) by +12%
PR-AUC for growth ≥ 3 min and +22% for ≥ 5 min, on every test day, and its probabilities are close
to the real frequencies.

After the split was moved (3 Dec), the same holds on the new validation days 26–28 Nov at every horizon:
at k = 3, +16% (≥ 3 min) and +25% (≥ 5 min) over the rule, on each day; +20% and +28% with the
parameters of the [search](classifiers.md#parameter-search-3-dec).

With 66 days of data (3 Dec) the final check on the new test days 29 Nov – 2 Dec, run once, gave
**+27% PR-AUC** over the rule for growth ≥ 3 min (0.314 vs 0.246), on each day, with probabilities close
to the real frequencies ([classifiers.md](classifiers.md#final-check-on-the-test-days-29-nov--2-dec)).
Growth ≥ 5 min is not checked yet.

### Cost

- The answer is a chance, not a promise: at 30% of the events caught, about one alarm in three is right.
- Most of the signal is in one feature, the history of the segment. The model adds about 11–15% more
  found events over that rule at the same number of alarms.
- Accuracy cannot be used to present the result: "always no growth" is right 94% of the time.

## 6. Classifier rows are split into small parts and cached on disk

**Decision.** `train_classifiers.py` splits the rows into parts of 25,000 rows (`ROWS_PER_PARTITION`) and
caches the fit and evaluated rows on disk (`StorageLevel.DISK_ONLY`), not in memory.

### Problem
With 66 days (4.9 million fit rows, about 110 columns) step 9 failed while training the first model:
`java.lang.OutOfMemoryError: Java heap space`, and the executors were lost (exit code 52).
- `build_features.py` writes a few large files (about 380,000 rows each), and Spark reads each file as
  one task. The Imputer (median) keeps a sample of every numeric column per task, so one large task does
  not fit in the memory of an executor.
- The cached fit and evaluated rows filled the executor memory that the Imputer and the models need.

### Cost
- Every pass over the data reads it from disk. Spark's temporary files need several GB of free disk
  space; with Docker Desktop the disk of Docker grew by about 20 GB during the run and does not shrink by itself.
- The number of parts can shift the model a little, because the median of the Imputer and the split points
  of the trees are approximate (the number of cores did the same: −0.002 PR-AUC in the
  [parameter search](classifiers.md#parameter-search-3-dec)).

### Memory for Docker
With 66 days the classifiers were trained with 10 GB for Docker: 2 workers with 3 cores each, 1.5 GB per
executor and 1.5 GB for the driver (a local `docker-compose.override.yml`, not in git). With 2 GB executors
and 5 cores per worker, the system killed an executor (exit code 137) while it trained the Random Forest.
Showing the demo needs much less: 6 GB, one worker, 1 GB for the driver and 1 GB for the executor (README, step 11).

### How it was checked
With these settings, Logistic Regression and Random Forest of step 9 and the final GBT
(depth 7, 100 iterations) finished on 66 days.

## 7. Reissued duplicate trips with different `trip_id` are quarantined in `clean_data.py`

**Decision.** After key-level deduplication, `clean_data.py` groups trips by
`(service_date, route_id, first scheduled_departure, ordered sequence of station_id)`
and keeps one deterministic copy, quarantining superseded trips into `superseded_trips.parquet`.

### Problem
Inspection of live predictions revealed pairs of identical physical trains appearing under two
different `trip_id` values on the same day (1,639 redundant trips, 28,178 stop rows across
17 Nov – 1 Dec):
- **229 pairs** from a `timetable_version` refresh where a reissued `trip_id` shifted intermediate
  planned times while actual departure times stayed identical;
- **1,410 pairs** within the same `timetable_version` (including **1,069** exact 1:1 clones with
  identical intermediate times and delays).

Because `clean_data.py` previously deduplicated only by `(service_date, trip_id, stop_sequence)`,
both versions passed into `clean_stops.parquet`, `model_stops.parquet` and the live dashboard.

### How it works
Matching by full `station_id` sequence (without platform suffixes) and initial `scheduled_departure`
catches both clone types while keeping coupled trains that split later on the route intact.
Within each duplicate group, one trip is retained deterministically (preferring `scheduled` status,
more `feed` rows, newest `timetable_version`, more known delays, latest `observed_at`, lowest `trip_id`).
Superseded trips are stored separately from `review_duplicates.parquet` so they are excluded from
station network load counts in `build_features.py`, and are included in the strict row-accounting check.

## Known limitations

### L1. Wrong last station for some international trains

**What is wrong.** Some international PKP Intercity trains (between Poland and Germany or Czechia)
end with an extra row that is not a real stop. Example: a train from Berlin to Warsaw, 17 Nov:

| stop_sequence | stop_name | Planned time | Delay |
|---|---|---|---|
| 9 | Warszawa Centralna | 13:00 | −3 |
| 10 | **Warszawa Wschodnia** (real last stop) | 13:15 | −2 |
| 1000 | Frankfurt (Oder) | none | none |

The extra row has no planned times and no delays, its `stop_sequence` is 1000 or more,
and its `stop_id` ends with `_FALLBACK`. It looks like a technical record of the data source.
In the data for 17–26 Nov there are 17 such rows: 7 trains, 17 train runs.

**What it affects.** `build_features.py` takes the stop with the highest number as the last one, so for these runs:
- `last_station_id` points to the extra row (for example Frankfurt instead of Warsaw);
- `to_big_city` can be 0 although the train goes to Warsaw;
- `stops_to_end` is one stop too large.

**Why it is not fixed yet.** Only 9 of 1,115,191 feature rows belong to these runs
(most of their stops do not form pairs), so the effect on the model is negligible.

**How to fix it later.** In `clean_data.py`, set aside rows that have neither a planned arrival
nor a planned departure, because such a row is not a real stop. Before doing this, check the other
194 rows without planned times: they have no `stop_id` and no `stop_name`, so they are a different case.

### L2. Fit days were warm, the cold came later

**What is wrong.** The weather changed during the collected days. October had almost no hour below zero,
the first frost came in November (about 15% of the rows of 2–15 Nov were below zero), and from 23 Nov it
was mostly below zero (29 Nov – 2 Dec almost all the time). Share of rows (k = 1, rows with weather) at
the hour of the departure, with 66 days:

| Part | Dates | Below 0 °C | Snowing in the last 3 hours |
|---|---|---|---|
| fit | 28 Sep – 18 Nov | 4.0% | 0.4% |
| validation | 19–28 Nov | 35.2% | 14.6% |
| test | 29 Nov – 2 Dec | 90.9% | 0.0% |

With the 15 days before (fit 17–25 Nov) 11.1% of the fit rows were below zero. The 66 days give the model
many more rows, but most of them are from the warm October, so the fit days are now even warmer than
before, while the test days are almost all below zero. The test days have no snow at all, so the snow
features cannot be checked on them.

**What it affects.** The model learns from days with little frost, and then it is checked
on cold days. A tree model cannot guess what happens below the values it has seen:
it treats −5 °C like the coldest hour of the fit days. So the weather features may help less
than they could, and the validation score is not a good guide for them.

**How to fix it later.** Collect more cold days, then move the dates in `src/common/split_dates.py`.

### L3. Some trains appear twice, under another `trip_id`

**What is wrong.** On a few days the source publishes some trains a second time, with another `trip_id`:
the same stops, the same timetable and (almost) the same delays; only the time of the snapshot
(`observed_at`) differs. Example: the TLK Kraków Główny 05:09 → Poznań Główny of 29 Nov is both
`PLK_IC_2026_519099588`, its usual number, and `PLK_IC_2026_312754364`, with the same 20 stops and the
same delays at 19 of them. In the 66 days this concerns 1,853 of 461,688 trains (0.4%), almost all on
29 Nov (8.7% of the trains), 21 Nov (7.6%), 16 Nov (7.2%) and 13 Oct (2.7%), for every carrier.
`clean_data.py` removes only exact duplicate rows, so both copies stay.

**What it affects.** These trains count twice in the training and in the metrics, and the live demo,
which replays 29 Nov first, shows them twice. The final check does not change without them: GBT
0.314 → 0.313, the rule 0.246 → 0.245 (they are 1.9% of the test rows).

**How to fix it later.** In `clean_data.py`, treat the trains of one day with the same stops and the same
timetable as one train and keep the latest snapshot; then run all steps again.
