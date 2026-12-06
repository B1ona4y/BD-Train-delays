# Design decisions

1. [Broadcast joins are disabled in `build_features.py`](#1-broadcast-joins-are-disabled-in-build_featurespy)
2. [Train and test are split by date, not randomly](#2-train-and-test-are-split-by-date-not-randomly)
3. [Edge history uses only earlier days](#3-edge-history-uses-only-earlier-days)
4. [Weather is taken at stop N, in the hour before the departure](#4-weather-is-taken-at-stop-n-in-the-hour-before-the-departure)
5. [The model predicts the risk that the delay grows, not the delay in minutes](#5-the-model-predicts-the-risk-that-the-delay-grows-not-the-delay-in-minutes)
6. [Reissued duplicate trips with different `trip_id` are quarantined in `clean_data.py`](#6-reissued-duplicate-trips-with-different-trip_id-are-quarantined-in-clean_datapy)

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
| fit | 17–24 Nov | training model variants |
| validation | 25 Nov | comparing the variants |
| test | 26–28 Nov | the final check only |

The dates are set in one place, `src/common/split_dates.py`. Both `build_features.py` and the notebook
read them from there, so the split and the features cannot use different dates.
`build_features.py --stats-end` is the last fit day `FIT_END` (see below).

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

The new dates keep about 67% / 9% / 24% of the stops for fit / validation / test
(counted on the raw stops; the pairs are split in about the same way).

### What `--stats-end` has to do with it
The edge history features (`edge_typical_delay_change`, `edge_share_gain_3min`, `edge_history_hops`)
are learned from days up to `--stats-end`. It must be the last **fit** day: then neither the
validation days nor the test days are used to build features. A row also uses only days before
its own day (see [decision 3](#3-edge-history-uses-only-earlier-days)).

### Limitation
17 Nov 2026 is a Tuesday, so each day of the week appears only once or twice.
The validation day (25 Nov) is a Wednesday, and the test (Thursday to Saturday) has only one weekend day.
Features that depend on the day of the week (`day_of_week`) cannot be checked well with this data.

## 3. Edge history uses only earlier days

**Decision.** The edge history features (`edge_history_hops`, `edge_typical_delay_change`,
`edge_share_gain_3min`) of a row on day D are built only from days **before** D
(and, as before, not after `--stats-end`).

### Problem
Before, a row used all days up to `--stats-end` except its own day. Example for the fit days 17–22 Nov:

| Row of | Days used before | Days used now |
|---|---|---|
| 17 Nov | 18–22 | none |
| 19 Nov | 17, 18, 20–22 | 17, 18 |
| 23 Nov (validation) | 17–22 | 17–22 |

So a training row "knew" how its hop behaved on **later** days. In a real forecast on day D,
the delays of later days are not known yet. This was found in the review of the pull request.

### What it affected
- **Not** the validation and test scores: their rows are after `--stats-end`, so they use only
  earlier fit days, and no validation or test target is used in training. The scores stayed honest.
- The training rows: there the feature came from neighbouring days on both sides, which are
  similar to the row's own day. For validation and test rows it came only from older days.
  The feature meant different things in training and in use, so the model could trust it too much.

### How it works now
1. Sum the hops, delay changes and "gains" per hop and day (as before).
2. For every (hop, day) that has rows, add up the sums of all earlier days of this hop
   with a window that ends one row before the current day.
3. Join these sums to the rows by hop and day.

`MIN_HISTORY_HOPS` stays: with fewer than 10 hops on earlier days, the averages stay empty.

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
   not 2,896. Stations in one cell would get almost the same values anyway.

| Stations | Count |
|---|---|
| found | 2,896 |
| not found (mostly abroad: Germany, Czechia, Ukraine, ...) | 210 |
| several places with the same name | 8 |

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

### Cost

- The answer is a chance, not a promise: at 30% of the events caught, about one alarm in three is right.
- Most of the signal is in one feature, the history of the segment. The model adds about 11–15% more
  found events over that rule at the same number of alarms.
- Accuracy cannot be used to present the result: "always no growth" is right 94% of the time.

## 6. Reissued duplicate trips with different `trip_id` are quarantined in `clean_data.py`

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

**What is wrong.** The weather changed during the collected days: it was warm until 22 Nov,
and from 25 Nov it was mostly below zero. Share of stops at the hour of their departure:

| Part | Dates | Below 0 °C | Snowing in the last 3 hours |
|---|---|---|---|
| fit | 17–24 Nov | 7.0% | 11.6% |
| validation | 25 Nov | 41.8% | 6.3% |
| test | 26–28 Nov | 84.1% | 15.2% |

With the old dates (fit 17–22 Nov) only 3.5% of the fit rows were below zero, so the split was
moved (see [decision 2](#why-these-dates)). It is better now, but still not good.

**What it affects.** The model learns from days with little frost, and then it is checked
on cold days. A tree model cannot guess what happens below the values it has seen:
it treats −5 °C like the coldest hour of the fit days. So the weather features may help less
than they could, and the validation score is not a good guide for them.

**How to fix it later.** Collect more cold days, then move the dates in `src/common/split_dates.py`.
