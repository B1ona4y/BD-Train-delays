# BD-Train-delays
Big Data project: predicting delays of Polish trains (all operators) with Apache Spark MLlib and Kafka.

## Project structure

```
src/
  common/                  split_dates.py: the dates of fit / validation / test (change them only here)
  exploration/             look at the raw data, changes nothing (inspect_data, spark_inspect, inspect_quality)
  etl/                     raw data → clean data → features (clean_data, fetch_weather, build_pairs, build_features)
  models/
    preprocessing.py       feature preparation shared by all models
    regression/            first approach, the delay in minutes: did not beat the baseline (docs/horizons.md)
    classification/        the chosen model, the risk that the delay grows (docs/classifiers.md)
  streaming/               Kafka replay producer and Spark Structured Streaming GBT scorer
  api/                     FastAPI service exposing live predictions from Kafka
scripts/                   run whole steps for every horizon k (run_horizons.sh, run_classifiers.sh)
notebooks/                 split_train_test.ipynb: splits the features into train and test
dashboard/                 Streamlit dashboard (step 11)
docs/                      reports and descriptions
data/                      dirty (raw), weather, clean, horizons, model: created by the steps below
```

Imports start from `src` (`from common.split_dates import ...`); in the containers `src` is on `PYTHONPATH`.

## How to run

You need Docker with Docker Compose, with at least **8 GB of memory** for Docker
(Docker Desktop: Settings → Resources). With less, Spark executors are killed (exit code 137).
Run all commands from the repository root. The raw data (17-28 Nov 2026) is already in `data/dirty/`.

**1. Start the containers**
```bash
docker compose up -d --build
```

**2. Allow the containers to write files** (first run only, Linux)
```bash
mkdir -p data/clean data/model
chmod 777 data/clean data/model notebooks
chmod 666 notebooks/split_train_test.ipynb
```

**3. Clean the raw data**
```bash
docker compose exec jupyter /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/project/src/etl/clean_data.py
```

**4. Build pairs of neighbouring stops**
```bash
docker compose exec jupyter /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/project/src/etl/build_pairs.py
```

**Weather (optional).** Station coordinates and hourly weather are already in `data/weather/`.
Download them again only after adding new days to `data/dirty/` (needs the internet, about 1 minute):
```bash
chmod 777 data/weather && chmod 666 data/weather/*
docker compose exec jupyter python3 /opt/project/src/etl/fetch_weather.py
```

**5. Create the features**
```bash
docker compose exec jupyter /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/project/src/etl/build_features.py
```

**6. Split into train and test:** open http://localhost:8888, then `notebooks/split_train_test.ipynb`, and run all cells.
The dates of the split are set in `src/common/split_dates.py`. After changing them, rerun steps 5 and 6.
Afterwards choose **Kernel → Shut Down Kernel**, otherwise the next Spark job may wait for free cores.

Results are saved in `data/clean/`. If you rerun a step, rerun all the steps after it.

**7. Regression of the delay (optional, for comparison)**
```bash
docker compose exec jupyter /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/project/src/models/regression/train_models.py
```

**8. Features for several horizons N+k** (k = 1 2 3 5 10, about 10-15 min per k)
```bash
bash scripts/run_horizons.sh
python src/models/regression/summarize_horizons.py        # on the host, needs pandas: writes docs/horizons.md
```

**9. Classifiers for the risk that the delay grows**
```bash
bash scripts/run_classifiers.sh
python src/models/classification/summarize_classifiers.py     # on the host: writes docs/classifiers.md
```
Which features the classifier uses (permutation importance on the validation day, a few minutes):
```bash
docker compose exec jupyter /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
  /opt/project/src/models/classification/feature_importance.py \
  --input /opt/project/data/horizons/k3/features.parquet \
  --model-dir /opt/project/data/horizons/k3/classifier
```

**10. Final check on the test days** (once, for the chosen model: k = 3, GBT)
```bash
docker compose exec jupyter /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
  /opt/project/src/models/classification/train_classifiers.py --final --models gbt --rule edge_share_gain_3min \
  --input /opt/project/data/horizons/k3/features.parquet \
  --output-dir /opt/project/data/horizons/k3/classifier_test
```

**11. Real-time predictions (Kafka + Spark Streaming + FastAPI)** (in separate terminals, after step 10)

Start the Spark Structured Streaming scorer first (it subscribes to `latest` offsets on `train-updates`):
```bash
docker compose exec -e PYTHONPATH=/opt/project/src jupyter /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  --conf spark.jars.ivy=/tmp/.ivy2 \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.1 \
  /opt/project/src/streaming/stream_predictor.py
```
*(The connector version in `--packages` follows the Spark version (4.0.1, `docker/spark/Dockerfile`), not the
Kafka image `apache/kafka:4.1.0`; check with `spark-submit --version`.)*

Start the FastAPI service on the host (`http://localhost:8000/predictions` and `/health`).
It may start before Kafka: it connects again every few seconds, `/health` then shows `degraded`
and `/predictions` answers 503 until it is connected:
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Replay test-day departures (`service_date >= TEST_START`) into Kafka topic `train-updates`.
There is no departure time in the features, so the events go in the order day → hour → stop
at `--speed` events per second (default 60): one test day is about 100,000 events, about half an hour.
```bash
PYTHONPATH=src python src/streaming/producer.py --limit 3000          # a short demo, under a minute
PYTHONPATH=src python src/streaming/producer.py --limit 100 --speed 0  # quick smoke test
PYTHONPATH=src python src/streaming/producer.py                       # all test days, a few hours
```

**12. Dashboard** (on the host, needs `streamlit` and `plotly` from `requirements.txt`)
```bash
python -m streamlit run dashboard/app.py
```
- *Na żywo*: the chance that the delay grows by 3+ / 5+ min by the 3rd stop, per train, from
  `GET $FASTAPI_URL/predictions` (default `http://localhost:8000`, served by `src/api/main.py` in step 11):
  `trip_id`, `route_id`, `current_station`, `target_station`, `stops_ahead`, `current_delay_min`,
  `p_grow_3min`, `p_grow_5min` (0–1), `predicted_at`.
- *Analiza historyczna*: delays in `data/clean/clean_stops.parquet` (step 3).
- *Model*: the final check on the test days (step 10: `data/horizons/k3/classifier_test/`, or
  `classifier_test_upgrade/` of the [second check](docs/classifiers.md#second-check-on-the-test-days-the-model-with-the-new-features)
  when it exists), the horizons (step 9) and the feature importance (`src/models/classification/feature_importance.py`).
  A missing file only hides its part of the tab.

To stop the containers: `docker compose down`.

If Spark cannot delete old results ("Unable to clear output directory"), the files belong to another
user, for example after switching between Docker Engine and Docker Desktop:
`sudo chown -R $USER:$USER data/clean`.

Design decisions and the reasons behind them are described in [docs/decisions.md](docs/decisions.md).
All features, their meaning and empty values, and how to start a model: [docs/features.md](docs/features.md).

## Results

The laziest forecast possible, *"the delay will not change"*, is within 1 minute for about 95% of hops.

- **Minutes: it cannot be beaten.** The regression (Linear Regression, Random Forest, GBT) is worse
  than it on MAE at every horizon of 1 to 10 stops ahead: [docs/horizons.md](docs/horizons.md).
- **So the model answers another question:** *what is the chance that the delay of this train grows
  by 3+ (or 5+) minutes over the next 3 stops?* Why: [docs/problem_framing.md](docs/problem_framing.md).
- **This it does better than a simple rule.** On the test days (26-28 Nov) GBT beats the best
  one-feature rule by +18% PR-AUC (growth ≥ 3 min) and +29% (≥ 5 min), on every day, and its chances
  are close to the real frequencies. With the same number of alarms it finds 14–20% more growth events
  than the rule: [docs/classifiers.md](docs/classifiers.md).
- **The new features** (how much time the timetable gives, the train ahead, today's losses on the way)
  add +3% … +10% PR-AUC on the validation day at every horizon, and +5% on the test days
  (before them the model beat the rule by +12% and +22%):
  [docs/classifiers.md](docs/classifiers.md#new-features-2-dec).

The decision and its cost: [docs/decisions.md](docs/decisions.md#5-the-model-predicts-the-risk-that-the-delay-grows-not-the-delay-in-minutes). 🚆
