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

You need Docker with Docker Compose. Memory for Docker (Docker Desktop: Settings → Resources):
**6 GB** to show the demo (steps 11–12), about **10 GB** to train the classifiers on all 66 days
(steps 9–10, see [decision 6](docs/decisions.md#6-classifier-rows-are-split-into-small-parts-and-cached-on-disk)).
With less, Spark executors are killed (exit code 137).
Run all commands from the repository root. The raw data (28 Sep – 2 Dec 2026, 66 days) is already in `data/dirty/`.
To show the demo on another computer without training: [Demo on another computer](#demo-on-another-computer-no-training).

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
Which features the classifier uses (permutation importance on the validation days, a few minutes):
```bash
docker compose exec jupyter /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
  /opt/project/src/models/classification/feature_importance.py \
  --input /opt/project/data/horizons/k3/features.parquet \
  --model-dir /opt/project/data/horizons/k3/classifier
```

With 66 days, step 9 takes hours per k and has not been completed yet: the tables in
`docs/classifiers.md` are from 15 days (17 Nov – 1 Dec).

**10. Final check on the test days** (once, for the chosen model: k = 3, GBT)
```bash
docker compose exec jupyter /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
  /opt/project/src/models/classification/train_classifiers.py --final --models gbt --rule edge_share_gain_3min \
  --gbt-max-depth 7 --gbt-max-iter 100 \
  --input /opt/project/data/horizons/k3/features.parquet \
  --output-dir /opt/project/data/horizons/k3/classifier_test
```
The test days are 29 Nov – 2 Dec. `--gbt-max-depth 7 --gbt-max-iter 100` come from the
[parameter search](docs/classifiers.md#parameter-search-3-dec) (not the defaults yet).
Done on 3 Dec for growth ≥ 3 min: [results](docs/classifiers.md#final-check-on-the-test-days-29-nov--2-dec).
Growth ≥ 5 min is not done yet: add `--thresholds 5` (under an hour, see below). The script writes
`test_metrics.json` only at the end of the run, with the thresholds of that run only, so keep a copy and
merge the two blocks. The two checks of the old split (test 26–28 Nov) are kept locally in
`data/archive/before_66days/`.

**Training time.** GBT builds its trees one after another. Since 7 Dec `train_classifiers.py` gives Spark
a checkpoint directory (`<output-dir>/_checkpoints`, deleted at the end), so a tree no longer gets slower
with every tree before it: about 20 s per tree, instead of 47 s at the start and 111 s at the end before.
GBT with depth 7 and 100 iterations for one threshold took 37 min on 4.4 million rows (the final check
of 3 Dec: about 2 hours on 5.9 million rows, in Docker Desktop). The log prints the time of the
preparation and of every model. Spark warns that the checkpoint directory "must not be on the local
filesystem": here it is fine, all containers share `data/`.

**11. Real-time predictions (Kafka + Spark Streaming + FastAPI)** (in separate terminals, after step 10)

The demo needs much less memory than training. 6 GB for Docker are enough with one Spark worker and
without `kafka-ui` (the demo used 3.4 GB of them):
```bash
docker compose up -d --scale spark-worker=1 spark-master spark-worker jupyter kafka kafka-init
```

Start the Spark Structured Streaming scorer first (it subscribes to `latest` offsets on `train-updates`).
It is ready when it prints `Streaming predictions from 'train-updates' -> 'delay-predictions'`:
```bash
docker compose exec -e PYTHONPATH=/opt/project/src jupyter /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g \
  --conf spark.jars.ivy=/tmp/.ivy2 \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.1 \
  /opt/project/src/streaming/stream_predictor.py
```
For each threshold it loads the first GBT it finds in `data/horizons/k3/`: `classifier_test_upgrade/`,
then `classifier_test/`, then `classifier/`. Now these are the final model of step 10 for growth ≥ 3 min
and the model of 3 Dec (15 days) for ≥ 5 min. Step 10 has not been run for ≥ 5 min yet, and the two
models come from different runs. So for some trains the chance of ≥ 5 min is higher than the chance
of ≥ 3 min.
*(The connector version in `--packages` follows the Spark version (4.0.1, `docker/spark/Dockerfile`), not the
Kafka image `apache/kafka:4.1.0`; check with `spark-submit --version`.)*

Start the FastAPI service on the host (`http://localhost:8000/predictions` and `/health`).
It may start before Kafka: it connects again every few seconds, `/health` then shows `degraded`
and `/predictions` answers 503 until it is connected:
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Replay test-day departures (`service_date >= TEST_START`) into Kafka topic `train-updates`.
These events feed the whole chain: nothing new reaches the dashboard until the producer runs.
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
It opens at http://localhost:8501. The live table does not refresh by itself: press **↻ Odśwież**.
Also worth showing: http://localhost:8080 (Spark master: the worker and the running scorer),
http://localhost:4040 (the scorer, tab *Structured Streaming*) and http://localhost:8000/docs (the API).
- *Na żywo*: the chance that the delay grows by 3+ / 5+ min by the 3rd stop, per train, from
  `GET $FASTAPI_URL/predictions` (default `http://localhost:8000`, served by `src/api/main.py` in step 11):
  `trip_id`, `route_id`, `current_station`, `target_station`, `stops_ahead`, `current_delay_min`,
  `p_grow_3min`, `p_grow_5min` (0–1), `predicted_at`.
- *Analiza historyczna*: delays in `data/clean/clean_stops.parquet` (step 3).
- *Model*: the final check on the test days (step 10: `data/horizons/k3/classifier_test/`, or
  `classifier_test_upgrade/` of the [second check](docs/classifiers.md#second-check-on-the-test-days-the-model-with-the-new-features)
  when it exists), the horizons (step 9) and the feature importance (`src/models/classification/feature_importance.py`).
  A missing file only hides its part of the tab. The test part shows the final check of 3 Dec for
  growth ≥ 3 min; for ≥ 5 min it shows "Brak wyników" until step 10 is run for it. The horizons and
  the feature importance are still from 15 days.

To stop the containers: `docker compose stop` (`docker compose down` also deletes them, and the next
start downloads the Kafka connector of step 11 again).

## Demo on another computer (no training)

Training needs about 10 GB for Docker and several hours. To show only the demo (steps 11–12) on another
computer, take the results with you instead of computing them again.

**On the computer with the results**, after committing:
```bash
bash scripts/pack_demo.sh     # writes ../BD-Train-delays-demo-<date>.tar.gz, about 700 MB
```
It packs the files in git (code, raw data, weather) and the results the demo reads:
`data/clean/clean_stops.parquet`, `data/horizons/k3/features.parquet`, the models and checks in
`data/horizons/k3/classifier_test/` and `classifier/`, and the metrics of the other horizons.

**On the other computer** (Docker with 6 GB of memory, Python 3.10+, the internet the first time):
```bash
tar -xzf BD-Train-delays-demo-<date>.tar.gz && cd BD-Train-delays
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
docker compose build
```
Then steps 11 and 12. Do one full run with the internet before the demo: the first start downloads the
Kafka image and the Kafka connector for Spark. On Windows (PowerShell), activate the environment with
`.venv\Scripts\Activate.ps1` and start the producer with `$env:PYTHONPATH="src"; python src/streaming/producer.py`.

If Spark cannot delete old results ("Unable to clear output directory"), the files belong to another
user, for example after switching between Docker Engine and Docker Desktop:
`sudo chown -R $USER:$USER data/clean`.

With Docker Desktop, a container can keep reading the old version of a file in `src/` for minutes after
it was edited on the host (a run then fails with an error from code that is no longer there). Compare
`md5sum src/<file>` with `docker compose exec jupyter md5sum /opt/project/src/<file>`; if they differ,
`docker compose restart jupyter`.

Design decisions and the reasons behind them are described in [docs/decisions.md](docs/decisions.md).
Changes of the data, the split and the model, with their effect: [CHANGELOG.md](CHANGELOG.md).
All features, their meaning and empty values, and how to start a model: [docs/features.md](docs/features.md).

## Results

The laziest forecast possible, *"the delay will not change"*, is within 1 minute for about 95% of hops.

- **Minutes: it cannot be beaten.** The regression (Linear Regression, Random Forest, GBT) is worse
  than it on MAE at every horizon of 1 to 10 stops ahead: [docs/horizons.md](docs/horizons.md).
  With 66 days of data it is still worse (k = 3: +4% MAE for the best model).
- **So the model answers another question:** *what is the chance that the delay of this train grows
  by 3+ (or 5+) minutes over the next 3 stops?* Why: [docs/problem_framing.md](docs/problem_framing.md).
- **Final check on 66 days of data** (k = 3, growth ≥ 3 min). GBT with depth 7 and 100 iterations was
  trained on 28 Sep – 28 Nov and checked once on the test days 29 Nov – 2 Dec, which had not been used
  before. Its PR-AUC is **0.314**, against **0.246** for the best simple rule (**+27%**), and it is better
  on each of the 4 days. At 30% of the events caught, 39% of its alarms are right (rule: 30%,
  random: 6%), and its chances are close to the real frequencies. Growth ≥ 5 min is not checked yet:
  [docs/classifiers.md](docs/classifiers.md#final-check-on-the-test-days-29-nov--2-dec),
  [CHANGELOG.md](CHANGELOG.md).
- **With 15 days of data (17 Nov – 1 Dec), the earlier steps.** On the validation days (26–28 Nov) GBT beats the best
  one-feature rule at every horizon, on every day: at k = 3 by +16% PR-AUC (growth ≥ 3 min) and +25%
  (≥ 5 min), and its chances are close to the real frequencies. The same days, as the test days of the
  old split, gave +18% and +29%; with the same number of alarms the model found 14–20% more growth events
  than the rule: [docs/classifiers.md](docs/classifiers.md).
- **More data and larger trees help, other settings do not** (3 Dec, k = 3): one more day of data adds
  +3% / +8% PR-AUC; GBT with depth 7 and 100 iterations instead of 5 and 50 adds +3.7% / +2.4%
  (+20% / +28% over the rule). Random parts of the rows or features and higher weights for recent days
  do not help: [docs/classifiers.md](docs/classifiers.md#parameter-search-3-dec).
- **The new features** (how much time the timetable gives, the train ahead, today's losses on the way)
  add +3% … +10% PR-AUC on the validation day of the old split (25 Nov) at every horizon, and +5% on its test days
  (before them the model beat the rule by +12% and +22%):
  [docs/classifiers.md](docs/classifiers.md#new-features-2-dec).

The decision and its cost: [docs/decisions.md](docs/decisions.md#5-the-model-predicts-the-risk-that-the-delay-grows-not-the-delay-in-minutes). 🚆
