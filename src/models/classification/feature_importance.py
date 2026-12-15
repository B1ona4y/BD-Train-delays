"""Which features does a trained delay-growth classifier really use?

Two measures, on the validation days only (the test days are never read):

1. Built-in importance of the GBT trees: how much each feature improved the splits while
   training. It favours features with many different values, and it says nothing about new data.
2. Permutation importance: shuffle one feature across the validation rows, so it no longer
   matches the rest of the row, and measure how much PR-AUC drops. A large drop = the model
   needs this feature. About 0 = the model does not use it (or another feature carries the
   same information: then shuffling one of the two hardly hurts, see the groups).
   Groups of related features (for example all weather features) are also shuffled together,
   with the same order for all of them, to show which kind of information matters.

The model is not trained again: the pipelines saved by src/models/classification/train_classifiers.py are loaded.
The feature names are read from the saved pipeline, so features.parquet must be the file
the model was trained on.

Speed: several shuffled copies ("variants") of the validation rows are made in pandas and
scored by the model in one Spark job (BATCH_SIZE). The optimizer rule ConvertToLocalRelation
is switched off: for a table made from pandas it would run the whole model on the driver,
row by row (15 s for one copy instead of about 1 s on the cluster).

Sample: all copies of one batch are held by the driver at once, so not all validation rows are used
(about 940,000 on the 10 days of 19-28 Nov). About SAMPLE_ROWS of them are taken, the same share of
every day: the sample keeps the mix of days of the whole validation, and its PR-AUC estimates the
PR-AUC of all rows. The rows are picked by a hash of their key, so a run takes the same rows every
time and for every threshold.

Run inside the Spark/Jupyter container, from the repository root, e.g. for horizon k = 3:
  docker compose exec jupyter /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
    /opt/project/src/models/classification/feature_importance.py \
    --input /opt/project/data/horizons/k3/features.parquet \
    --model-dir /opt/project/data/horizons/k3/classifier

Options:
  --input       the features the model was trained on
  --model-dir   --output-dir of train_classifiers.py (validation run, not --final)
  --thresholds  the events to explain, in minutes of growth; each needs a saved GBT in --model-dir

Output: <model-dir>/feature_importance_gbt.json, and tables in the log.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.ml.feature import ImputerModel, StringIndexerModel, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window

from common.split_dates import TEST_START, VALIDATION_START
from etl.build_features import TARGET
from models.classification.train_classifiers import binary_metrics

MODEL = "gbt"
SAMPLE_ROWS = 100_000  # validation rows used
BATCH_SIZE = 8         # shuffled copies scored in one Spark job; the driver holds all of them at once
SEED = 42              # picks the sample and the shuffling order

# Related features, shuffled together. A feature that is not in the model is skipped.
GROUPS = {
    "current delay": ["arrival_delay_min", "departure_delay_min"],
    "trip history": ["prev_hop_delay_change", "dwell_delay_change", "delay_change_3_stops"],
    "other trains, last hour": ["edge_recent_trains", "edge_recent_delay_change",
                                "station_recent_trains", "station_recent_dwell_change"],
    "recent losses on the way": ["path_recent_max_change", "path_recent_sum_change", "path_recent_trains"],
    "train ahead": ["ahead_gap_min", "ahead_delay_min", "ahead_arrived", "ahead_hop_change"],
    "network load": ["station_trains_per_hour", "station_trains_per_day"],
    "segment history (N -> N+k)": ["edge_history_hops", "edge_typical_delay_change", "edge_share_gain_3min",
                                   "edge_share_recover_3min"],
    "single hops history": ["path_min_history_hops", "path_typical_delay_change", "path_max_share_gain_3min",
                            "path_chance_any_gain_3min", "path_worst_hop"],
    "timetable": ["departure_hour", "day_of_week", "scheduled_travel_min", "scheduled_dwell_min",
                  "is_commuter_peak"],
    "timetable pace": ["scheduled_travel_ratio", "scheduled_speed_kmh"],
    "place in the trip": ["stop_sequence", "stops_to_end"],
    "route": ["route_base", "carrier", "is_bus", "at_big_city", "to_big_city"],
    "weather": ["weather_temperature_c", "weather_precipitation_mm", "weather_snowfall_3h_cm",
                "weather_snow_depth_cm", "weather_wind_gust_kmh"],
}


def stage(pipeline, kind):
    found = [s for s in pipeline.stages if isinstance(s, kind)]
    if len(found) != 1:
        raise ValueError(f"Expected one {kind.__name__} in the pipeline, found {len(found)}")
    return found[0]


def model_inputs(pipeline):
    """Names of the raw columns the pipeline reads, and of the slots of its feature vector."""
    categorical = list(stage(pipeline, StringIndexerModel).getInputCols())
    numeric = [c[:-len("_num")] for c in stage(pipeline, ImputerModel).getInputCols()]
    slots = []
    for column in stage(pipeline, VectorAssembler).getInputCols():
        for suffix in ("_index", "_filled"):
            if column.endswith(suffix):
                column = column[:-len(suffix)]
        slots.append(column)
    return categorical, numeric, slots


def current_delay():
    return F.coalesce(F.col("departure_delay_min"), F.col("arrival_delay_min")).cast("double")


def usable(df):
    """The rows train_classifiers evaluates: with a current delay and a target."""
    return df.filter(current_delay().isNotNull() & F.col(TARGET).isNotNull())


def sample_per_day(df, rows, seed):
    """About `rows` rows, the same share of every day; all rows if there are not more.

    The rows of a day are ordered by a hash of their key and the first ones are kept, so the same
    rows are taken on every run. Returns the sample and the number of rows before sampling.
    """
    per_day = {r["service_date"]: r["count"] for r in df.groupBy("service_date").count().collect()}
    total = sum(per_day.values())
    if total <= rows:
        return df, total
    keep = F.create_map(*[F.lit(v) for day, n in per_day.items() for v in (day, round(n * rows / total))])
    key = ["trip_id", "stop_sequence"]
    order = Window.partitionBy("service_date").orderBy(F.xxhash64(F.lit(seed), *key), *key)
    sample = (df.withColumn("_rank", F.row_number().over(order))
              .filter(F.col("_rank") <= keep[F.col("service_date")])
              .drop("_rank"))
    return sample, total


def prepare(df, categorical, numeric, threshold):
    """The same preparation as train_models.prepare_features + the event of train_classifiers.

    df: usable rows (see usable).
    """
    return df.select(
        *[F.coalesce(F.col(c).cast("string"), F.lit("unknown")).alias(c) for c in categorical],
        *[F.col(c).cast("double").alias(f"{c}_num") for c in numeric],
        ((F.col(TARGET) - current_delay()) >= threshold).cast("int").alias("event"),
    )


def score_batch(spark, pipeline, rows, variants, rng):
    """Score several shuffled copies of the rows in one Spark job.

    rows: pandas table with a row number "rid". variants: one list of columns per copy;
    the columns of one list are shuffled with the same order (an empty list = no shuffle).
    Returns one array of probabilities per variant, in the order of rid.
    """
    n = len(rows)
    copies = []
    for v, columns in enumerate(variants):
        copy = rows.copy() if columns else rows
        order = rng.permutation(n)
        for column in columns:
            copy[column] = copy[column].to_numpy()[order]
        copies.append(copy.assign(variant=v))
    scored = (pipeline.transform(spark.createDataFrame(pd.concat(copies, ignore_index=True)))
              .select("variant", "rid", vector_to_array("probability")[1].alias("p"))
              .toPandas())
    result = []
    for v in range(len(variants)):
        part = scored[scored["variant"] == v].sort_values("rid")
        if len(part) != n or part["p"].isna().any():
            raise ValueError(f"Variant {v}: expected {n} probabilities, got {len(part)}")
        result.append(part["p"].to_numpy())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="/opt/project/data/horizons/k3/features.parquet",
                        help="The features the model was trained on")
    parser.add_argument("--model-dir", default="/opt/project/data/horizons/k3/classifier",
                        help="--output-dir of train_classifiers.py (validation run, not --final)")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[3.0, 5.0],
                        help="Events to explain: the delay grows by at least this many minutes")
    args = parser.parse_args()

    # Checked before any work: the results are saved only after the last threshold.
    paths = {t: Path(args.model_dir) / f"grow_{t:g}min" / f"{MODEL}_pipeline" for t in args.thresholds}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        parser.error(f"no saved model in {', '.join(missing)}: train it, or leave its threshold out of --thresholds")

    spark = (SparkSession.builder.appName("TrainDelays-Feature-Importance")
             .master(os.environ.get("SPARK_MASTER", "local[*]"))
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.execution.arrow.pyspark.enabled", "true")
             # See "Speed" above: score the copies on the cluster, not on the driver.
             .config("spark.sql.optimizer.excludedRules",
                     "org.apache.spark.sql.catalyst.optimizer.ConvertToLocalRelation")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    try:
        started = time.time()
        # Only the validation days: the model was trained on the days before them.
        validation = usable(spark.read.parquet(args.input)
                            .filter((F.col("service_date") >= F.lit(VALIDATION_START)) &
                                    (F.col("service_date") < F.lit(TEST_START))))
        validation, available = sample_per_day(validation, SAMPLE_ROWS, SEED)
        results = {"input": args.input, "model_dir": args.model_dir, "model": MODEL,
                   "validation_start": str(VALIDATION_START), "test_start": str(TEST_START),
                   "sample_rows": SAMPLE_ROWS, "thresholds": {}}
        rng = np.random.default_rng(SEED)

        for threshold in args.thresholds:
            name = f"grow_{threshold:g}min"
            pipeline = PipelineModel.load(str(paths[threshold]))
            categorical, numeric, slots = model_inputs(pipeline)
            importances = pipeline.stages[-1].featureImportances.toArray()
            if len(importances) != len(slots):
                raise ValueError(f"{len(importances)} importances for {len(slots)} features")

            # The sample is kept on the driver, shuffled there, and sent to Spark in batches.
            rows = prepare(validation, categorical, numeric, threshold).toPandas()
            if rows.empty:
                raise ValueError("No validation rows: check --input and split_dates.py")
            rows["rid"] = np.arange(len(rows))
            y = rows["event"].to_numpy()
            columns_of = {c: c for c in categorical} | {c: f"{c}_num" for c in numeric}

            print(f"\n========== {MODEL}, event: delay grows by >= {threshold:g} min ==========")
            print(f"Validation rows: {len(y):,} of {available:,}"
                  f"{' (sample, the same share of every day)' if len(y) < available else ''},"
                  f" events: {int(y.sum()):,} ({y.mean():.2%})")
            (base_p,) = score_batch(spark, pipeline, rows, [[]], rng)
            base = binary_metrics(y, base_p, 0.3)["pr_auc"]
            print(f"PR-AUC without shuffling: {base:.4f}")

            # Every task = one shuffled copy: (kind, name, raw columns).
            groups_present = {}
            for group, members in GROUPS.items():
                present = [m for m in members if m in columns_of]
                if present:
                    groups_present[group] = present
            tasks = [("feature", f, [columns_of[f]]) for f in slots]
            tasks += [("group", g, [columns_of[m] for m in members]) for g, members in groups_present.items()]
            features = {slot: {"builtin": float(value)} for slot, value in zip(slots, importances)}
            groups = {}
            for start in range(0, len(tasks), BATCH_SIZE):
                batch = tasks[start:start + BATCH_SIZE]
                probabilities = score_batch(spark, pipeline, rows, [columns for _, _, columns in batch], rng)
                for (kind, label, _), p in zip(batch, probabilities):
                    drop = float(base - binary_metrics(y, p, 0.3)["pr_auc"])
                    if kind == "feature":
                        features[label]["pr_auc_drop"] = drop
                    else:
                        groups[label] = {"features": groups_present[label], "pr_auc_drop": drop}
                print(f"  shuffled copies scored: {min(start + BATCH_SIZE, len(tasks))}/{len(tasks)}"
                      f" ({time.time() - started:.0f}s)")

            covered = {m for members in groups_present.values() for m in members}
            missing = [s for s in slots if s not in covered]
            if missing:
                print(f"  not in any group: {missing}")

            ranked = sorted(features.items(), key=lambda kv: kv[1]["pr_auc_drop"], reverse=True)
            print(f"\n  {'#':>2} {'feature':30} {'built-in':>9} {'PR-AUC drop':>12} {'% of PR-AUC':>11}")
            for rank, (feature, v) in enumerate(ranked, 1):
                print(f"  {rank:2} {feature:30} {v['builtin']:9.3f} {v['pr_auc_drop']:+12.4f}"
                      f" {v['pr_auc_drop'] / base:+11.1%}")
            print(f"\n  {'group (shuffled together)':30} {'PR-AUC drop':>12} {'% of PR-AUC':>11}")
            for group, v in sorted(groups.items(), key=lambda kv: kv[1]["pr_auc_drop"], reverse=True):
                print(f"  {group:30} {v['pr_auc_drop']:+12.4f} {v['pr_auc_drop'] / base:+11.1%}")

            results["thresholds"][name] = {
                "validation_rows": len(y), "validation_rows_all": available, "events": int(y.sum()), "pr_auc": base,
                "features": dict(ranked), "groups": groups,
            }

        output = Path(args.model_dir) / f"feature_importance_{MODEL}.json"
        output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved to {output} ({time.time() - started:.0f}s)")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
