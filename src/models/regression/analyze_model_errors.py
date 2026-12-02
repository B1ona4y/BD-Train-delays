"""Analyze validation prediction errors

Run from the project root inside the Spark container:
  PYTHONPATH=/opt/project/src /opt/spark/bin/spark-submit src/models/regression/analyze_model_errors.py

Reads data/clean/train.parquet and the validation prediction Parquet files
produced by src/models/regression/train_models.py. Writes JSON tables and a text summary to
 data/model/error_analysis/.
"""

import argparse
import json
import os
from pathlib import Path

from pyspark.sql import SparkSession, functions as F

from common.split_dates import VALIDATION_START, TEST_START
from etl.build_features import TARGET

MODELS = {
    "linear_regression": "Linear Regression",
    "random_forest": "Random Forest",
    "gbt": "GBT",
}
KEYS = ["service_date", "trip_id", "stop_sequence"]


def is_outlier():
    """A Spark condition: true for outliers, false otherwise (also when target_outlier is empty)."""
    return F.coalesce(F.col("target_outlier"), F.lit(False))


def summarize(df, grouping):
    columns = [F.col(c) for c in grouping]
    return (df.groupBy(*columns)
            .agg(F.count("*").alias("rows"),
                 F.avg(F.abs(F.col("error"))).alias("mae"),
                 F.sqrt(F.avg(F.pow(F.col("error"), 2))).alias("rmse"),
                 F.avg("error").alias("mean_error"))
            .orderBy(*columns))


def records(df):
    return [row.asDict(recursive=True) for row in df.collect()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="/opt/project/data/clean")
    parser.add_argument("--model-dir", default="/opt/project/data/model")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    args = parser.parse_args()

    spark = (SparkSession.builder.appName("TrainDelays-Validation-Error-Analysis")
             .master(os.environ.get("SPARK_MASTER", "local[*]"))
             .config("spark.sql.session.timeZone", "UTC")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    try:
        train = spark.read.parquet(f"{args.data_dir}/train.parquet")
        validation = (train
                      .filter((F.col("service_date") >= F.lit(VALIDATION_START)) &
                              (F.col("service_date") < F.lit(TEST_START)))
                      .select(*KEYS, "carrier", "target_outlier", TARGET,
                              "departure_delay_min", "arrival_delay_min")
                      .withColumn("baseline_prediction", F.coalesce(
                        F.col("departure_delay_min"), F.col("arrival_delay_min"))))

        if validation.filter(F.col("baseline_prediction").isNull() |
                             F.col(TARGET).isNull()).limit(1).count():
            raise ValueError("Validation contains rows missing target or current delay")

        expected = validation.count()
        if expected == 0:
            raise ValueError("No validation rows. Check split_dates.py and train.parquet")

        unique_keys = validation.select(*KEYS).distinct().count()
        if unique_keys != expected:
            raise ValueError(f"Validation keys are not unique: {unique_keys} keys, {expected} rows")

        baseline = (validation
                    .select(*KEYS, "carrier", "target_outlier", TARGET,
                            F.col("baseline_prediction").alias("prediction"))
                    .withColumn("model", F.lit("Baseline")))
        scored_frames = [baseline]
        for model_key in args.models:
            path = f"{args.model_dir}/validation_predictions_{model_key}.parquet"
            predicted = spark.read.parquet(path)
            required = set(KEYS + ["prediction"])
            missing = required.difference(predicted.columns)
            if missing:
                raise ValueError(f"{path} is missing columns: {sorted(missing)}")

            n_predictions = predicted.count()
            n_unique = predicted.select(*KEYS).distinct().count()
            if n_predictions != expected or n_unique != expected:
                raise ValueError(f"{model_key}: expected {expected} unique predictions, "
                                 f"got {n_predictions} rows and {n_unique} unique keys")

            joined = (validation.join(predicted.select(*KEYS, "prediction"), KEYS, "inner")
                      .select(*KEYS, "carrier", "target_outlier", TARGET, "prediction")
                      .withColumn("model", F.lit(MODELS[model_key])))
            if joined.count() != expected:
                raise ValueError(f"{model_key}: not all validation keys matched predictions")
            if joined.filter(F.col("prediction").isNull() |
                             F.isnan("prediction")).limit(1).count():
                raise ValueError(f"{model_key}: missing/NaN predictions")
            scored_frames.append(joined)

        scored = scored_frames[0]
        for frame in scored_frames[1:]:
            scored = scored.unionByName(frame)

        scored = (scored
                  .withColumn("error", F.col("prediction") - F.col(TARGET))
                  .withColumn("outlier_group", F.when(is_outlier(), F.lit("Outlier (>60 min)"))
                              .otherwise(F.lit("Regular (<=60 min)")))
                  .withColumn("actual_delay_group",
                              F.when(F.abs(F.col(TARGET)) <= 5, F.lit("|delay| <= 5 min"))
                              .when(F.abs(F.col(TARGET)) <= 15, F.lit("5 < |delay| <= 15 min"))
                              .when(F.abs(F.col(TARGET)) <= 60, F.lit("15 < |delay| <= 60 min"))
                              .otherwise(F.lit("|delay| > 60 min"))))
        scored.cache()

        result = {
            "split": "validation",
            "validation_start": str(VALIDATION_START),
            "test_start": str(TEST_START),
            "rows_per_model": expected,
            "notes": [
                "All metrics use the same validation stop-hop keys.",
                "MAE/RMSE are in minutes; mean_error = prediction - actual delay.",
                "Outliers are labeled using target_outlier from the prepared dataset.",
                "Delay buckets use the absolute actual delay, including early trains.",
                "This is analysis only; no models are fitted or test data accessed.",
            ],
            "overall": records(summarize(scored, ["model"])),
            "without_outliers": records(summarize(
                scored.filter(~is_outlier()), ["model"])),
            "by_outlier": records(summarize(scored, ["model", "outlier_group"])),
            "by_carrier": records(summarize(scored, ["model", "carrier"])),
            "by_actual_delay": records(summarize(scored, ["model", "actual_delay_group"])),
        }
        output = Path(args.model_dir) / "error_analysis"
        output.mkdir(parents=True, exist_ok=True)
        (output / "validation_error_analysis.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        lines = [f"Validation rows per model: {expected:,}", "", "Overall:"]
        for row in result["overall"]:
            lines.append(f"  {row['model']:18} MAE={row['mae']:.4f} "
                         f"RMSE={row['rmse']:.4f} rows={row['rows']:,}")
        lines.append("\nWithout target outliers:")
        for row in result["without_outliers"]:
            lines.append(f"  {row['model']:18} MAE={row['mae']:.4f} "
                         f"RMSE={row['rmse']:.4f} rows={row['rows']:,}")
        lines.append("\nDetailed carrier, outlier and delay-size breakdowns: validation_error_analysis.json")
        report = "\n".join(lines) + "\n"
        (output / "validation_error_summary.txt").write_text(report, encoding="utf-8")
        print(report)
        print(f"Saved analysis to {output}")
        scored.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
