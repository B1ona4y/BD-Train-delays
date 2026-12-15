"""Clean raw railway stop data (one row = one stop of one trip).

Reads data/dirty/*.parquet and writes clean_stops.parquet, model_stops.parquet,
quarantined outputs (review_duplicates, invalid_keys, superseded_trips),
and JSON quality reports into data/clean/.

Run:
  docker compose exec jupyter /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 /opt/project/src/etl/clean_data.py
"""

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import StringType
from pyspark.sql.window import Window

LOG = logging.getLogger("railpredict.etl")

REQUIRED_COLUMNS = [
    "service_date", "trip_id", "stop_sequence", "stop_id", "route_id",
    "trip_status", "stop_status", "arrival_delay_min", "departure_delay_min",
    "scheduled_arrival", "scheduled_departure", "predicted_arrival",
    "predicted_departure", "observed_at", "delay_source", "timetable_version",
]
KEY_COLUMNS = ["service_date", "trip_id", "stop_sequence"]
TIMESTAMP_COLUMNS = [
    "scheduled_arrival", "scheduled_departure",
    "predicted_arrival", "predicted_departure", "observed_at",
]
DELAY_COLUMNS = ["arrival_delay_min", "departure_delay_min"]
DROP_ALWAYS_EMPTY = ["feed_id", "trip_start_time"]


def deduplicate_reissued_trips(df):
    """Quarantine duplicate physical trains reissued under another trip_id on the same day."""
    station_col = F.split(F.col("stop_id"), "_").getItem(0)

    signatures = (
        df.withColumn("_route", F.coalesce(F.col("route_id"), F.lit("unknown")))
        .withColumn("_station", station_col)
        .groupBy("service_date", "trip_id")
        .agg(
            F.min("_route").alias("_route"),
            F.min(F.struct("stop_sequence", "scheduled_departure"))
             .getField("scheduled_departure").alias("_first_dep"),
            F.to_json(F.array_sort(F.collect_list(F.struct("stop_sequence", "_station"))))
             .alias("_stations"),
            F.max((F.col("trip_status") == "scheduled").cast("int")).alias("_is_scheduled"),
            F.sum((F.col("delay_source") == "feed").cast("long")).alias("_feed_rows"),
            F.max("timetable_version").alias("_max_tt_ver"),
            F.sum(
                F.col("arrival_delay_min").isNotNull().cast("long")
                + F.col("departure_delay_min").isNotNull().cast("long")
            ).alias("_known_delays"),
            F.max("observed_at").alias("_max_observed_at"),
        )
        .filter(F.col("_first_dep").isNotNull())
    )

    keep_order = (
        Window.partitionBy("service_date", "_route", "_first_dep", "_stations")
        .orderBy(
            F.desc("_is_scheduled"),
            F.desc("_feed_rows"),
            F.desc_nulls_last("_max_tt_ver"),
            F.desc("_known_delays"),
            F.desc_nulls_last("_max_observed_at"),
            F.asc("trip_id"),
        )
    )

    superseded_keys = (
        signatures.withColumn("_rn", F.row_number().over(keep_order))
        .filter(F.col("_rn") > 1)
        .select("service_date", "trip_id")
        .persist(StorageLevel.MEMORY_AND_DISK)
    )
    superseded_trip_count = superseded_keys.count()
    if superseded_trip_count == 0:
        superseded_keys.unpersist()
        return df, df.limit(0), 0

    superseded = df.join(superseded_keys, ["service_date", "trip_id"], "inner").persist(StorageLevel.MEMORY_AND_DISK)
    deduped = df.join(superseded_keys, ["service_date", "trip_id"], "left_anti").persist(StorageLevel.MEMORY_AND_DISK)
    _ = superseded.count(), deduped.count()
    superseded_keys.unpersist()
    return deduped, superseded, superseded_trip_count


def main():
    parser = argparse.ArgumentParser(description="Clean railway stop data using Spark")
    parser.add_argument("--input", default="/opt/project/data/dirty")
    parser.add_argument("--output", default="/opt/project/data/clean")
    parser.add_argument("--master", default=os.environ.get("SPARK_MASTER", "local[*]"))
    parser.add_argument("--outlier-threshold", type=float, default=60.0,
                        help="Flag |delay| above this many minutes (not removed)")
    parser.add_argument("--include-propagated", action="store_true",
                        help="Keep delay_source='propagated' in model_stops.parquet")
    args = parser.parse_args()
    if args.outlier_threshold <= 0:
        parser.error("--outlier-threshold must be greater than zero")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    spark = (
        SparkSession.builder.appName("RailPredict-Clean-Stops")
        .master(args.master)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.autoBroadcastJoinThreshold", "-1")
        .config("spark.sql.shuffle.partitions", "32")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    exact_deduped = multiplicities = conflicting = clean_after_key_dedup = clean = superseded = None
    try:
        raw = spark.read.parquet(args.input)
        missing = sorted(set(REQUIRED_COLUMNS) - set(raw.columns))
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(missing)}")

        raw_rows = raw.count()
        if raw_rows == 0:
            raise ValueError("Input dataset is empty")
        LOG.info("Input records: %s", raw_rows)

        # Trim strings and turn blanks into null before parsing dates/timestamps
        df = raw
        for field in df.schema.fields:
            if isinstance(field.dataType, StringType):
                trimmed = F.trim(F.col(field.name))
                df = df.withColumn(field.name, F.when(trimmed == "", F.lit(None)).otherwise(trimmed))

        df = (
            df.withColumn("service_date", F.to_date("service_date", "yyyy-MM-dd"))
            .withColumn("stop_sequence", F.col("stop_sequence").cast("long"))
        )
        for name in DELAY_COLUMNS:
            df = df.withColumn(name, F.col(name).cast("double"))
        for name in TIMESTAMP_COLUMNS:
            df = df.withColumn(name, F.to_timestamp(name, "yyyy-MM-dd HH:mm:ss"))

        removed_empty_columns = [
            name for name in DROP_ALWAYS_EMPTY
            if name in df.columns and df.filter(F.col(name).isNotNull()).limit(1).count() == 0
        ]
        df = df.drop(*removed_empty_columns)

        # Quarantine rows without a valid key
        invalid_key = (
            F.col("service_date").isNull()
            | F.col("trip_id").isNull()
            | F.col("stop_sequence").isNull()
            | (F.col("stop_sequence") < 0)
        )
        invalid = df.filter(invalid_key)
        with_keys = df.filter(~invalid_key)
        invalid_rows = invalid.count()

        # Drop exact row duplicates, quarantine conflicting copies of the same key
        exact_deduped = with_keys.dropDuplicates().persist(StorageLevel.MEMORY_AND_DISK)
        exact_duplicates_removed = with_keys.count() - exact_deduped.count()

        multiplicities = (
            exact_deduped.groupBy(*KEY_COLUMNS)
            .count().filter(F.col("count") > 1)
            .select(*KEY_COLUMNS)
            .persist(StorageLevel.MEMORY_AND_DISK)
        )
        conflicting_key_count = multiplicities.count()

        conflicting = exact_deduped.join(multiplicities, KEY_COLUMNS, "inner").persist(StorageLevel.MEMORY_AND_DISK)
        clean_after_key_dedup = (
            exact_deduped.join(multiplicities, KEY_COLUMNS, "left_anti")
            .persist(StorageLevel.MEMORY_AND_DISK)
        )
        conflicting_rows = conflicting.count()
        _ = clean_after_key_dedup.count()

        exact_deduped.unpersist()
        multiplicities.unpersist()

        clean, superseded, superseded_trip_count = deduplicate_reissued_trips(clean_after_key_dedup)
        if clean is not clean_after_key_dedup:
            clean_after_key_dedup.unpersist()

        clean_rows = clean.count()
        superseded_rows = superseded.count()
        assert raw_rows == (
            invalid_rows + exact_duplicates_removed + conflicting_rows + superseded_rows + clean_rows
        ), "Row accounting mismatch in clean_stops"

        stats = clean.agg(
            F.count("*").alias("rows"),
            F.sum(F.col("arrival_delay_min").isNull().cast("long")).alias("missing_arrival_delay"),
            F.sum(F.col("departure_delay_min").isNull().cast("long")).alias("missing_departure_delay"),
            F.sum((F.col("trip_status") == "cancelled").cast("long")).alias("cancelled"),
            F.sum((F.col("stop_status") == "skipped").cast("long")).alias("skipped"),
        ).first().asDict()
        null_counts = clean.agg(
            *[F.sum(F.col(c).isNull().cast("long")).alias(c) for c in clean.columns]
        ).first().asDict()

        # Filter stops eligible for modeling (scheduled, non-skipped, feed delays) and flag outliers.
        scheduled = clean.filter(F.col("trip_status") == "scheduled")
        scheduled_rows = scheduled.count()
        excluded_trip_status = clean_rows - scheduled_rows

        non_skipped = scheduled.filter(F.col("stop_status").isNull() | (F.col("stop_status") != "skipped"))
        non_skipped_rows = non_skipped.count()
        excluded_skipped = scheduled_rows - non_skipped_rows

        if args.include_propagated:
            model_base, excluded_delay_source = non_skipped, 0
        else:
            model_base = non_skipped.filter(F.col("delay_source") == "feed")
            excluded_delay_source = non_skipped_rows - model_base.count()

        threshold = args.outlier_threshold
        model_stops = (
            model_base
            .withColumn("arrival_delay_outlier",
                        F.coalesce(F.abs(F.col("arrival_delay_min")) > F.lit(threshold), F.lit(False)))
            .withColumn("departure_delay_outlier",
                        F.coalesce(F.abs(F.col("departure_delay_min")) > F.lit(threshold), F.lit(False)))
        )

        model_stats = model_stops.agg(
            F.count("*").alias("rows"),
            F.sum(F.col("arrival_delay_outlier").cast("long")).alias("arrival_outlier_rows"),
            F.sum(F.col("departure_delay_outlier").cast("long")).alias("departure_outlier_rows"),
            F.sum(F.col("arrival_delay_min").isNull().cast("long")).alias("missing_arrival_delay"),
            F.sum(F.col("departure_delay_min").isNull().cast("long")).alias("missing_departure_delay"),
        ).first().asDict()
        model_rows = model_stats["rows"]
        assert clean_rows == (excluded_trip_status + excluded_skipped + excluded_delay_source + model_rows), (
            "Row accounting mismatch in model_stops"
        )

        output = args.output.rstrip("/")
        clean.write.mode("overwrite").parquet(f"{output}/clean_stops.parquet")
        model_stops.write.mode("overwrite").parquet(f"{output}/model_stops.parquet")
        conflicting.write.mode("overwrite").parquet(f"{output}/review_duplicates.parquet")
        invalid.write.mode("overwrite").parquet(f"{output}/invalid_keys.parquet")
        superseded.write.mode("overwrite").parquet(f"{output}/superseded_trips.parquet")

        now = datetime.now(timezone.utc).isoformat()
        output_path = Path(output)
        output_path.mkdir(parents=True, exist_ok=True)

        report = {
            "generated_at_utc": now,
            "input_path": args.input,
            "output_path": args.output,
            "original_rows": raw_rows,
            "exact_duplicate_rows_removed": exact_duplicates_removed,
            "invalid_key_rows_quarantined": invalid_rows,
            "conflicting_keys": conflicting_key_count,
            "conflicting_rows_quarantined": conflicting_rows,
            "superseded_trips_quarantined": superseded_trip_count,
            "superseded_trip_rows_quarantined": superseded_rows,
            "clean_rows": clean_rows,
            "clean_statistics": stats,
            "missing_by_column_after_cleaning": null_counts,
            "all_null_columns_removed": removed_empty_columns,
        }
        (output_path / "quality_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
        )

        model_report = {
            "generated_at_utc": now,
            "input_dataset": f"{output}/clean_stops.parquet",
            "output_dataset": f"{output}/model_stops.parquet",
            "starting_clean_rows": clean_rows,
            "excluded_trip_status_not_scheduled": excluded_trip_status,
            "excluded_skipped_stops": excluded_skipped,
            "excluded_non_feed_delay_source": excluded_delay_source,
            "include_propagated": args.include_propagated,
            "outlier_threshold_abs_minutes": threshold,
            "model_statistics": model_stats,
        }
        (output_path / "model_filter_report.json").write_text(
            json.dumps(model_report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
        )

        LOG.info("Clean: %s | Model: %s", clean_rows, model_rows)
        LOG.info("Quarantined - invalid: %s, conflicting: %s (%s keys), superseded: %s (%s trips), exact dups: %s",
                 invalid_rows, conflicting_rows, conflicting_key_count,
                 superseded_rows, superseded_trip_count, exact_duplicates_removed)
        LOG.info("Model exclusions - status: %s, skipped: %s, delay_source: %s | Outliers (>%.0fm): arr=%s, dep=%s",
                 excluded_trip_status, excluded_skipped, excluded_delay_source,
                 threshold, model_stats["arrival_outlier_rows"], model_stats["departure_outlier_rows"])
    finally:
        for df_cached in (clean, superseded, conflicting, clean_after_key_dedup, multiplicities, exact_deduped):
            if df_cached is not None:
                df_cached.unpersist()
        spark.stop()


if __name__ == "__main__":
    main()
