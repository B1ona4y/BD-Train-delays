"""Spark Structured Streaming job scoring `train-updates` with GBT models.

Consumes live train departure feature events from Kafka topic `train-updates`,
applies `prepare_features`, scores each event with saved GBT classification
pipelines for `grow_3min` and `grow_5min` (3 stops ahead), resolves stop IDs
to station names, and publishes JSON predictions to `delay-predictions`.

Run inside the Spark/Jupyter container, from the repository root:
  PYTHONPATH=/opt/project/src /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 \
    --conf spark.jars.ivy=/tmp/.ivy2 \
    --packages org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.1 \
    src/streaming/stream_predictor.py

(The connector version in `--packages` must match the Spark version, not the Kafka
version: Spark is 4.0.1 in docker/spark/Dockerfile. Omit `--packages` and `--conf`
if the Kafka SQL connector JAR is already installed in `/opt/spark/jars/`.)

Options:
  --bootstrap   Kafka broker address (default: $KAFKA_BOOTSTRAP or kafka:9092)
  --features    Parquet file used to infer JSON schema
                (default: /opt/project/data/horizons/k3/features.parquet)
  --checkpoint  Spark Structured Streaming checkpoint directory
                (default: /tmp/train-delays-streaming-checkpoint)

Inputs:
  Kafka topic `train-updates` (startingOffsets="latest")
  /opt/project/data/horizons/k3/classifier_test_upgrade/grow_{3,5}min/gbt_pipeline/
    (falls back to `classifier_test/` or `classifier/` if needed)
  /opt/project/data/horizons/k3/features.parquet
  /opt/project/data/weather/stations.csv  (optional stop name lookup)

Outputs:
  Kafka topic `delay-predictions` (JSON keyed by `trip_id` with fields:
    trip_id, route_id, current_station, target_station, stops_ahead,
    current_delay_min, p_grow_3min, p_grow_5min, predicted_at)
"""

import argparse
import os
from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.types import ByteType, DoubleType, IntegerType, LongType, ShortType, StructField, StructType

from models.preprocessing import prepare_features

INPUT_TOPIC = "train-updates"
OUTPUT_TOPIC = "delay-predictions"
HORIZON = 3


def event_schema(parquet_schema: StructType) -> StructType:
    """Schema of one `train-updates` event: the Parquet schema with whole numbers read as double.

    The producer goes through pandas, which keeps an integer column with empty values
    as float, so such a column (e.g. `ahead_arrived`, `path_worst_hop`) arrives as `1.0`.
    `from_json` cannot read `1.0` into an integer field and silently gives null instead,
    so the model would get the Imputer's median. A double field reads both `1` and `1.0`,
    and `prepare_features` casts every numeric feature to double anyway.
    """
    whole_numbers = (ByteType, ShortType, IntegerType, LongType)
    return StructType([
        StructField(f.name, DoubleType() if isinstance(f.dataType, whole_numbers) else f.dataType)
        for f in parquet_schema.fields
    ])


def find_pipeline(threshold_min: int) -> Path:
    base_dirs = [
        Path("/opt/project/data/horizons/k3/classifier_test_upgrade"),
        Path("/opt/project/data/horizons/k3/classifier_test"),
        Path("/opt/project/data/horizons/k3/classifier"),
    ]
    for base in base_dirs:
        sub = base / f"grow_{threshold_min}min"
        if not sub.exists():
            continue
        for candidate in ("gbt_pipeline", "gbt_model", "gbt"):
            p = sub / candidate
            if (p / "metadata").is_dir():
                return p
        for p in sorted(sub.iterdir()):
            if p.is_dir() and "gbt" in p.name.lower() and (p / "metadata").is_dir():
                return p
    raise FileNotFoundError(
        f"No saved GBT PipelineModel found for grow_{threshold_min}min in {base_dirs}"
    )


def first_existing(columns: list[str], candidates: tuple[str, ...]) -> F.Column:
    for name in candidates:
        if name in columns:
            return F.col(name)
    return F.lit(None)


def attach_station_names(spark: SparkSession, df: DataFrame) -> DataFrame:
    """Resolve station_id / next_station_id to human-readable stop names."""
    stations_csv = Path("/opt/project/data/weather/stations.csv")
    if not stations_csv.exists() or "station_id" not in df.columns:
        return df.withColumn("current_station", F.col("station_id").cast("string")).withColumn(
            "target_station", F.col("next_station_id").cast("string")
        )

    st_df = spark.read.option("header", "true").csv(str(stations_csv))
    lookup = (
        st_df.select(
            F.trim(F.col("station_id").cast("string")).alias("_sid"),
            F.trim(F.col("stop_name").cast("string")).alias("_sname"),
        )
        .filter(F.col("_sid").isNotNull() & F.col("_sname").isNotNull())
        .dropDuplicates(["_sid"])
    )

    cur_lookup = lookup.select(F.col("_sid").alias("_cur_id"), F.col("_sname").alias("_cur_name"))
    nxt_lookup = lookup.select(F.col("_sid").alias("_nxt_id"), F.col("_sname").alias("_nxt_name"))

    return (
        df.join(F.broadcast(cur_lookup), F.col("station_id").cast("string") == cur_lookup["_cur_id"], "left")
        .join(F.broadcast(nxt_lookup), F.col("next_station_id").cast("string") == nxt_lookup["_nxt_id"], "left")
        .withColumn("current_station", F.coalesce(F.col("_cur_name"), F.col("station_id").cast("string")))
        .withColumn("target_station", F.coalesce(F.col("_nxt_name"), F.col("next_station_id").cast("string")))
        .drop("_cur_id", "_cur_name", "_nxt_id", "_nxt_name")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", default=os.getenv("KAFKA_BOOTSTRAP", "kafka:9092"))
    parser.add_argument("--features", default="/opt/project/data/horizons/k3/features.parquet")
    parser.add_argument("--checkpoint", default="/tmp/train-delays-streaming-checkpoint")
    args = parser.parse_args()

    spark = (
        SparkSession.builder.appName("TrainDelays-Kafka-Scoring")
        .master(os.environ.get("SPARK_MASTER", "local[*]"))
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    schema = event_schema(spark.read.parquet(args.features).schema)

    p3 = find_pipeline(3)
    p5 = find_pipeline(5)
    print(f"Loading GBT models:\n  >=3 min: {p3}\n  >=5 min: {p5}")
    model_3 = PipelineModel.load(str(p3))
    model_5 = PipelineModel.load(str(p5))

    raw_stream = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", args.bootstrap)
        .option("subscribe", INPUT_TOPIC)
        .option("startingOffsets", "latest")
        .option("failOnDataLoss", "false")
        .load()
    )

    events = (
        raw_stream.select(F.from_json(F.col("value").cast("string"), schema).alias("d"))
        .select("d.*")
        .filter(F.col("trip_id").isNotNull())
    )
    events = prepare_features(events)
    base_cols = events.columns

    scored_3 = (
        model_3.transform(events)
        .withColumn("p_grow_3min", vector_to_array(F.col("probability"))[1])
        .select(*base_cols, "p_grow_3min")
    )
    scored_both = (
        model_5.transform(scored_3)
        .withColumn("p_grow_5min", vector_to_array(F.col("probability"))[1])
    )
    scored_named = attach_station_names(spark, scored_both)
    cols = scored_named.columns

    predictions = scored_named.select(
        F.col("trip_id").cast("string").alias("trip_id"),
        first_existing(cols, ("route_id", "route_base")).cast("string").alias("route_id"),
        F.col("current_station"),
        F.col("target_station"),
        F.lit(HORIZON).alias("stops_ahead"),
        first_existing(cols, ("current_delay_min", "current_delay", "departure_delay_min", "arrival_delay_min"))
        .cast("double").alias("current_delay_min"),
        F.round(F.col("p_grow_3min"), 4).alias("p_grow_3min"),
        F.round(F.col("p_grow_5min"), 4).alias("p_grow_5min"),
        F.date_format(F.current_timestamp(), "yyyy-MM-dd'T'HH:mm:ss'Z'").alias("predicted_at"),
    )

    kafka_out = predictions.select(
        F.col("trip_id").alias("key"),
        F.to_json(F.struct("*")).alias("value"),
    )

    query = (
        kafka_out.writeStream.format("kafka")
        .option("kafka.bootstrap.servers", args.bootstrap)
        .option("topic", OUTPUT_TOPIC)
        .option("checkpointLocation", args.checkpoint)
        .outputMode("append")
        .start()
    )

    print(f"Streaming predictions from '{INPUT_TOPIC}' -> '{OUTPUT_TOPIC}' on {args.bootstrap}...")
    query.awaitTermination()


if __name__ == "__main__":
    main()