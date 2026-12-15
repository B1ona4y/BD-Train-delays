"""Spark Structured Streaming scorer: `train-updates` -> GBT models (k=3) -> `delay-predictions`.

Run inside the jupyter container (connector version matches Spark 4.0.1):
  docker compose exec -e PYTHONPATH=/opt/project/src jupyter /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1g \
    --conf spark.jars.ivy=/tmp/.ivy2 \
    --packages org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.1 \
    /opt/project/src/streaming/stream_predictor.py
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
MODEL_DIRS = (
    Path("/opt/project/data/horizons/k3/classifier_test"),
    Path("/opt/project/data/horizons/k3/classifier"),
)
STATIONS_CSV = Path("/opt/project/data/weather/stations.csv")


def event_schema(parquet_schema: StructType) -> StructType:
    """Read integer fields as double: pandas serializes nullable ints as 1.0,
    which from_json would otherwise parse as null.
    """
    ints = (ByteType, ShortType, IntegerType, LongType)
    return StructType([
        StructField(f.name, DoubleType() if isinstance(f.dataType, ints) else f.dataType)
        for f in parquet_schema.fields
    ])


def find_pipeline(threshold_min: int) -> Path:
    for base in MODEL_DIRS:
        p = base / f"grow_{threshold_min}min" / "gbt_pipeline"
        if (p / "metadata").is_dir():
            return p
    raise FileNotFoundError(f"No GBT pipeline for grow_{threshold_min}min in {MODEL_DIRS}")


def attach_station_names(spark: SparkSession, df: DataFrame) -> DataFrame:
    """Map station_id and next_station_id to stop names using data/weather/stations.csv."""
    if not STATIONS_CSV.exists():
        return (
            df.withColumn("current_station", F.col("station_id").cast("string"))
            .withColumn("target_station", F.col("next_station_id").cast("string"))
        )

    lookup = (
        spark.read.option("header", "true").csv(str(STATIONS_CSV))
        .select(F.trim("station_id").alias("_id"), F.trim("stop_name").alias("_name"))
        .dropna()
        .dropDuplicates(["_id"])
    )
    cur = lookup.toDF("_cur_id", "_cur_name")
    nxt = lookup.toDF("_nxt_id", "_nxt_name")

    return (
        df.join(F.broadcast(cur), F.col("station_id").cast("string") == cur["_cur_id"], "left")
        .join(F.broadcast(nxt), F.col("next_station_id").cast("string") == nxt["_nxt_id"], "left")
        .withColumn("current_station", F.coalesce("_cur_name", F.col("station_id").cast("string")))
        .withColumn("target_station", F.coalesce("_nxt_name", F.col("next_station_id").cast("string")))
        .drop("_cur_id", "_cur_name", "_nxt_id", "_nxt_name")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Kafka train updates with saved GBT models.")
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
    p3, p5 = find_pipeline(3), find_pipeline(5)
    print(f"Loading GBT models:\n  >=3 min: {p3}\n  >=5 min: {p5}")
    model_3, model_5 = PipelineModel.load(str(p3)), PipelineModel.load(str(p5))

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
        .withColumn("p_grow_3min", vector_to_array("probability")[1])
        .select(*base_cols, "p_grow_3min")
    )
    scored = (
        model_5.transform(scored_3)
        .withColumn("p_grow_5min", vector_to_array("probability")[1])
    )
    scored = attach_station_names(spark, scored)

    predictions = scored.select(
        F.col("trip_id").cast("string").alias("trip_id"),
        F.col("route_base").cast("string").alias("route_id"),
        F.col("current_station"),
        F.col("target_station"),
        F.lit(HORIZON).alias("stops_ahead"),
        F.col("current_delay").alias("current_delay_min"),
        F.round("p_grow_3min", 4).alias("p_grow_3min"),
        F.round("p_grow_5min", 4).alias("p_grow_5min"),
        F.date_format(F.current_timestamp(), "yyyy-MM-dd'T'HH:mm:ss'Z'").alias("predicted_at"),
    )

    query = (
        predictions.select(F.col("trip_id").alias("key"), F.to_json(F.struct("*")).alias("value"))
        .writeStream.format("kafka")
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
