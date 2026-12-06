"""Build pairs of stops: what is known at stop N -> arrival delay at stop N+k.

Input:  data/clean/model_stops.parquet  (created by clean_data.py)
Output: data/clean/stop_pairs.parquet   one row per pair of stops

k is the prediction horizon (--horizon, default 1 = the next stop). All stops
between N and N+k must be in the data, see docs/horizons.md.

Run from the repository root:
  docker compose exec jupyter /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/project/src/etl/build_pairs.py
"""

import argparse
import os

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window

TRIP_COLUMNS = ["service_date", "trip_id"]
TARGET = "target_next_arrival_delay_min"

CURRENT_STOP_COLUMNS = [
    "route_id", "stop_sequence", "stop_id", "stop_name",
    "scheduled_arrival", "scheduled_departure",
    "arrival_delay_min", "departure_delay_min",
    "arrival_delay_outlier", "departure_delay_outlier",
]


def build_pairs(stops, horizon=1):
    """Join every stop N with stop N+horizon of the same trip.

    A pair is kept only if no stop is missing between N and N+horizon.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")

    trip_order = Window.partitionBy(*TRIP_COLUMNS).orderBy("stop_sequence")

    def back(name, steps):
        return F.lag(name, steps).over(trip_order)

    def ahead(name):
        return F.lead(name, horizon).over(trip_order)

    pairs = stops.select(
        *TRIP_COLUMNS,
        *CURRENT_STOP_COLUMNS,
        back("stop_sequence", 1).alias("prev_stop_sequence"),
        back("departure_delay_min", 1).alias("prev_departure_delay_min"),
        back("stop_sequence", 3).alias("back3_stop_sequence"),
        back("departure_delay_min", 3).alias("back3_departure_delay_min"),
        # The "next_" names come from k = 1; for k > 1 they describe stop N+k.
        ahead("stop_sequence").alias("next_stop_sequence"),
        ahead("stop_id").alias("next_stop_id"),
        ahead("stop_name").alias("next_stop_name"),
        ahead("scheduled_arrival").alias("next_scheduled_arrival"),
        ahead("arrival_delay_min").alias(TARGET),
        # Only for evaluation: it reveals the target, so it is never a feature.
        ahead("arrival_delay_outlier").alias("target_outlier"),
    )

    # Stop numbers in a trip are unique, so "the row k positions away has number N±k"
    # means that no stop is missing in between. Earlier delays across a gap are dropped;
    # pairs across a gap, and the last `horizon` stops of a trip, are removed.
    stop = F.col("stop_sequence")
    return (pairs
            .withColumn("prev_departure_delay_min",
                        F.when(F.col("prev_stop_sequence") == stop - 1, F.col("prev_departure_delay_min")))
            .withColumn("back3_departure_delay_min",
                        F.when(F.col("back3_stop_sequence") == stop - 3, F.col("back3_departure_delay_min")))
            .drop("prev_stop_sequence", "back3_stop_sequence")
            .filter(F.col("next_stop_sequence") == stop + horizon))


def parse_args():
    parser = argparse.ArgumentParser(description="Build stop pairs N -> N+k using Spark")
    parser.add_argument("--input", default="/opt/project/data/clean/model_stops.parquet")
    parser.add_argument("--output", default="/opt/project/data/clean/stop_pairs.parquet")
    parser.add_argument("--master", default=os.environ.get("SPARK_MASTER", "local[*]"))
    parser.add_argument("--horizon", type=int, default=1,
                        help="Predict the arrival delay this many stops ahead (1 = next stop)")
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("--horizon must be at least 1")
    # "overwrite" deletes the output first, so it must never be the input.
    if os.path.abspath(args.output) == os.path.abspath(args.input):
        parser.error("--output must be different from --input")
    return args


def print_report(saved, horizon, stop_rows, neighbour_rows, output):
    pair_rows = saved.count()
    print(f"\nHorizon:                    N -> N+{horizon}")
    print(f"Stop records read:          {stop_rows:,}")
    print(f"Pairs found:                {neighbour_rows:,}")
    print(f"Removed (no target):        {neighbour_rows - pair_rows:,}")
    print(f"Pairs saved:                {pair_rows:,}")
    print("\nMissing delays at stop N (kept, handled later in the Pipeline):")
    saved.select(*[F.sum(F.col(c).isNull().cast("long")).alias(c)
                   for c in ["arrival_delay_min", "departure_delay_min"]]).show()
    print("Pairs per day:")
    saved.groupBy("service_date").count().orderBy("service_date").show()
    print(f"Saved to: {output}")


def main():
    args = parse_args()
    # UTC keeps Spark from shifting times between time zones.
    spark = (SparkSession.builder.appName("RailPredict-Build-Pairs")
             .master(args.master)
             .config("spark.sql.session.timeZone", "UTC")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    try:
        stops = spark.read.parquet(args.input)
        stop_rows = stops.count()

        neighbours = build_pairs(stops, args.horizon)
        neighbour_rows = neighbours.count()

        # The model cannot learn from a pair without a target.
        # Missing delays at stop N are kept.
        pairs = neighbours.filter(F.col(TARGET).isNotNull() & ~F.isnan(TARGET))
        pairs.write.mode("overwrite").parquet(args.output)

        print_report(spark.read.parquet(args.output), args.horizon, stop_rows, neighbour_rows, args.output)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
