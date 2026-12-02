"""Build pairs of stops: data about stop N -> arrival delay at stop N+k.

Input:  data/clean/model_stops.parquet   (created by clean_data.py)
Output: data/clean/stop_pairs.parquet    One row per pair of stops

k is the prediction horizon (--horizon, default 1 = the next stop).
With k > 1 the "next" columns and the target describe stop N+k,
and all stops between N and N+k must be in the data. See docs/horizons.md.

Run from the repository root:
  docker compose exec jupyter /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/project/src/etl/build_pairs.py
"""

import argparse
import os

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window

# These two columns together identify one trip on one day.
TRIP_COLUMNS = ["service_date", "trip_id"]
# The value the model will learn to predict.
TARGET = "target_next_arrival_delay_min"


def build_pairs(stops, horizon=1):
    """Attach stop N+horizon to each row and keep only complete chains of stops."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    # Look at each trip separately, with its stops in the correct order.
    trip_order = Window.partitionBy(*TRIP_COLUMNS).orderBy("stop_sequence")

    # Take a value from the row `horizon` stops ahead in the same trip.
    # Near the end of a trip there is no such row, so the result is empty.
    def next_value(name):
        return F.lead(name, horizon).over(trip_order)

    # Take a value from an earlier row (an earlier stop) of the same trip.
    # For the first stops of a trip there is no such row, so the result is empty.
    def previous_value(name, steps):
        return F.lag(name, steps).over(trip_order)

    # Put the current stop (N) and the target stop (N+k, k = horizon) into one row.
    # As model data, take from stop N+k only what is known in advance, plus the target.
    joined = stops.select(
        *TRIP_COLUMNS,
        # Data about the trip and the current stop N.
        "route_id",
        "stop_sequence",
        "stop_id",
        "stop_name",
        "scheduled_arrival",
        "scheduled_departure",
        "arrival_delay_min",
        "departure_delay_min",
        "arrival_delay_outlier",
        "departure_delay_outlier",
        # Data about earlier stops N-1 and N-3: the train has already passed them.
        # Their numbers are needed to check that no stop is missing in between.
        previous_value("stop_sequence", 1).alias("prev_stop_sequence"),
        previous_value("departure_delay_min", 1).alias("prev_departure_delay_min"),
        previous_value("stop_sequence", 3).alias("back3_stop_sequence"),
        previous_value("departure_delay_min", 3).alias("back3_departure_delay_min"),
        # Data about the target stop N+k (the "next" names are kept for k = 1 compatibility).
        # Its number is needed to check that no stop is missing in between.
        next_value("stop_sequence").alias("next_stop_sequence"),
        next_value("stop_id").alias("next_stop_id"),
        next_value("stop_name").alias("next_stop_name"),
        next_value("scheduled_arrival").alias("next_scheduled_arrival"),
        # The target: arrival delay at stop N+k, in minutes.
        next_value("arrival_delay_min").alias(TARGET),
        # For evaluating results only. It reveals the target, so never use it as a feature.
        next_value("arrival_delay_outlier").alias("target_outlier"),
    )
    # Keep an earlier delay only if no stop is missing in between (for example 2 -> 4).
    # Stop numbers in a trip are unique, so if the stop 3 rows back is N-3,
    # the rows in between are exactly N-2 and N-1.
    stop = F.col("stop_sequence")
    joined = (joined
              .withColumn("prev_departure_delay_min",
                          F.when(F.col("prev_stop_sequence") == stop - 1, F.col("prev_departure_delay_min")))
              .withColumn("back3_departure_delay_min",
                          F.when(F.col("back3_stop_sequence") == stop - 3, F.col("back3_departure_delay_min")))
              .drop("prev_stop_sequence", "back3_stop_sequence"))

    # Keep a row only if the target number is the current number + horizon.
    # Stop numbers in a trip are unique, so this means no stop is missing in between
    # (for horizon 1: 3 -> 5 is a gap, so it is not a pair).
    # The last `horizon` stops of each trip are also dropped here: they have no target stop.
    return joined.filter(F.col("next_stop_sequence") == stop + horizon)


def main():
    # Settings that can be changed from the command line.
    parser = argparse.ArgumentParser(description="Build consecutive stop pairs using Spark")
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

    # Connect to Spark. UTC keeps Spark from shifting times between time zones.
    spark = (SparkSession.builder.appName("RailPredict-Build-Pairs")
             .master(args.master)
             .config("spark.sql.session.timeZone", "UTC")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    try:
        # Read the cleaned stops (one row = one stop).
        stops = spark.read.parquet(args.input)
        stop_rows = stops.count()

        # Build the pairs (one row = stop N and stop N+horizon).
        neighbours = build_pairs(stops, args.horizon)
        neighbour_rows = neighbours.count()

        # Remove pairs without a target: the model cannot learn from them.
        # Missing delays at the current stop N are kept.
        pairs = neighbours.filter(F.col(TARGET).isNotNull() & ~F.isnan(TARGET))
        # Save the result. "overwrite" replaces the previous one.
        pairs.write.mode("overwrite").parquet(args.output)

        # Read the saved data back and count what was actually written.
        saved = spark.read.parquet(args.output)
        pair_rows = saved.count()

        # Print a short report.
        print(f"\nHorizon:                    N -> N+{args.horizon}")
        print(f"Stop records read:          {stop_rows:,}")
        print(f"Pairs found:                {neighbour_rows:,}")
        print(f"Removed (no target):        {neighbour_rows - pair_rows:,}")
        print(f"Pairs saved:                {pair_rows:,}")
        # Count empty values in the current stop's delays.
        print("\nMissing delays at stop N (kept, handled later in the Pipeline):")
        saved.select(*[F.sum(F.col(c).isNull().cast("long")).alias(c)
                       for c in ["arrival_delay_min", "departure_delay_min"]]).show()
        # Show the number of pairs per day (useful for the train/test split).
        print("Pairs per day:")
        saved.groupBy("service_date").count().orderBy("service_date").show()
        print(f"Saved to: {args.output}")
    # Always close Spark, even if an error happened above.
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
