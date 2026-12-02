"""Create model features from pairs of consecutive stops.

Input:  data/clean/stop_pairs.parquet    (created by build_pairs.py)
        data/clean/model_stops.parquet   (created by clean_data.py, for the single hops N -> N+k)
        data/clean/clean_stops.parquet        (created by clean_data.py)
        data/clean/review_duplicates.parquet  (created by clean_data.py)
        data/weather/stations.csv        (created by fetch_weather.py)
        data/weather/hourly.parquet      (created by fetch_weather.py)
Output: data/clean/features.parquet      One row per pair: features + target

Text features stay as text and missing numbers stay empty.
Both will be handled later in the MLlib Pipeline.

The typical behaviour of hops is learned only from the fit days.
The dates of the split are in src/common/split_dates.py (used by notebooks/split_train_test.ipynb too).

Run from the repository root:
  docker compose exec jupyter /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/project/src/etl/build_features.py
"""

import argparse
import os
from datetime import date

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window

from common.split_dates import FIT_END

TRIP_COLUMNS = ["service_date", "trip_id"]

# Groups (names). The Pipeline will turn them into numbers.
CATEGORICAL_FEATURES = [
    "route_base", "carrier", "first_station_id", "last_station_id",
    "station_id", "next_station_id",
]
# Values that are already numbers.
NUMERIC_FEATURES = [
    "is_bus", "stop_sequence", "departure_hour", "day_of_week",
    "scheduled_travel_min", "scheduled_dwell_min",
    # How generous the timetable is: compared with other trains on the same N -> N+k, and as speed.
    "scheduled_travel_ratio", "scheduled_speed_kmh",
    "arrival_delay_min", "departure_delay_min",
    # Trip history: how the delay of this train changed before it leaves stop N.
    "prev_hop_delay_change", "dwell_delay_change", "delay_change_3_stops",
    # Other trains in the last hour: on the same hop N -> N+1 and at the same stop N.
    "edge_recent_trains", "edge_recent_delay_change",
    # The train that left N towards N+1 just before ours.
    "ahead_gap_min", "ahead_delay_min", "ahead_arrived", "ahead_hop_change",
    # Other trains in the last hour on every single hop between N and N+k.
    "path_recent_max_change", "path_recent_sum_change", "path_recent_trains",
    "station_recent_trains", "station_recent_dwell_change",
    # Network load: how many trains the timetable plans at stop N in this hour and on this day.
    "station_trains_per_hour", "station_trains_per_day",
    # Typical behaviour of the hop N -> N+1 on earlier days.
    "edge_history_hops", "edge_typical_delay_change", "edge_share_gain_3min", "edge_share_recover_3min",
    # The same, but for every single hop between N and N+k (k = horizon), added up.
    # With k = 1 there is one hop, so they repeat the edge features above.
    "path_min_history_hops", "path_typical_delay_change", "path_max_share_gain_3min",
    "path_chance_any_gain_3min", "path_worst_hop",
    # Position in the trip: how many stops are left until the last one.
    "stops_to_end",
    # Passenger demand (there is no data about the number of passengers).
    "is_commuter_peak", "at_big_city", "to_big_city",
    # Weather at stop N in the last full hour before the train leaves.
    "weather_temperature_c", "weather_precipitation_mm", "weather_snowfall_3h_cm",
    "weather_snow_depth_cm", "weather_wind_gust_kmh",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# The value the model will learn to predict.
TARGET = "target_next_arrival_delay_min"

# One stop of one trip: identifies every row of the pairs.
ROW_KEY = TRIP_COLUMNS + ["stop_sequence"]

# How far back to look at other trains, in minutes.
RECENT_MINUTES = 60

# With fewer hops on earlier days, an average is just noise, so it stays empty.
MIN_HISTORY_HOPS = 10
# A hop where the train loses at least this many minutes counts as a "gain" of delay.
GAIN_MINUTES = 3

# Hours when people travel to and from work: [start, end), on working days.
COMMUTER_PEAK_HOURS = [(6, 9), (15, 18)]

# The 12 largest cities of Poland (more than about 240,000 people).
# A station belongs to a city if its name starts with the city name:
# "Warszawa Wschodnia" is in Warsaw, but "Szczecinek" is not in Szczecin.
BIG_CITIES = [
    "Warszawa", "Kraków", "Wrocław", "Łódź", "Poznań", "Gdańsk",
    "Szczecin", "Lublin", "Bydgoszcz", "Białystok", "Katowice", "Gdynia",
]
BIG_CITY_PATTERN = "^(" + "|".join(BIG_CITIES) + ")( |$)"

# These columns are saved too, but they are NOT features.
# service_date: train/test split. trip_id: checks. target_outlier: evaluating results.
EXTRA_COLUMNS = TRIP_COLUMNS + ["target_outlier"]


def to_station_id(stop_id_column):
    """Keep only the station number: 37796_RAIL_1_1 -> 37796."""
    # The part after the first "_" is ignored, so all IDs of one station match.
    # An empty stop_id stays empty.
    return F.split(F.col(stop_id_column), "_").getItem(0)


def add_station_features(df):
    """Create station numbers for the current stop (N) and the next stop (N+1)."""
    return (df
            .withColumn("station_id", to_station_id("stop_id"))
            .withColumn("next_station_id", to_station_id("next_stop_id")))


def find_trip_ends(stops):
    """Find the first and last station of every trip, and the name of the last one."""
    # Compare (stop number, stop_id) together: the smallest pair is the first stop,
    # the largest is the last one. If a stop number appears twice, the result
    # is still the same on every run. One stop_id always has one name,
    # so adding the name does not change which stop is chosen.
    stop = F.struct("stop_sequence", "stop_id", "stop_name")
    ends = stops.groupBy(*TRIP_COLUMNS).agg(
        F.min(stop).getField("stop_id").alias("first_stop_id"),
        F.max(stop).alias("last_stop"),
    )
    return ends.select(
        *TRIP_COLUMNS,
        to_station_id("first_stop_id").alias("first_station_id"),
        to_station_id("last_stop.stop_id").alias("last_station_id"),
        F.col("last_stop.stop_name").alias("last_stop_name"),
    )


def add_trip_position_features(df, stops):
    """Count how many stops of the timetable come after stop N (known in advance).

    The value is 1 when N+1 is the last stop. The stops are counted, not their numbers
    subtracted: some international trains end with an extra stop numbered 1000 or more.
    """
    # One row per stop number: a conflicting duplicate has two rows with the same number.
    numbers = stops.select(*ROW_KEY).distinct()
    from_the_end = Window.partitionBy(*TRIP_COLUMNS).orderBy(F.desc("stop_sequence"))
    stops_left = numbers.withColumn("stops_to_end", F.row_number().over(from_the_end) - 1)
    return df.join(stops_left, ROW_KEY, "left")


def add_route_features(df):
    """Split route_id into parts the model can use."""
    # Use "unknown" when the route is empty.
    route = F.coalesce(F.col("route_id"), F.lit("unknown"))
    # Remove "_BUS" from the end: KM_R2_BUS -> KM_R2
    route_base = F.regexp_replace(route, "_BUS$", "")

    return (df
            .withColumn("route_base", route_base)
            # The first part of the name: KM_R2 -> KM
            .withColumn("carrier", F.split(route_base, "_").getItem(0))
            # 1 if the name ends with "_BUS", otherwise 0
            .withColumn("is_bus", route.endswith("_BUS").cast("int")))


def minutes_between(start, end):
    """Number of minutes from one time column to another."""
    return (F.unix_timestamp(end) - F.unix_timestamp(start)) / 60.0


def add_schedule_features(df):
    """Create features from the timetable (known before the trip)."""
    return (df
            # Hour of the scheduled departure from stop N (0-23)
            .withColumn("departure_hour", F.hour("scheduled_departure"))
            # Spark numbering: 1 = Sunday, 2 = Monday, ..., 7 = Saturday
            .withColumn("day_of_week", F.dayofweek("service_date"))
            # Planned time from stop N to stop N+1
            .withColumn("scheduled_travel_min",
                        minutes_between("scheduled_departure", "next_scheduled_arrival"))
            # Planned waiting time at stop N
            .withColumn("scheduled_dwell_min",
                        minutes_between("scheduled_arrival", "scheduled_departure")))


def read_station_coordinates(spark, stations_path):
    """Station -> latitude and longitude (from fetch_weather.py). Stations not found are left out."""
    return (spark.read.csv(stations_path, header=True,
                           schema="station_id string, stop_name string, match string, "
                                  "lat double, lon double, cell_id string")
            .filter(F.col("lat").isNotNull() & F.col("lon").isNotNull())
            .select("station_id", "lat", "lon"))


def distance_km(lat1, lon1, lat2, lon2):
    """Distance in a straight line over the Earth (haversine formula), in km."""
    lat1, lon1, lat2, lon2 = (F.radians(c) for c in (lat1, lon1, lat2, lon2))
    a = (F.sin((lat2 - lat1) / 2) ** 2 +
         F.cos(lat1) * F.cos(lat2) * F.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * F.asin(F.sqrt(a))


def add_timetable_pace_features(df, coordinates):
    """Describe how much time the timetable gives the train from N to N+k.

    A slow train with a generous timetable can make up minutes; an express with a tight one
    cannot, and every problem adds to its delay. The timetable is known in advance,
    so all days can be used without revealing the target.
    - scheduled_travel_ratio: planned time / the median planned time of all trains on the same
      N -> N+k. Above 1 = more time than usual (a slow train), below 1 = less (a fast one).
    - scheduled_speed_kmh: straight-line distance / planned time. Empty without coordinates.
    """
    edge = ["station_id", "next_station_id"]
    usual = (df.filter(F.col("scheduled_travel_min") > 0)
             .groupBy(*edge)
             .agg(F.percentile_approx("scheduled_travel_min", 0.5).alias("usual_travel_min")))
    start = coordinates.select("station_id", F.col("lat").alias("lat1"), F.col("lon").alias("lon1"))
    end = coordinates.select(F.col("station_id").alias("next_station_id"),
                             F.col("lat").alias("lat2"), F.col("lon").alias("lon2"))
    travel = F.col("scheduled_travel_min")
    return (df.join(usual, edge, "left")
            .join(start, "station_id", "left")
            .join(end, "next_station_id", "left")
            .withColumn("scheduled_travel_ratio",
                        F.when((travel > 0) & (F.col("usual_travel_min") > 0),
                               travel / F.col("usual_travel_min")))
            .withColumn("scheduled_speed_kmh",
                        F.when(travel > 0, distance_km("lat1", "lon1", "lat2", "lon2") / (travel / 60.0)))
            .drop("usual_travel_min", "lat1", "lon1", "lat2", "lon2"))


def add_commuter_peak_feature(df):
    """Mark departures in the morning and evening rush hours of working days.

    In rush hours trains are full, and boarding takes longer.
    The day is taken from the departure time itself, so a night train
    after midnight gets the day it really leaves on.
    """
    hour = F.col("departure_hour")
    # Spark numbering: 2 = Monday, ..., 6 = Friday
    working_day = F.dayofweek("scheduled_departure").between(2, 6)
    in_peak = F.lit(False)
    for start, end in COMMUTER_PEAK_HOURS:
        in_peak = in_peak | ((hour >= start) & (hour < end))
    # Without a departure time it is unknown, so it stays empty.
    return df.withColumn("is_commuter_peak",
                         F.when(hour.isNotNull(), (working_day & in_peak).cast("int")))


def is_big_city(name_column):
    """1 if the station is in a big city, 0 if not, empty if the name is unknown."""
    name = F.col(name_column)
    return F.when(name.isNotNull(), name.rlike(BIG_CITY_PATTERN).cast("int"))


def add_big_city_features(df):
    """Mark stops in big cities and trains going to a big city.

    Many people get on and off in big cities, so stops take longer there.
    Trains going to a big city fill up along the way, for example on Sunday
    evening, when people return to Warsaw for work.
    """
    return (df
            .withColumn("at_big_city", is_big_city("stop_name"))
            .withColumn("to_big_city", is_big_city("last_stop_name")))


def add_trip_history_features(df):
    """Show how the delay of this train changed at the stops it has already passed.

    A train that is losing minutes now will probably keep losing them.
    Empty when an earlier stop or delay is missing: empty is not the same as "no change".
    """
    return (df
            # Minutes lost on the previous hop N-1 -> N (minus = time made up)
            .withColumn("prev_hop_delay_change",
                        F.col("arrival_delay_min") - F.col("prev_departure_delay_min"))
            # Minutes lost while standing at stop N
            .withColumn("dwell_delay_change",
                        F.col("departure_delay_min") - F.col("arrival_delay_min"))
            # Minutes lost over the last 3 hops, from leaving N-3 to leaving N
            .withColumn("delay_change_3_stops",
                        F.col("departure_delay_min") - F.col("back3_departure_delay_min")))


def real_time_seconds(planned_column, delay_column):
    """When something really happened: planned time + delay, in seconds."""
    return F.unix_timestamp(planned_column) + delay_column * 60


def recent_events(rows, events, place_columns, count_name, average_name, key=ROW_KEY):
    """Count and average events of OTHER trains at the same place in the last hour.

    rows:   key + place_columns + "now"               (seconds); key starts with TRIP_COLUMNS
    events: TRIP_COLUMNS + place_columns + "known_at" (seconds) + "value"
    An event is used only if it happened before "now": the model may not see the future.
    """
    window = RECENT_MINUTES * 60
    # Compare only events from the same hour slot or the slot before,
    # so Spark does not compare every train with every other train.
    slot = F.floor(F.col("now") / window)
    rows = rows.withColumn("slot", F.explode(F.array(slot, slot - 1)))
    events = (events
              .withColumn("slot", F.floor(F.col("known_at") / window))
              .withColumnRenamed("service_date", "event_service_date")
              .withColumnRenamed("trip_id", "event_trip_id"))

    same_train = ((F.col("event_service_date") == F.col("service_date")) &
                  (F.col("event_trip_id") == F.col("trip_id")))
    recent = (rows.join(events, place_columns + ["slot"])
              .filter((F.col("known_at") >= F.col("now") - window) &
                      (F.col("known_at") < F.col("now")) &
                      ~same_train))
    return recent.groupBy(*key).agg(
        F.count("value").alias(count_name),
        F.avg("value").alias(average_name),
    )


def add_recent_traffic_features(df):
    """Describe what happened to other trains here in the last hour.

    There is no data about the causes of delays, but a problem on the line
    (a breakdown, works, a slow train ahead) shows up in the delays of other trains.
    """
    # "Now" is when our train really leaves stop N. If its departure delay
    # is unknown, use the arrival delay, or the timetable if both are empty.
    our_delay = F.coalesce(F.col("departure_delay_min"), F.col("arrival_delay_min"), F.lit(0.0))
    rows = df.select(*ROW_KEY, "station_id", "next_station_id",
                     real_time_seconds("scheduled_departure", our_delay).alias("now"))

    # Hop N -> N+1: other trains that already arrived at N+1,
    # and how many minutes they lost on this hop.
    hop_events = df.select(
        *TRIP_COLUMNS, "station_id", "next_station_id",
        real_time_seconds("next_scheduled_arrival", F.col(TARGET)).alias("known_at"),
        (F.col(TARGET) - F.col("departure_delay_min")).alias("value"),
    )
    # Stop N: other trains that already left N, and how many minutes they lost while standing there.
    stop_events = df.select(
        *TRIP_COLUMNS, "station_id",
        real_time_seconds("scheduled_departure", F.col("departure_delay_min")).alias("known_at"),
        (F.col("departure_delay_min") - F.col("arrival_delay_min")).alias("value"),
    )

    edge = recent_events(rows, hop_events.dropna(subset=["known_at", "value"]),
                         ["station_id", "next_station_id"],
                         "edge_recent_trains", "edge_recent_delay_change")
    station = recent_events(rows.drop("next_station_id"),
                            stop_events.dropna(subset=["known_at", "value"]),
                            ["station_id"],
                            "station_recent_trains", "station_recent_dwell_change")

    # No other trains means a count of 0. The average stays empty: there is nothing to average.
    return (df.join(edge, ROW_KEY, "left")
            .join(station, ROW_KEY, "left")
            .fillna(0, subset=["edge_recent_trains", "station_recent_trains"]))


def add_train_ahead_features(df, hops):
    """Describe the train that left stop N towards the same next stop N+1 just before ours.

    A slow train close ahead blocks the line: ours will probably lose minutes behind it.
    Only what is known when our train leaves N is used, as in add_recent_traffic_features:
    - ahead_gap_min: how many minutes earlier it really left N (only within the last hour);
    - ahead_delay_min: its delay when it left N;
    - ahead_arrived: 1 if it already arrived at N+1, 0 if it is still on the hop;
    - ahead_hop_change: minutes it lost on N -> N+1, only if it already arrived.
    All are empty when no other train left N towards N+1 in the last hour.
    The hop N -> N+1 is the first hop of our way, also when the target is N+k.
    """
    window = RECENT_MINUTES * 60
    our_delay = F.coalesce(F.col("departure_delay_min"), F.col("arrival_delay_min"), F.lit(0.0))
    # Our row with the station after N (from the single hops: for k > 1 next_station_id is N+k).
    rows = (df.select(*ROW_KEY, real_time_seconds("scheduled_departure", our_delay).alias("now"))
            .join(hops.select(*ROW_KEY, "station_id", F.col("next_station_id").alias("hop_next_station_id")),
                  ROW_KEY))
    slot = F.floor(F.col("now") / window)
    rows = rows.withColumn("slot", F.explode(F.array(slot, slot - 1)))
    others = (hops.filter(F.col("departed_at").isNotNull())
              .select(F.col("service_date").alias("ahead_service_date"),
                      F.col("trip_id").alias("ahead_trip_id"),
                      "station_id", F.col("next_station_id").alias("hop_next_station_id"),
                      "departed_at", "arrived_at", "change",
                      F.col("departure_delay_min").alias("ahead_delay"),
                      F.floor(F.col("departed_at") / window).alias("slot")))
    same_train = ((F.col("ahead_service_date") == F.col("service_date")) &
                  (F.col("ahead_trip_id") == F.col("trip_id")))
    # The last train that left before ours; with equal times the larger values win (always the same).
    latest = (rows.join(others, ["station_id", "hop_next_station_id", "slot"])
              .filter((F.col("departed_at") < F.col("now")) &
                      (F.col("departed_at") >= F.col("now") - window) & ~same_train)
              .groupBy(*ROW_KEY, "now")
              .agg(F.max(F.struct("departed_at", "arrived_at", "change", "ahead_delay")).alias("ahead")))
    arrived = F.col("ahead.arrived_at").isNotNull() & (F.col("ahead.arrived_at") < F.col("now"))
    ahead = latest.select(
        *ROW_KEY,
        ((F.col("now") - F.col("ahead.departed_at")) / 60.0).alias("ahead_gap_min"),
        F.col("ahead.ahead_delay").alias("ahead_delay_min"),
        arrived.cast("int").alias("ahead_arrived"),
        F.when(arrived, F.col("ahead.change")).alias("ahead_hop_change"),
    )
    return df.join(ahead, ROW_KEY, "left")


def add_path_recent_features(df, hops):
    """Describe what happened in the last hour on every single hop between N and N+k.

    edge_recent_delay_change looks at other trains that went the whole way N -> N+k:
    for k > 1 that news is old. Here every hop N+j -> N+j+1 is looked at separately,
    with the losses of other trains that already arrived at its end before our train leaves N.
    - path_recent_max_change: the largest average loss on one hop (the worst place right now);
    - path_recent_sum_change: the average losses of the hops with news, added up;
    - path_recent_trains: how many such observations there are (0 = no news, then both are empty).
    """
    our_delay = F.coalesce(F.col("departure_delay_min"), F.col("arrival_delay_min"), F.lit(0.0))
    rows = (df.select(*ROW_KEY, "next_stop_sequence",
                      real_time_seconds("scheduled_departure", our_delay).alias("now"))
            .join(hops.select(*TRIP_COLUMNS, F.col("stop_sequence").alias("hop_start"),
                              "station_id", "next_station_id"), TRIP_COLUMNS)
            .filter((F.col("hop_start") >= F.col("stop_sequence")) &
                    (F.col("hop_start") < F.col("next_stop_sequence")))
            .drop("next_stop_sequence"))
    events = (hops.select(*TRIP_COLUMNS, "station_id", "next_station_id",
                          F.col("arrived_at").alias("known_at"), F.col("change").alias("value"))
              .dropna(subset=["known_at", "value"]))
    per_hop = recent_events(rows, events, ["station_id", "next_station_id"],
                            "hop_recent_trains", "hop_recent_change", key=ROW_KEY + ["hop_start"])
    summary = per_hop.groupBy(*ROW_KEY).agg(
        F.max("hop_recent_change").alias("path_recent_max_change"),
        F.sum("hop_recent_change").alias("path_recent_sum_change"),
        F.sum("hop_recent_trains").alias("path_recent_trains"),
    )
    return df.join(summary, ROW_KEY, "left").fillna(0, subset=["path_recent_trains"])


def planned_hour(df):
    """The hour when a train is planned at a stop (departure, or arrival at the last stop)."""
    return F.date_trunc("hour", F.coalesce(df["scheduled_departure"], df["scheduled_arrival"]))


def add_network_load_features(df, stops):
    """Count how many different trains the timetable plans at stop N in the same hour and day.

    A busy station has more trains waiting for each other and for free platforms.
    Trains per day also show how big the station is: big stations have more passengers.
    The timetable is known in advance, so this does not reveal the target.
    Our own train is counted too, so the values are at least 1.
    """
    stations = stops.select(*TRIP_COLUMNS,
                            to_station_id("stop_id").alias("station_id"),
                            planned_hour(stops).alias("hour"))
    per_hour = (stations
                .dropna(subset=["station_id", "hour"])
                .groupBy("station_id", "hour")
                .agg(F.countDistinct(*TRIP_COLUMNS).alias("station_trains_per_hour")))
    # A day is the service day of the train, as in the rest of the data.
    per_day = (stations
               .dropna(subset=["station_id"])
               .groupBy("station_id", "service_date")
               .agg(F.countDistinct("trip_id").alias("station_trains_per_day")))
    return (df.withColumn("hour", planned_hour(df))
            .join(per_hour, ["station_id", "hour"], "left")
            .join(per_day, ["station_id", "service_date"], "left")
            .drop("hour"))


HISTORY_NAMES = ["hops", "change", "gains", "recoveries"]


def past_history(rows, place_columns, stats_end):
    """Sum up what happened at one place (a hop or a stop) on earlier days.

    rows: place_columns + "service_date" + "change" (minutes lost, may be empty).
    Returns one row per (place, day) found in rows, with past_hops, past_change, past_gains,
    past_recoveries: the number of usable rows, the minutes lost, the number of gains
    (>= GAIN_MINUTES lost) and of recoveries (>= GAIN_MINUTES made up) on earlier days.

    Two rules keep the target hidden:
    - only days up to stats_end are used, so validation and test days are never seen;
    - a row uses only days before its own day, as in a real forecast:
      on day D the delays of day D and of later days are not known yet.
    So a training row never sees later training days, and the first day has no history.
    """
    change = F.col("change")
    # Sums per place and day. Sums (not averages) are used, so that days can be added up later.
    per_day = (rows.filter((F.col("service_date") <= F.to_date(F.lit(stats_end))) & change.isNotNull())
               .groupBy(*place_columns, "service_date")
               .agg(F.count("*").alias("day_hops"),
                    F.sum(change).alias("day_change"),
                    F.sum((change >= GAIN_MINUTES).cast("long")).alias("day_gains"),
                    F.sum((change <= -GAIN_MINUTES).cast("long")).alias("day_recoveries")))

    # Every (place, day) that has rows, also days after stats_end and days with no usable rows.
    # For each of them: sums over all earlier days of the same place (the frame ends one row before).
    earlier_days = (Window.partitionBy(*place_columns).orderBy("service_date")
                    .rowsBetween(Window.unboundedPreceding, -1))
    return (rows.select(*place_columns, "service_date").distinct()
            .join(per_day, place_columns + ["service_date"], "left")
            .select(*place_columns, "service_date",
                    *[F.coalesce(F.sum(f"day_{name}").over(earlier_days), F.lit(0)).alias(f"past_{name}")
                      for name in HISTORY_NAMES]))


def add_edge_history_features(df, stats_end):
    """Describe how the hop N -> N+k usually behaves: how many minutes trains lose on it.

    Only earlier fit days are used (see past_history).
    """
    edge = ["station_id", "next_station_id"]
    rows = df.select(*edge, "service_date",
                     (F.col(TARGET) - F.col("departure_delay_min")).alias("change"))
    history = past_history(rows, edge, stats_end)

    hops = F.coalesce(F.col("past_hops"), F.lit(0))
    enough = hops >= MIN_HISTORY_HOPS
    return (df.join(history, edge + ["service_date"], "left")
            # Number of hops on earlier days the averages are based on
            .withColumn("edge_history_hops", hops)
            # Average minutes lost on this hop
            .withColumn("edge_typical_delay_change", F.when(enough, F.col("past_change") / hops))
            # Share of trains that lost at least GAIN_MINUTES on this hop
            .withColumn("edge_share_gain_3min", F.when(enough, F.col("past_gains") / hops))
            # Share of trains that made up at least GAIN_MINUTES on this hop: there is spare time
            .withColumn("edge_share_recover_3min", F.when(enough, F.col("past_recoveries") / hops))
            .drop(*[f"past_{name}" for name in HISTORY_NAMES]))


def single_hops(model_stops):
    """Every single hop i -> i+1 of every trip, where stop i+1 directly follows stop i.

    Columns: TRIP_COLUMNS, stop_sequence (= i), station_id, next_station_id,
    departure_delay_min (at i), change (minutes lost while running i -> i+1),
    departed_at (real departure from i) and arrived_at (real arrival at i+1), in seconds.
    """
    trip_order = Window.partitionBy(*TRIP_COLUMNS).orderBy("stop_sequence")
    stops = model_stops.select(*TRIP_COLUMNS, "stop_sequence",
                               to_station_id("stop_id").alias("station_id"),
                               "scheduled_arrival", "scheduled_departure",
                               "arrival_delay_min", "departure_delay_min")
    following = stops.select(
        "*",
        F.lead("stop_sequence").over(trip_order).alias("next_stop_sequence"),
        F.lead("station_id").over(trip_order).alias("next_station_id"),
        F.lead("scheduled_arrival").over(trip_order).alias("next_scheduled_arrival"),
        F.lead("arrival_delay_min").over(trip_order).alias("next_arrival_delay_min"),
    )
    # Only real neighbours: 3 -> 5 means stop 4 is missing, so it is not a single hop.
    return (following.filter(F.col("next_stop_sequence") == F.col("stop_sequence") + 1)
            .select(*TRIP_COLUMNS, "stop_sequence", "station_id", "next_station_id", "departure_delay_min",
                    (F.col("next_arrival_delay_min") - F.col("departure_delay_min")).alias("change"),
                    real_time_seconds("scheduled_departure", F.col("departure_delay_min")).alias("departed_at"),
                    real_time_seconds("next_scheduled_arrival", F.col("next_arrival_delay_min"))
                    .alias("arrived_at")))


def single_hop_history(model_stops, stats_end):
    """The typical behaviour of every single hop i -> i+1 of every trip, from earlier fit days.

    One row per (trip, i) where stop i+1 directly follows stop i, with:
    - hop_history_hops, hop_typical_change, hop_share_gain: minutes lost while running i -> i+1
      (arrival delay at i+1 - departure delay at i);
    - next_dwell_typical_change: minutes usually lost while standing at stop i+1
      (departure delay - arrival delay).
    Averages based on fewer than MIN_HISTORY_HOPS rows stay empty.
    """
    hops = single_hops(model_stops)
    dwells = model_stops.select(*TRIP_COLUMNS, to_station_id("stop_id").alias("station_id"),
                                (F.col("departure_delay_min") - F.col("arrival_delay_min")).alias("change"))

    edge = ["station_id", "next_station_id"]
    hop_past = past_history(hops.select(*edge, "service_date", "change"), edge, stats_end)
    dwell_past = (past_history(dwells.select("station_id", "service_date", "change"),
                               ["station_id"], stats_end)
                  .select(F.col("station_id").alias("next_station_id"), "service_date",
                          F.when(F.col("past_hops") >= MIN_HISTORY_HOPS,
                                 F.col("past_change") / F.col("past_hops"))
                          .alias("next_dwell_typical_change")))

    count = F.col("past_hops")
    enough = count >= MIN_HISTORY_HOPS
    return (hops.select(*TRIP_COLUMNS, "stop_sequence", *edge)
            .join(hop_past, edge + ["service_date"], "left")
            .join(dwell_past, ["next_station_id", "service_date"], "left")
            .select(*TRIP_COLUMNS, F.col("stop_sequence").alias("hop_start"),
                    F.coalesce(count, F.lit(0)).alias("hop_history_hops"),
                    F.when(enough, F.col("past_change") / count).alias("hop_typical_change"),
                    F.when(enough, F.col("past_gains") / count).alias("hop_share_gain"),
                    "next_dwell_typical_change"))


def add_path_history_features(df, model_stops, stats_end):
    """Describe every single hop between stop N and stop N+k, not only the pair (N, N+k).

    A pair N -> N+k is seen less often than its single hops (other trains skip some of
    these stops or run only part of the way), so the history of single hops is larger.
    It also shows where on the way trains usually lose minutes (the "bottleneck").
    Only earlier fit days are used, as in add_edge_history_features.
    """
    hops = single_hop_history(model_stops, stats_end)
    # The pair needs every hop from N to N+k-1. build_pairs keeps only pairs without
    # missing stops, so all of them are in model_stops.
    path = (df.select(*ROW_KEY, "next_stop_sequence")
            .join(hops, TRIP_COLUMNS)
            .filter((F.col("hop_start") >= F.col("stop_sequence")) &
                    (F.col("hop_start") < F.col("next_stop_sequence"))))

    # Position of a hop on the way: 1 = N -> N+1, k = N+k-1 -> N+k.
    position = F.col("hop_start") - F.col("stop_sequence") + 1
    share = F.col("hop_share_gain")
    # Standing at the stops in between (not at N, which is known, and not at N+k, after arrival).
    dwell_between = F.when(F.col("hop_start") < F.col("next_stop_sequence") - 1,
                           F.col("next_dwell_typical_change"))
    # The largest share wins; with equal shares the earlier hop, so the result is always the same.
    worst = F.max(F.when(share.isNotNull(), F.struct(share.alias("share"), (-position).alias("back"))))
    all_known = F.count("hop_typical_change") == F.count("*")

    summary = path.groupBy(*ROW_KEY).agg(
        # The weakest history on the way: averages of the other hops are at least this reliable.
        F.min("hop_history_hops").alias("path_min_history_hops"),
        # Minutes usually lost on the whole way: running on every hop + standing in between.
        # Empty if a hop has too little history; a stop without history counts as 0.
        F.when(all_known, F.sum("hop_typical_change") + F.coalesce(F.sum(dwell_between), F.lit(0.0)))
        .alias("path_typical_delay_change"),
        # The worst hop: the largest share of trains that lost 3+ minutes on it.
        F.max(share).alias("path_max_share_gain_3min"),
        # Chance that the train loses 3+ minutes on at least one hop,
        # if the hops were independent: 1 - (1 - p1) * (1 - p2) * ...
        F.when(all_known, 1 - F.product(1 - share)).alias("path_chance_any_gain_3min"),
        # Where the worst hop is: 1 = right after N.
        (-worst.getField("back")).alias("path_worst_hop"),
    )
    return df.join(summary, ROW_KEY, "left")


def read_weather(spark, stations_path, hourly_path):
    """Station -> weather cell, and the weather of every cell and hour."""
    stations = (spark.read.csv(stations_path, header=True,
                               schema="station_id string, stop_name string, match string, "
                                      "lat double, lon double, cell_id string")
                .filter(F.col("cell_id").isNotNull())
                .select("station_id", "cell_id"))
    # The file has local time without a time zone, like the timetable.
    # With the UTC session this cast keeps the clock time as it is.
    hourly = (spark.read.parquet(hourly_path)
              .withColumn("weather_hour", F.col("time").cast("timestamp")))
    return stations, hourly


def add_weather_features(df, stations, hourly):
    """Describe the weather at stop N in the last full hour before the train leaves.

    Rain, snow, frost and wind slow trains down: frozen switches, a wet rail, trees on the line.
    The hour is taken from the real departure (as in the recent traffic features), and only
    from its start: for a departure at 14:37 the 14:00 values are used. Precipitation, snowfall
    and gusts at 14:00 describe 13:00-14:00 and temperature and snow depth the moment 14:00,
    so all of them are already known when the train leaves. Stations without coordinates
    (most foreign ones) get empty values.
    """
    # Snow on the tracks builds up, so sum it over the last 3 hours (this one and the 2 before).
    last_3_hours = (Window.partitionBy("cell_id").orderBy(F.unix_timestamp("weather_hour"))
                    .rangeBetween(-2 * 3600, 0))
    weather = hourly.select(
        "cell_id", "weather_hour",
        F.col("temperature_2m").alias("weather_temperature_c"),
        F.col("precipitation").alias("weather_precipitation_mm"),
        F.sum("snowfall").over(last_3_hours).alias("weather_snowfall_3h_cm"),
        # Snow depth comes in metres.
        (F.col("snow_depth") * 100).alias("weather_snow_depth_cm"),
        F.col("wind_gusts_10m").alias("weather_wind_gust_kmh"),
    )

    our_delay = F.coalesce(F.col("departure_delay_min"), F.col("arrival_delay_min"), F.lit(0.0))
    departure_hour = F.date_trunc(
        "hour", F.timestamp_seconds(real_time_seconds("scheduled_departure", our_delay)))
    return (df.join(stations, "station_id", "left")
            .withColumn("weather_hour", departure_hour)
            .join(weather, ["cell_id", "weather_hour"], "left")
            .drop("cell_id", "weather_hour"))


def main():
    # Settings that can be changed from the command line.
    parser = argparse.ArgumentParser(description="Create model features using Spark")
    parser.add_argument("--pairs", default="/opt/project/data/clean/stop_pairs.parquet")
    parser.add_argument("--stops", default="/opt/project/data/clean/clean_stops.parquet")
    parser.add_argument("--model-stops", default="/opt/project/data/clean/model_stops.parquet",
                        help="Stops used by build_pairs.py: the single hops between N and N+k")
    parser.add_argument("--duplicates", default="/opt/project/data/clean/review_duplicates.parquet")
    parser.add_argument("--weather-stations", default="/opt/project/data/weather/stations.csv")
    parser.add_argument("--weather-hourly", default="/opt/project/data/weather/hourly.parquet")
    parser.add_argument("--output", default="/opt/project/data/clean/features.parquet")
    parser.add_argument("--master", default=os.environ.get("SPARK_MASTER", "local[*]"))
    # The default is the last fit day from src/common/split_dates.py. Change the dates there, not here.
    parser.add_argument("--stats-end", default=FIT_END, type=date.fromisoformat,
                        help="Last day (YYYY-MM-DD) used to learn the typical behaviour of hops")
    args = parser.parse_args()
    # "overwrite" deletes the output first, so it must never be an input.
    inputs = [args.pairs, args.stops, args.model_stops, args.duplicates, args.weather_stations, args.weather_hourly]
    if os.path.abspath(args.output) in map(os.path.abspath, inputs):
        parser.error("--output must be different from the input paths")

    # Connect to Spark. Use the same time zone as the earlier scripts.
    spark = (SparkSession.builder.appName("RailPredict-Build-Features")
             .master(args.master)
             .config("spark.sql.session.timeZone", "UTC")
             # Do not copy a whole table to every worker for a join (a "broadcast").
             # The pairs are joined with themselves, and such a copy does not fit
             # into the default driver memory of 1 GB.
             .config("spark.sql.autoBroadcastJoinThreshold", "-1")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    try:
        pairs = spark.read.parquet(args.pairs)
        # For the first and last station we need the full route of a trip:
        # model_stops has some stops removed, and clean_stops does not include
        # conflicting duplicates. Their records differ in times and delays,
        # but they still show which station the trip visits and when.
        # The planned times are needed to count trains per station and hour,
        # the names to find trains going to a big city.
        columns = TRIP_COLUMNS + ["stop_sequence", "stop_id", "stop_name",
                                  "scheduled_arrival", "scheduled_departure"]
        stops = (spark.read.parquet(args.stops).select(*columns)
                 .unionByName(spark.read.parquet(args.duplicates).select(*columns)))
        pair_rows = pairs.count()

        # Add the first and last station to every pair.
        # "left" join keeps every pair, even if nothing is found.
        df = pairs.join(find_trip_ends(stops), TRIP_COLUMNS, "left")
        df = add_station_features(df)
        df = add_route_features(df)
        df = add_schedule_features(df)
        df = add_timetable_pace_features(df, read_station_coordinates(spark, args.weather_stations))
        df = add_commuter_peak_feature(df)
        df = add_big_city_features(df)
        df = add_trip_history_features(df)
        df = add_recent_traffic_features(df)
        df = add_network_load_features(df, stops)
        df = add_edge_history_features(df, args.stats_end.isoformat())
        model_stops = spark.read.parquet(args.model_stops)
        df = add_path_history_features(df, model_stops, args.stats_end.isoformat())
        hops = single_hops(model_stops)
        df = add_train_ahead_features(df, hops)
        df = add_path_recent_features(df, hops)
        df = add_trip_position_features(df, stops)
        df = add_weather_features(df, *read_weather(spark, args.weather_stations, args.weather_hourly))

        # Keep only the features, the target and the extra columns.
        result = df.select(*EXTRA_COLUMNS, *FEATURES, TARGET)
        # Save the result. "overwrite" replaces the previous one.
        result.write.mode("overwrite").parquet(args.output)

        # Read the saved data back and check it.
        saved = spark.read.parquet(args.output)
        saved_rows = saved.count()
        # This step only adds columns, so the number of rows must not change.
        if saved_rows != pair_rows:
            raise RuntimeError(f"Row count changed: {pair_rows} -> {saved_rows}")

        print(f"\nRows saved:     {saved_rows:,}")
        print(f"Features:       {len(FEATURES)}")

        print("\nEmpty values per feature:")
        empty = saved.select(*[F.sum(F.col(c).isNull().cast("long")).alias(c)
                               for c in FEATURES]).first().asDict()
        for name, count in empty.items():
            print(f"  {name:24}{count:>9,}")

        print("\nRanges of numeric features:")
        saved.select(*NUMERIC_FEATURES).summary("min", "50%", "max").show(vertical=True)

        print("Different values per categorical feature:")
        saved.select(*[F.countDistinct(c).alias(c) for c in CATEGORICAL_FEATURES]).show(vertical=True)

        # Negative planned times would mean a problem in the timetable data.
        for name in ["scheduled_travel_min", "scheduled_dwell_min"]:
            print(f"Negative {name}: {saved.filter(F.col(name) < 0).count():,}")

        print(f"\nSaved to: {args.output}")
    # Always close Spark, even if an error happened above.
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
