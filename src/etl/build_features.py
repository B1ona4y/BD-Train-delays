"""Create the model features for every pair of stops N -> N+k.

Input:  data/clean/stop_pairs.parquet         (build_pairs.py)
        data/clean/model_stops.parquet        (clean_data.py, for the single hops between N and N+k)
        data/clean/clean_stops.parquet        (clean_data.py)
        data/clean/review_duplicates.parquet  (clean_data.py)
        data/weather/stations.csv             (fetch_weather.py)
        data/weather/hourly.parquet           (fetch_weather.py)
Output: data/clean/features.parquet           one row per pair: features + target

Text features stay text and missing numbers stay empty: the MLlib Pipeline handles both.
What happened on earlier days is learned only from the fit days (FIT_END in src/common/split_dates.py).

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
ROW_KEY = TRIP_COLUMNS + ["stop_sequence"]
# The way N -> N+k of a pair. The "next_" names come from k = 1.
EDGE = ["station_id", "next_station_id"]
TARGET = "target_next_arrival_delay_min"

CATEGORICAL_FEATURES = [
    "route_base", "carrier", "first_station_id", "last_station_id",
    "station_id", "next_station_id",
]
NUMERIC_FEATURES = [
    "is_bus", "stop_sequence", "departure_hour", "day_of_week",
    "scheduled_travel_min", "scheduled_dwell_min",
    # Timetable pace: compared with other trains on the same N -> N+k, and as speed.
    "scheduled_travel_ratio", "scheduled_speed_kmh",
    "arrival_delay_min", "departure_delay_min",
    # Trip history: how the delay of this train changed before it leaves N.
    "prev_hop_delay_change", "dwell_delay_change", "delay_change_3_stops",
    # Other trains in the last hour: on the same way N -> N+k and at stop N.
    "edge_recent_trains", "edge_recent_delay_change",
    # The train that left N towards N+1 just before ours.
    "ahead_gap_min", "ahead_delay_min", "ahead_arrived", "ahead_hop_change",
    # Other trains in the last hour on every single hop between N and N+k.
    "path_recent_max_change", "path_recent_sum_change", "path_recent_trains",
    "station_recent_trains", "station_recent_dwell_change",
    # Network load: trains planned at stop N in this hour and on this day.
    "station_trains_per_hour", "station_trains_per_day",
    # The way N -> N+k on earlier days.
    "edge_history_hops", "edge_typical_delay_change", "edge_share_gain_3min", "edge_share_recover_3min",
    # Every single hop between N and N+k on earlier days. With k = 1 they repeat the edge features.
    "path_min_history_hops", "path_typical_delay_change", "path_max_share_gain_3min",
    "path_chance_any_gain_3min", "path_worst_hop",
    "stops_to_end",
    # Passenger demand (there is no data about the number of passengers).
    "is_commuter_peak", "at_big_city", "to_big_city",
    # Weather at stop N in the last full hour before the train leaves.
    "weather_temperature_c", "weather_precipitation_mm", "weather_snowfall_3h_cm",
    "weather_snow_depth_cm", "weather_wind_gust_kmh",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
# Saved, but not features: service_date for the split, trip_id for checks, target_outlier for evaluation.
EXTRA_COLUMNS = TRIP_COLUMNS + ["target_outlier"]

RECENT_SECONDS = 60 * 60
# With fewer hops on earlier days an average is just noise, so it stays empty.
MIN_HISTORY_HOPS = 10
# Losing at least this many minutes counts as a "gain" of delay, making them up as a "recovery".
GAIN_MINUTES = 3
HISTORY_NAMES = ["hops", "change", "gains", "recoveries"]

COMMUTER_PEAK_HOURS = [(6, 9), (15, 18)]
# The 12 largest cities of Poland. "Warszawa Wschodnia" is in Warsaw, "Szczecinek" is not in Szczecin.
BIG_CITIES = [
    "Warszawa", "Kraków", "Wrocław", "Łódź", "Poznań", "Gdańsk",
    "Szczecin", "Lublin", "Bydgoszcz", "Białystok", "Katowice", "Gdynia",
]
BIG_CITY_PATTERN = "^(" + "|".join(BIG_CITIES) + ")( |$)"

STATIONS_SCHEMA = "station_id string, stop_name string, match string, lat double, lon double, cell_id string"


# ---------- helpers ----------

def to_station_id(column):
    """37796_RAIL_1_1 -> 37796, so all IDs of one station match."""
    return F.split(F.col(column), "_").getItem(0)


def minutes_between(start, end):
    return (F.unix_timestamp(end) - F.unix_timestamp(start)) / 60.0


def real_time_seconds(planned, delay):
    """When something really happened: planned time + delay, in seconds."""
    return F.unix_timestamp(planned) + delay * 60


def our_departure_seconds():
    """When our train really leaves N. Without a departure delay: the arrival delay, then the timetable."""
    delay = F.coalesce(F.col("departure_delay_min"), F.col("arrival_delay_min"), F.lit(0.0))
    return real_time_seconds("scheduled_departure", delay)


def average_if_enough(total, hops):
    return F.when(hops >= MIN_HISTORY_HOPS, total / hops)


def distance_km(lat1, lon1, lat2, lon2):
    """Straight-line distance over the Earth (haversine)."""
    lat1, lon1, lat2, lon2 = (F.radians(c) for c in (lat1, lon1, lat2, lon2))
    a = F.sin((lat2 - lat1) / 2) ** 2 + F.cos(lat1) * F.cos(lat2) * F.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * F.asin(F.sqrt(a))


# ---------- the pair itself ----------

def add_trip_features(df, stops):
    """First and last station of the trip, and how many timetable stops come after N.

    stops_to_end counts stops instead of subtracting numbers: some international trains
    end with an extra stop numbered 1000 or more.
    """
    # With equal stop numbers the stop_id decides, so the result is the same on every run.
    stop = F.struct("stop_sequence", "stop_id", "stop_name")
    ends = (stops.groupBy(*TRIP_COLUMNS)
            .agg(F.min(stop).getField("stop_id").alias("first_stop_id"), F.max(stop).alias("last_stop"))
            .select(*TRIP_COLUMNS,
                    to_station_id("first_stop_id").alias("first_station_id"),
                    to_station_id("last_stop.stop_id").alias("last_station_id"),
                    F.col("last_stop.stop_name").alias("last_stop_name")))

    # A conflicting duplicate repeats a stop number, so every number is counted once.
    from_the_end = Window.partitionBy(*TRIP_COLUMNS).orderBy(F.desc("stop_sequence"))
    stops_left = (stops.select(*ROW_KEY).distinct()
                  .withColumn("stops_to_end", F.row_number().over(from_the_end) - 1))
    return df.join(ends, TRIP_COLUMNS, "left").join(stops_left, ROW_KEY, "left")


def add_route_features(df):
    """Station numbers of N and N+k, and the parts of route_id: KM_R2_BUS -> KM_R2, KM, bus."""
    route = F.coalesce(F.col("route_id"), F.lit("unknown"))
    route_base = F.regexp_replace(route, "_BUS$", "")
    return (df
            .withColumn("station_id", to_station_id("stop_id"))
            .withColumn("next_station_id", to_station_id("next_stop_id"))
            .withColumn("route_base", route_base)
            .withColumn("carrier", F.split(route_base, "_").getItem(0))
            .withColumn("is_bus", route.endswith("_BUS").cast("int")))


def add_schedule_features(df):
    return (df
            .withColumn("departure_hour", F.hour("scheduled_departure"))
            .withColumn("day_of_week", F.dayofweek("service_date"))  # 1 = Sunday, ..., 7 = Saturday
            .withColumn("scheduled_travel_min", minutes_between("scheduled_departure", "next_scheduled_arrival"))
            .withColumn("scheduled_dwell_min", minutes_between("scheduled_arrival", "scheduled_departure")))


def add_timetable_pace_features(df, stations):
    """How much time the timetable gives the train from N to N+k.

    A slow train with a generous timetable can make up minutes; a tight express cannot.
    - scheduled_travel_ratio: planned time / median planned time of all trains on the same N -> N+k;
    - scheduled_speed_kmh: straight-line distance / planned time, empty without coordinates.
    The timetable is known in advance, so all days are used.
    """
    travel = F.col("scheduled_travel_min")
    usual = (df.filter(travel > 0).groupBy(*EDGE)
             .agg(F.percentile_approx("scheduled_travel_min", 0.5).alias("usual_travel_min")))
    located = stations.filter(F.col("lat").isNotNull() & F.col("lon").isNotNull())
    start = located.select("station_id", F.col("lat").alias("lat1"), F.col("lon").alias("lon1"))
    end = located.select(F.col("station_id").alias("next_station_id"),
                         F.col("lat").alias("lat2"), F.col("lon").alias("lon2"))
    return (df.join(usual, EDGE, "left")
            .join(start, "station_id", "left")
            .join(end, "next_station_id", "left")
            .withColumn("scheduled_travel_ratio",
                        F.when((travel > 0) & (F.col("usual_travel_min") > 0), travel / F.col("usual_travel_min")))
            .withColumn("scheduled_speed_kmh",
                        F.when(travel > 0, distance_km("lat1", "lon1", "lat2", "lon2") / (travel / 60.0)))
            .drop("usual_travel_min", "lat1", "lon1", "lat2", "lon2"))


def add_demand_features(df):
    """Rush hours of working days and big cities: full trains and longer boarding.

    The working day comes from the departure time, so a night train after midnight gets
    the day it really leaves on. Empty when the time or the station name is unknown.
    """
    hour = F.col("departure_hour")
    working_day = F.dayofweek("scheduled_departure").between(2, 6)
    in_peak = F.lit(False)
    for start, end in COMMUTER_PEAK_HOURS:
        in_peak = in_peak | ((hour >= start) & (hour < end))

    def big_city(name):
        return F.when(F.col(name).isNotNull(), F.col(name).rlike(BIG_CITY_PATTERN).cast("int"))

    return (df
            .withColumn("is_commuter_peak", F.when(hour.isNotNull(), (working_day & in_peak).cast("int")))
            .withColumn("at_big_city", big_city("stop_name"))
            .withColumn("to_big_city", big_city("last_stop_name")))


def add_trip_history_features(df):
    """Minutes this train lost on the hop N-1 -> N, while standing at N, and since leaving N-3.

    Empty when an earlier stop or delay is missing: empty is not the same as "no change".
    """
    return (df
            .withColumn("prev_hop_delay_change", F.col("arrival_delay_min") - F.col("prev_departure_delay_min"))
            .withColumn("dwell_delay_change", F.col("departure_delay_min") - F.col("arrival_delay_min"))
            .withColumn("delay_change_3_stops", F.col("departure_delay_min") - F.col("back3_departure_delay_min")))


def add_network_load_features(df, stops):
    """How many different trains the timetable plans at station N in the same hour and on the same day.

    Busy stations have trains waiting for each other and for platforms; trains per day also show
    how big the station is. Our own train is counted, so the values are at least 1.
    """
    def planned_hour():
        # The departure, or the arrival at the last stop.
        return F.date_trunc("hour", F.coalesce(F.col("scheduled_departure"), F.col("scheduled_arrival")))

    stations = stops.select(*TRIP_COLUMNS, to_station_id("stop_id").alias("station_id"),
                            planned_hour().alias("hour"))
    per_hour = (stations.dropna(subset=["station_id", "hour"])
                .groupBy("station_id", "hour")
                .agg(F.countDistinct(*TRIP_COLUMNS).alias("station_trains_per_hour")))
    per_day = (stations.dropna(subset=["station_id"])
               .groupBy("station_id", "service_date")
               .agg(F.countDistinct("trip_id").alias("station_trains_per_day")))
    return (df.withColumn("hour", planned_hour())
            .join(per_hour, ["station_id", "hour"], "left")
            .join(per_day, ["station_id", "service_date"], "left")
            .drop("hour"))


# ---------- single hops between N and N+k ----------

def single_hops(model_stops):
    """Every hop i -> i+1 of every trip where stop i+1 directly follows stop i.

    Columns: TRIP_COLUMNS, stop_sequence (= i), station_id, next_station_id, departure_delay_min (at i),
    change (minutes lost running i -> i+1), departed_at (from i) and arrived_at (at i+1) in seconds.
    """
    trip_order = Window.partitionBy(*TRIP_COLUMNS).orderBy("stop_sequence")

    def following(name):
        return F.lead(name).over(trip_order).alias(f"next_{name}")

    stops = model_stops.select(*ROW_KEY, to_station_id("stop_id").alias("station_id"),
                               "scheduled_arrival", "scheduled_departure",
                               "arrival_delay_min", "departure_delay_min")
    return (stops.select("*", following("stop_sequence"), following("station_id"),
                         following("scheduled_arrival"), following("arrival_delay_min"))
            .filter(F.col("next_stop_sequence") == F.col("stop_sequence") + 1)
            .select(*ROW_KEY, *EDGE, "departure_delay_min",
                    (F.col("next_arrival_delay_min") - F.col("departure_delay_min")).alias("change"),
                    real_time_seconds("scheduled_departure", F.col("departure_delay_min")).alias("departed_at"),
                    real_time_seconds("next_scheduled_arrival", F.col("next_arrival_delay_min"))
                    .alias("arrived_at")))


def hops_on_the_way(pairs, hops):
    """Join every pair N -> N+k with its hops N -> N+1, ..., N+k-1 -> N+k (hops need hop_start).

    build_pairs keeps only pairs without missing stops, so every hop is there.
    """
    start = F.col("hop_start")
    return (pairs.join(hops, TRIP_COLUMNS)
            .filter((start >= F.col("stop_sequence")) & (start < F.col("next_stop_sequence"))))


# ---------- other trains in the last hour ----------

def recent_events(rows, events, places, time_column):
    """Pair every row with the events of OTHER trains at the same place in the hour before its "now".

    rows:   ROW_KEY + places + "now" (seconds)
    events: TRIP_COLUMNS + places + time_column (seconds) + any other columns
    Only events before "now" are used: the model may not see the future.
    """
    # Only the same hour slot and the one before are compared, not every train with every other.
    slot = F.floor(F.col("now") / RECENT_SECONDS)
    rows = rows.withColumn("slot", F.explode(F.array(slot, slot - 1)))
    events = (events
              .withColumnRenamed("service_date", "event_service_date")
              .withColumnRenamed("trip_id", "event_trip_id")
              .withColumn("slot", F.floor(F.col(time_column) / RECENT_SECONDS)))
    at = F.col(time_column)
    same_train = ((F.col("event_service_date") == F.col("service_date")) &
                  (F.col("event_trip_id") == F.col("trip_id")))
    return (rows.join(events, places + ["slot"])
            .filter((at >= F.col("now") - RECENT_SECONDS) & (at < F.col("now")) & ~same_train))


def count_recent(rows, events, places, count_name, average_name, key=ROW_KEY):
    """Number and average "value" of the recent events ("known_at") of other trains at the same place."""
    events = events.dropna(subset=["known_at", "value"])
    return (recent_events(rows, events, places, "known_at")
            .groupBy(*key)
            .agg(F.count("value").alias(count_name), F.avg("value").alias(average_name)))


def add_recent_traffic_features(df):
    """Minutes other trains lost in the last hour on the same way N -> N+k and while standing at N.

    There is no data about the causes of delays, but a problem on the line shows up in the
    delays of other trains. No other trains: the count is 0 and the average stays empty.
    """
    rows = df.select(*ROW_KEY, *EDGE, our_departure_seconds().alias("now"))
    way_events = df.select(
        *TRIP_COLUMNS, *EDGE,
        real_time_seconds("next_scheduled_arrival", F.col(TARGET)).alias("known_at"),
        (F.col(TARGET) - F.col("departure_delay_min")).alias("value"))
    stop_events = df.select(
        *TRIP_COLUMNS, "station_id",
        real_time_seconds("scheduled_departure", F.col("departure_delay_min")).alias("known_at"),
        (F.col("departure_delay_min") - F.col("arrival_delay_min")).alias("value"))

    edge = count_recent(rows, way_events, EDGE, "edge_recent_trains", "edge_recent_delay_change")
    station = count_recent(rows.drop("next_station_id"), stop_events, ["station_id"],
                           "station_recent_trains", "station_recent_dwell_change")
    return (df.join(edge, ROW_KEY, "left")
            .join(station, ROW_KEY, "left")
            .fillna(0, subset=["edge_recent_trains", "station_recent_trains"]))


def add_train_ahead_features(df, hops):
    """The last other train that left N towards N+1 in the hour before ours.

    A slow train close ahead blocks the line. Only what is known when our train leaves N:
    - ahead_gap_min: how many minutes earlier it left N;
    - ahead_delay_min: its delay when it left N;
    - ahead_arrived: 1 if it already arrived at N+1, 0 if it is still on the hop;
    - ahead_hop_change: minutes it lost on N -> N+1, only if it already arrived.
    All are empty when no such train left in the last hour.
    """
    hop = ["station_id", "hop_next_station_id"]
    first_hops = hops.select(*ROW_KEY, "station_id", F.col("next_station_id").alias("hop_next_station_id"))
    rows = df.select(*ROW_KEY, our_departure_seconds().alias("now")).join(first_hops, ROW_KEY)
    others = hops.select(*TRIP_COLUMNS, "station_id", F.col("next_station_id").alias("hop_next_station_id"),
                         "departed_at", "arrived_at", "change", F.col("departure_delay_min").alias("ahead_delay"))
    # With equal departure times the larger values win, so the result is the same on every run.
    latest = (recent_events(rows, others, hop, "departed_at")
              .groupBy(*ROW_KEY, "now")
              .agg(F.max(F.struct("departed_at", "arrived_at", "change", "ahead_delay")).alias("ahead")))

    arrived = F.col("ahead.arrived_at").isNotNull() & (F.col("ahead.arrived_at") < F.col("now"))
    ahead = latest.select(
        *ROW_KEY,
        ((F.col("now") - F.col("ahead.departed_at")) / 60.0).alias("ahead_gap_min"),
        F.col("ahead.ahead_delay").alias("ahead_delay_min"),
        arrived.cast("int").alias("ahead_arrived"),
        F.when(arrived, F.col("ahead.change")).alias("ahead_hop_change"))
    return df.join(ahead, ROW_KEY, "left")


def add_path_recent_features(df, hops):
    """Losses of other trains in the last hour on every single hop between N and N+k.

    edge_recent_delay_change sees only trains that went the whole way N -> N+k, and for k > 1
    that news is old. Here every hop counts on its own, with the trains that arrived at its end
    before our train leaves N:
    - path_recent_max_change: the largest average loss on one hop (the worst place right now);
    - path_recent_sum_change: the average losses of the hops with news, added up;
    - path_recent_trains: the number of observations (0 = no news, then both are empty).
    """
    pairs = df.select(*ROW_KEY, "next_stop_sequence", our_departure_seconds().alias("now"))
    way = hops.select(*TRIP_COLUMNS, F.col("stop_sequence").alias("hop_start"), *EDGE)
    rows = hops_on_the_way(pairs, way).drop("next_stop_sequence")
    events = hops.select(*TRIP_COLUMNS, *EDGE, F.col("arrived_at").alias("known_at"), F.col("change").alias("value"))

    per_hop = count_recent(rows, events, EDGE, "hop_recent_trains", "hop_recent_change",
                           key=ROW_KEY + ["hop_start"])
    summary = per_hop.groupBy(*ROW_KEY).agg(
        F.max("hop_recent_change").alias("path_recent_max_change"),
        F.sum("hop_recent_change").alias("path_recent_sum_change"),
        F.sum("hop_recent_trains").alias("path_recent_trains"))
    return df.join(summary, ROW_KEY, "left").fillna(0, subset=["path_recent_trains"])


# ---------- earlier days ----------

def past_history(rows, places, stats_end):
    """Sum up what happened at one place (a hop or a stop) on earlier days.

    rows: places + "service_date" + "change" (minutes lost, may be empty).
    Returns one row per (place, day) with past_hops, past_change, past_gains, past_recoveries.
    Two rules keep the target hidden:
    - only days up to stats_end are summed, so validation and test days are never seen;
    - a row sees only days before its own day: on day D the delays of day D are not known yet.
    """
    change = F.col("change")
    # Sums, not averages, so that days can be added up.
    per_day = (rows.filter((F.col("service_date") <= F.to_date(F.lit(stats_end))) & change.isNotNull())
               .groupBy(*places, "service_date")
               .agg(F.count("*").alias("day_hops"),
                    F.sum(change).alias("day_change"),
                    F.sum((change >= GAIN_MINUTES).cast("long")).alias("day_gains"),
                    F.sum((change <= -GAIN_MINUTES).cast("long")).alias("day_recoveries")))

    # Every (place, day) with rows gets the sums of all earlier days, also after stats_end.
    earlier_days = (Window.partitionBy(*places).orderBy("service_date")
                    .rowsBetween(Window.unboundedPreceding, -1))
    return (rows.select(*places, "service_date").distinct()
            .join(per_day, places + ["service_date"], "left")
            .select(*places, "service_date",
                    *[F.coalesce(F.sum(f"day_{name}").over(earlier_days), F.lit(0)).alias(f"past_{name}")
                      for name in HISTORY_NAMES]))


def add_edge_history_features(df, stats_end):
    """How many minutes trains usually lose on the way N -> N+k, and how often 3+ are lost or made up."""
    rows = df.select(*EDGE, "service_date", (F.col(TARGET) - F.col("departure_delay_min")).alias("change"))
    hops = F.coalesce(F.col("past_hops"), F.lit(0))
    return (df.join(past_history(rows, EDGE, stats_end), EDGE + ["service_date"], "left")
            .withColumn("edge_history_hops", hops)
            .withColumn("edge_typical_delay_change", average_if_enough(F.col("past_change"), hops))
            .withColumn("edge_share_gain_3min", average_if_enough(F.col("past_gains"), hops))
            .withColumn("edge_share_recover_3min", average_if_enough(F.col("past_recoveries"), hops))
            .drop(*[f"past_{name}" for name in HISTORY_NAMES]))


def single_hop_history(model_stops, hops, stats_end):
    """The earlier days of every single hop i -> i+1 of every trip.

    One row per (trip, hop_start = i) with hop_history_hops, hop_typical_change and hop_share_gain
    for running i -> i+1, and next_dwell_typical_change for standing at i+1.
    """
    dwells = model_stops.select(to_station_id("stop_id").alias("station_id"), "service_date",
                                (F.col("departure_delay_min") - F.col("arrival_delay_min")).alias("change"))
    hop_past = past_history(hops.select(*EDGE, "service_date", "change"), EDGE, stats_end)
    dwell_past = (past_history(dwells, ["station_id"], stats_end)
                  .select(F.col("station_id").alias("next_station_id"), "service_date",
                          average_if_enough(F.col("past_change"), F.col("past_hops"))
                          .alias("next_dwell_typical_change")))

    count = F.col("past_hops")
    return (hops.select(*ROW_KEY, *EDGE)
            .join(hop_past, EDGE + ["service_date"], "left")
            .join(dwell_past, ["next_station_id", "service_date"], "left")
            .select(*TRIP_COLUMNS, F.col("stop_sequence").alias("hop_start"),
                    F.coalesce(count, F.lit(0)).alias("hop_history_hops"),
                    average_if_enough(F.col("past_change"), count).alias("hop_typical_change"),
                    average_if_enough(F.col("past_gains"), count).alias("hop_share_gain"),
                    "next_dwell_typical_change"))


def add_path_history_features(df, model_stops, hops, stats_end):
    """The earlier days of every single hop between N and N+k, not only of the pair (N, N+k).

    Single hops are seen more often than the pair (other trains skip stops or run only part
    of the way), and they show where on the way trains usually lose minutes.
    """
    path = hops_on_the_way(df.select(*ROW_KEY, "next_stop_sequence"),
                           single_hop_history(model_stops, hops, stats_end))

    # 1 = the hop N -> N+1, k = the hop N+k-1 -> N+k.
    position = F.col("hop_start") - F.col("stop_sequence") + 1
    share = F.col("hop_share_gain")
    # Standing at the stops in between: not at N (already known) and not at N+k (after arrival).
    dwell_between = F.when(F.col("hop_start") < F.col("next_stop_sequence") - 1,
                           F.col("next_dwell_typical_change"))
    # The largest share wins; with equal shares the earlier hop.
    worst = F.max(F.when(share.isNotNull(), F.struct(share.alias("share"), (-position).alias("back"))))
    all_known = F.count("hop_typical_change") == F.count("*")

    summary = path.groupBy(*ROW_KEY).agg(
        F.min("hop_history_hops").alias("path_min_history_hops"),
        # Running on every hop + standing in between; a stop without history counts as 0.
        F.when(all_known, F.sum("hop_typical_change") + F.coalesce(F.sum(dwell_between), F.lit(0.0)))
        .alias("path_typical_delay_change"),
        F.max(share).alias("path_max_share_gain_3min"),
        # Chance to lose 3+ minutes on at least one hop if the hops were independent.
        F.when(all_known, 1 - F.product(1 - share)).alias("path_chance_any_gain_3min"),
        (-worst.getField("back")).alias("path_worst_hop"))
    return df.join(summary, ROW_KEY, "left")


# ---------- weather ----------

def add_weather_features(df, stations, hourly):
    """The weather at stop N in the last full hour before the train really leaves.

    For a departure at 14:37 the 14:00 values are used: precipitation, snowfall and gusts describe
    13:00-14:00, temperature and snow depth the moment 14:00, so all are known when the train leaves.
    Stations without coordinates (most foreign ones) get empty values.
    """
    cells = stations.filter(F.col("cell_id").isNotNull()).select("station_id", "cell_id")
    # The file has local time without a time zone, like the timetable; the UTC session keeps it as it is.
    hourly = hourly.withColumn("weather_hour", F.col("time").cast("timestamp"))
    last_3_hours = (Window.partitionBy("cell_id").orderBy(F.unix_timestamp("weather_hour"))
                    .rangeBetween(-2 * 3600, 0))
    weather = hourly.select(
        "cell_id", "weather_hour",
        F.col("temperature_2m").alias("weather_temperature_c"),
        F.col("precipitation").alias("weather_precipitation_mm"),
        F.sum("snowfall").over(last_3_hours).alias("weather_snowfall_3h_cm"),
        (F.col("snow_depth") * 100).alias("weather_snow_depth_cm"),  # metres -> cm
        F.col("wind_gusts_10m").alias("weather_wind_gust_kmh"))

    departure_hour = F.date_trunc("hour", F.timestamp_seconds(our_departure_seconds()))
    return (df.join(cells, "station_id", "left")
            .withColumn("weather_hour", departure_hour)
            .join(weather, ["cell_id", "weather_hour"], "left")
            .drop("cell_id", "weather_hour"))


# ---------- all together ----------

def build_features(pairs, stops, model_stops, stations, hourly, stats_end):
    """Add every feature to the pairs. stops: the full timetable of every trip."""
    hops = single_hops(model_stops)
    df = add_trip_features(pairs, stops)
    df = add_route_features(df)
    df = add_schedule_features(df)
    df = add_timetable_pace_features(df, stations)
    df = add_demand_features(df)
    df = add_trip_history_features(df)
    df = add_recent_traffic_features(df)
    df = add_network_load_features(df, stops)
    df = add_edge_history_features(df, stats_end)
    df = add_path_history_features(df, model_stops, hops, stats_end)
    df = add_train_ahead_features(df, hops)
    df = add_path_recent_features(df, hops)
    df = add_weather_features(df, stations, hourly)
    return df.select(*EXTRA_COLUMNS, *FEATURES, TARGET)


def parse_args():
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
    # Change the split dates in src/common/split_dates.py, not here.
    parser.add_argument("--stats-end", default=FIT_END, type=date.fromisoformat,
                        help="Last day (YYYY-MM-DD) used to learn the typical behaviour of hops")
    args = parser.parse_args()
    # "overwrite" deletes the output first, so it must never be an input.
    inputs = [args.pairs, args.stops, args.model_stops, args.duplicates, args.weather_stations, args.weather_hourly]
    if os.path.abspath(args.output) in map(os.path.abspath, inputs):
        parser.error("--output must be different from the input paths")
    return args


def print_report(saved, rows, output):
    print(f"\nRows saved:     {rows:,}")
    print(f"Features:       {len(FEATURES)}")

    print("\nEmpty values per feature:")
    empty = saved.select(*[F.sum(F.col(c).isNull().cast("long")).alias(c) for c in FEATURES]).first().asDict()
    for name, count in empty.items():
        print(f"  {name:24}{count:>9,}")

    print("\nRanges of numeric features:")
    saved.select(*NUMERIC_FEATURES).summary("min", "50%", "max").show(vertical=True)

    print("Different values per categorical feature:")
    saved.select(*[F.countDistinct(c).alias(c) for c in CATEGORICAL_FEATURES]).show(vertical=True)

    # Negative planned times would mean a problem in the timetable.
    for name in ["scheduled_travel_min", "scheduled_dwell_min"]:
        print(f"Negative {name}: {saved.filter(F.col(name) < 0).count():,}")
    print(f"\nSaved to: {output}")


def main():
    args = parse_args()
    # UTC keeps Spark from shifting times. Broadcast joins are off: the pairs are joined with
    # themselves, and a broadcast copy does not fit into the driver memory (docs/decisions.md).
    spark = (SparkSession.builder.appName("RailPredict-Build-Features")
             .master(args.master)
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.autoBroadcastJoinThreshold", "-1")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    try:
        pairs = spark.read.parquet(args.pairs)
        # The full timetable of every trip: model_stops misses some stops and clean_stops the
        # conflicting duplicates, whose times differ but still show where and when the trip runs.
        columns = ROW_KEY + ["stop_id", "stop_name", "scheduled_arrival", "scheduled_departure"]
        stops = (spark.read.parquet(args.stops).select(*columns)
                 .unionByName(spark.read.parquet(args.duplicates).select(*columns)))
        stations = spark.read.csv(args.weather_stations, header=True, schema=STATIONS_SCHEMA)

        result = build_features(pairs, stops, spark.read.parquet(args.model_stops), stations,
                                spark.read.parquet(args.weather_hourly), args.stats_end.isoformat())
        result.write.mode("overwrite").parquet(args.output)

        saved = spark.read.parquet(args.output)
        # This step only adds columns, so the number of rows must not change.
        pair_rows, saved_rows = pairs.count(), saved.count()
        if saved_rows != pair_rows:
            raise RuntimeError(f"Row count changed: {pair_rows} -> {saved_rows}")
        print_report(saved, saved_rows, args.output)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
