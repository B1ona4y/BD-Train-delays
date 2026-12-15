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

RECENT_SECONDS = 60 * 60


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
    travel = F.when(F.col("scheduled_travel_min") > 0, F.col("scheduled_travel_min"))
    usual = df.groupBy(*EDGE).agg(F.percentile_approx(travel, 0.5).alias("usual_travel_min"))
    start = stations.select("station_id", F.radians("lat").alias("lat1"), F.radians("lon").alias("lon1"))
    end = stations.select(F.col("station_id").alias("next_station_id"),
                          F.radians("lat").alias("lat2"), F.radians("lon").alias("lon2"))

    # Straight-line distance over the Earth (haversine).
    lat1, lon1, lat2, lon2 = map(F.col, ["lat1", "lon1", "lat2", "lon2"])
    a = F.sin((lat2 - lat1) / 2) ** 2 + F.cos(lat1) * F.cos(lat2) * F.sin((lon2 - lon1) / 2) ** 2
    distance_km = 2 * 6371.0 * F.asin(F.sqrt(a))
    return (df.join(usual, EDGE, "left")
            .join(start, "station_id", "left")
            .join(end, "next_station_id", "left")
            .withColumn("scheduled_travel_ratio", travel / F.col("usual_travel_min"))
            .withColumn("scheduled_speed_kmh", distance_km / (travel / 60.0)))


def add_demand_features(df):
    """Rush hours of working days and big cities: full trains and longer boarding.

    The working day comes from the departure time, so a night train after midnight gets
    the day it really leaves on. Empty when the time or the station name is unknown.
    """
    def big_city(name):
        # The 12 largest cities of Poland. "Warszawa Wschodnia" is in Warsaw, "Szczecinek" is not in Szczecin.
        return F.col(name).rlike("^(Warszawa|Kraków|Wrocław|Łódź|Poznań|Gdańsk|Szczecin|Lublin"
                                 "|Bydgoszcz|Białystok|Katowice|Gdynia)( |$)").cast("int")

    working_day = F.dayofweek("scheduled_departure").between(2, 6)
    in_peak = F.col("departure_hour").isin(6, 7, 8, 15, 16, 17)
    return (df
            .withColumn("is_commuter_peak", (working_day & in_peak).cast("int"))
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
            .join(per_day, ["station_id", "service_date"], "left"))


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
    """Join every pair N -> N+k with its hops N -> N+1, ..., N+k-1 -> N+k; a hop starts at hop_start.

    build_pairs keeps only pairs without missing stops, so every hop is there.
    """
    start = F.col("hop_start")
    return (pairs.join(hops.withColumnRenamed("stop_sequence", "hop_start"), TRIP_COLUMNS)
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
    rows = df.select(*ROW_KEY, our_departure_seconds().alias("now")).join(hops.select(*ROW_KEY, *EDGE), ROW_KEY)
    # With equal departure times the larger values win, so the result is the same on every run.
    latest = (recent_events(rows, hops.drop("stop_sequence"), EDGE, "departed_at")
              .groupBy(*ROW_KEY, "now")
              .agg(F.max(F.struct("departed_at", "arrived_at", "change", "departure_delay_min")).alias("ahead")))

    arrived = F.col("ahead.arrived_at").isNotNull() & (F.col("ahead.arrived_at") < F.col("now"))
    ahead = latest.select(
        *ROW_KEY,
        ((F.col("now") - F.col("ahead.departed_at")) / 60.0).alias("ahead_gap_min"),
        F.col("ahead.departure_delay_min").alias("ahead_delay_min"),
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
    rows = hops_on_the_way(pairs, hops.select(*ROW_KEY, *EDGE))
    events = hops.select(*TRIP_COLUMNS, *EDGE, F.col("arrived_at").alias("known_at"), F.col("change").alias("value"))

    per_hop = count_recent(rows, events, EDGE, "hop_recent_trains", "hop_recent_change",
                           key=ROW_KEY + ["hop_start"])
    summary = per_hop.groupBy(*ROW_KEY).agg(
        F.max("hop_recent_change").alias("path_recent_max_change"),
        F.sum("hop_recent_change").alias("path_recent_sum_change"),
        F.sum("hop_recent_trains").alias("path_recent_trains"))
    return df.join(summary, ROW_KEY, "left").fillna(0, subset=["path_recent_trains"])


# ---------- earlier days ----------

def past_history(rows, places):
    """What happened at one place (a hop or a stop) on earlier days.

    rows: places + "service_date" + "change" (minutes lost, may be empty).
    Returns one row per (place, day) with history_hops, typical_change, share_gain (3+ minutes lost)
    and share_recover (3+ minutes made up).
    Two rules keep the target hidden:
    - only days up to FIT_END are summed, so validation and test days are never seen;
    - a row sees only days before its own day: on day D the delays of day D are not known yet.
    """
    change = F.when(F.col("service_date") <= F.lit(FIT_END), F.col("change"))
    # Sums, not averages, so that days can be added up.
    per_day = rows.groupBy(*places, "service_date").agg(
        F.count(change).alias("hops"),
        F.sum(change).alias("change"),
        F.count_if(change >= 3).alias("gains"),
        F.count_if(change <= -3).alias("recoveries"))

    earlier_days = (Window.partitionBy(*places).orderBy("service_date")
                    .rowsBetween(Window.unboundedPreceding, -1))
    hops = F.sum("hops").over(earlier_days)

    def average(name):
        # With fewer than 10 hops an average is just noise, so it stays empty.
        return F.when(hops >= 10, F.sum(name).over(earlier_days) / hops)

    return per_day.select(*places, "service_date", hops.alias("history_hops"),
                          average("change").alias("typical_change"),
                          average("gains").alias("share_gain"),
                          average("recoveries").alias("share_recover"))


def add_edge_history_features(df):
    """How many minutes trains usually lose on the way N -> N+k, and how often 3+ are lost or made up."""
    rows = df.select(*EDGE, "service_date", (F.col(TARGET) - F.col("departure_delay_min")).alias("change"))
    history = past_history(rows, EDGE).withColumnsRenamed({
        "history_hops": "edge_history_hops",
        "typical_change": "edge_typical_delay_change",
        "share_gain": "edge_share_gain_3min",
        "share_recover": "edge_share_recover_3min"})
    return (df.join(history, EDGE + ["service_date"], "left")
            .fillna(0, subset=["edge_history_hops"]))


def add_path_history_features(df, model_stops, hops):
    """The earlier days of every single hop between N and N+k, not only of the pair (N, N+k).

    Single hops are seen more often than the pair (other trains skip stops or run only part
    of the way), and they show where on the way trains usually lose minutes.
    """
    # Standing at the end of a hop.
    dwells = model_stops.select(to_station_id("stop_id").alias("next_station_id"), "service_date",
                                (F.col("departure_delay_min") - F.col("arrival_delay_min")).alias("change"))
    dwell_history = past_history(dwells, ["next_station_id"]).select(
        "next_station_id", "service_date", F.col("typical_change").alias("typical_dwell_change"))
    hop_history = (hops.select(*ROW_KEY, *EDGE)
                   .join(past_history(hops, EDGE), EDGE + ["service_date"], "left")
                   .join(dwell_history, ["next_station_id", "service_date"], "left"))
    path = hops_on_the_way(df.select(*ROW_KEY, "next_stop_sequence"), hop_history)

    # 1 = the hop N -> N+1, k = the hop N+k-1 -> N+k.
    position = F.col("hop_start") - F.col("stop_sequence") + 1
    share = F.col("share_gain")
    # Standing at the stops in between: not at N (already known) and not at N+k (after arrival).
    dwell_between = F.when(F.col("hop_start") < F.col("next_stop_sequence") - 1, F.col("typical_dwell_change"))
    # The largest share wins; with equal shares the earlier hop.
    worst = F.min(F.when(share.isNotNull(), F.struct((-share).alias("share"), position.alias("position"))))
    all_known = F.count("typical_change") == F.count("*")

    summary = path.groupBy(*ROW_KEY).agg(
        F.min(F.coalesce("history_hops", F.lit(0))).alias("path_min_history_hops"),
        # Running on every hop + standing in between; a stop without history counts as 0.
        F.when(all_known, F.sum("typical_change") + F.coalesce(F.sum(dwell_between), F.lit(0.0)))
        .alias("path_typical_delay_change"),
        F.max(share).alias("path_max_share_gain_3min"),
        # Chance to lose 3+ minutes on at least one hop if the hops were independent.
        F.when(all_known, 1 - F.product(1 - share)).alias("path_chance_any_gain_3min"),
        worst.getField("position").alias("path_worst_hop"))
    return df.join(summary, ROW_KEY, "left")


# ---------- weather ----------

def add_weather_features(df, stations, hourly):
    """The weather at stop N in the last full hour before the train really leaves.

    For a departure at 14:37 the 14:00 values are used: precipitation, snowfall and gusts describe
    13:00-14:00, temperature and snow depth the moment 14:00, so all are known when the train leaves.
    Stations without coordinates (most foreign ones) get empty values.
    """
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
    return (df.join(stations.select("station_id", "cell_id"), "station_id", "left")
            .withColumn("weather_hour", departure_hour)
            .join(weather, ["cell_id", "weather_hour"], "left"))


# ---------- all together ----------

def build_features(pairs, stops, model_stops, stations, hourly):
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
    df = add_edge_history_features(df)
    df = add_path_history_features(df, model_stops, hops)
    df = add_train_ahead_features(df, hops)
    df = add_path_recent_features(df, hops)
    df = add_weather_features(df, stations, hourly)
    # Not features: service_date is for the split, trip_id for checks, target_outlier for evaluation.
    return df.select(*TRIP_COLUMNS, "target_outlier", *FEATURES, TARGET)


def main():
    parser = argparse.ArgumentParser(description="Create model features using Spark")
    parser.add_argument("--pairs", default="/opt/project/data/clean/stop_pairs.parquet")
    parser.add_argument("--output", default="/opt/project/data/clean/features.parquet")
    args = parser.parse_args()
    # "overwrite" deletes the output first, so it must never be the input.
    if os.path.abspath(args.output) == os.path.abspath(args.pairs):
        parser.error("--output must be different from --pairs")

    # UTC keeps Spark from shifting times. Broadcast joins are off: the pairs are joined with
    # themselves, and a broadcast copy does not fit into the driver memory (docs/decisions.md).
    spark = (SparkSession.builder.appName("RailPredict-Build-Features")
             .master(os.environ.get("SPARK_MASTER", "local[*]"))
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.autoBroadcastJoinThreshold", "-1")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    try:
        pairs = spark.read.parquet(args.pairs)
        # The full timetable of every trip: model_stops misses some stops and clean_stops the
        # conflicting duplicates, whose times differ but still show where and when the trip runs.
        stops = spark.read.parquet("/opt/project/data/clean/clean_stops.parquet",
                                   "/opt/project/data/clean/review_duplicates.parquet")
        result = build_features(
            pairs, stops,
            model_stops=spark.read.parquet("/opt/project/data/clean/model_stops.parquet"),
            stations=spark.read.csv("/opt/project/data/weather/stations.csv", header=True),
            hourly=spark.read.parquet("/opt/project/data/weather/hourly.parquet"))
        result.write.mode("overwrite").parquet(args.output)

        # This step only adds columns, so the number of rows must not change.
        pair_rows, saved_rows = pairs.count(), spark.read.parquet(args.output).count()
        if saved_rows != pair_rows:
            raise RuntimeError(f"Row count changed: {pair_rows} -> {saved_rows}")
        print(f"\nSaved {saved_rows:,} rows with {len(FEATURES)} features to {args.output}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
