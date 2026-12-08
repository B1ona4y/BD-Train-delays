"""Download station coordinates and hourly weather for the days in the raw data.

Input:  data/dirty/*.parquet          raw stops: station numbers, names and dates
Output: data/weather/stations.csv     one row per station: coordinates and weather cell
        data/weather/hourly.parquet   one row per weather cell and hour

The raw data has no coordinates, so stations are found in OpenStreetMap by their name.
The weather comes from Open-Meteo (reanalysis, about 25 km), hour by hour in Polish local time,
like the timetable. Both services are free and need no key. The files are committed, so
build_features.py needs no internet and every run uses exactly the same weather.

Plain Python, no Spark: it only downloads small tables. Run from the repository root:
  docker compose exec jupyter python /opt/project/src/etl/fetch_weather.py
"""

import argparse
import glob
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import timedelta

import pandas as pd

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
# All railway stations and halts in Poland, as points.
OVERPASS_QUERY = """
[out:json][timeout:170];
area["ISO3166-1"="PL"][admin_level=2]->.pl;
(
  node["railway"~"^(station|halt)$"](area.pl);
  node["public_transport"="station"]["train"="yes"](area.pl);
);
out body;
"""

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
# Precipitation, snowfall and gusts describe the hour BEFORE the time of the row,
# temperature and snow depth the moment itself.
WEATHER_VARIABLES = ["temperature_2m", "precipitation", "snowfall", "snow_depth", "wind_gusts_10m"]
TIME_ZONE = "Europe/Warsaw"

# Square cells of this size (degrees), about the resolution of the weather data:
# stations in one cell would get the same values anyway.
CELL_DEGREES = 0.25
# The free service has limits: this many cells per request, and a pause after each.
CELLS_PER_REQUEST = 50
PAUSE_SECONDS = 2

# OpenStreetMap points with one name further apart than this are different places,
# so we cannot tell which one is ours.
MAX_SAME_NAME_KM = 5

# A neutral client name: the services ask automated clients to identify themselves.
USER_AGENT = "bd-train-delays-student-project"


# ---------- helpers ----------

def http_get_json(url, params=None, data=None, attempts=4):
    """Download JSON, trying again after a pause if the service is busy."""
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    body = urllib.parse.urlencode(data).encode() if data else None
    request = urllib.request.Request(url, data=body, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=200) as response:
                return json.load(response)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as error:
            if attempt == attempts:
                raise
            wait = 30 * attempt
            print(f"  request failed ({error}), trying again in {wait} s")
            time.sleep(wait)


def normalize_name(name):
    """'Kraków-Płaszów' -> 'kraków płaszów': no case, hyphens or extra spaces."""
    return re.sub(r"\s+", " ", name.lower().replace("-", " ")).strip()


def distance_km(lat1, lon1, lat2, lon2):
    """Approximate distance, good enough for a few kilometres."""
    dx = (lon2 - lon1) * 111.3 * math.cos(math.radians((lat1 + lat2) / 2))
    dy = (lat2 - lat1) * 111.3
    return math.hypot(dx, dy)


def cell_centre(value):
    return round(round(value / CELL_DEGREES) * CELL_DEGREES, 4)


# ---------- stations ----------

def read_stations(input_dir):
    """Station numbers and names from the raw data, and the first and last service day."""
    files = sorted(glob.glob(os.path.join(input_dir, "*.parquet")))
    if not files:
        raise SystemExit(f"No parquet files in {input_dir}")
    raw = pd.concat(pd.read_parquet(f, columns=["service_date", "stop_id", "stop_name"]) for f in files)

    # Same rule as build_features.py: 37796_RAIL_1_1 -> 37796.
    raw["station_id"] = raw["stop_id"].str.split("_").str[0]
    names = raw.dropna(subset=["station_id", "stop_name"])[["station_id", "stop_name"]].drop_duplicates()
    several = names["station_id"].duplicated(keep=False)
    if several.any():
        print(f"Warning: {names[several]['station_id'].nunique()} station numbers have several names, "
              "the first name is used")
    stations = names.drop_duplicates("station_id").sort_values("station_id").reset_index(drop=True)

    days = pd.to_datetime(raw["service_date"])
    return stations, days.min().date(), days.max().date()


def download_osm_stations():
    """All named railway stations of Poland from OpenStreetMap: name, lat, lon."""
    print("Downloading stations from OpenStreetMap ...")
    answer = http_get_json(OVERPASS_URL, data={"data": OVERPASS_QUERY})
    rows = [{"name": e["tags"]["name"], "lat": e["lat"], "lon": e["lon"]}
            for e in answer["elements"] if "name" in e.get("tags", {})]
    if not rows:
        raise SystemExit(f"OpenStreetMap returned no stations: {answer.get('remark', '')}")
    print(f"  {len(rows):,} stations with a name")
    return pd.DataFrame(rows)


def osm_places(osm):
    """Normalized name -> (lat, lon), or "ambiguous" when the points of one name are far apart.

    Several points with one name usually are one station (the building and the platforms),
    so their average is used.
    """
    places = {}
    for key, group in osm.groupby(osm["name"].map(normalize_name)):
        lat, lon = group["lat"].mean(), group["lon"].mean()
        spread = max(distance_km(lat, lon, a, b) for a, b in zip(group["lat"], group["lon"]))
        places[key] = (lat, lon) if spread <= MAX_SAME_NAME_KM / 2 else "ambiguous"
    return places


def look_up(places, name):
    """(lat, lon), "ambiguous" or "not_found". A platform falls back to its station:
    "Warszawa Zachodnia (Peron 9)" -> "Warszawa Zachodnia"."""
    key = normalize_name(name)
    if key not in places:
        key = re.sub(r"\s*\([^)]*\)$", "", key)
    return places.get(key, "not_found")


def add_coordinates(stations, osm):
    """Add match ("found", "ambiguous", "not_found"), lat, lon and the weather cell to every station."""
    places = osm_places(osm)
    found = stations["stop_name"].map(lambda name: look_up(places, name))
    is_point = found.map(lambda value: isinstance(value, tuple))
    stations = stations.assign(
        match=found.where(~is_point, "found"),
        lat=found[is_point].str[0],
        lon=found[is_point].str[1],
    )

    has_point = stations["lat"].notna()
    cell_lat = stations.loc[has_point, "lat"].map(cell_centre)
    cell_lon = stations.loc[has_point, "lon"].map(cell_centre)
    stations.loc[has_point, "cell_id"] = cell_lat.map("{:.2f}".format) + "_" + cell_lon.map("{:.2f}".format)
    stations["lat"] = stations["lat"].round(5)
    stations["lon"] = stations["lon"].round(5)
    return stations


# ---------- weather ----------

def download_weather(cells, start, end):
    """Hourly weather for every cell centre, in local time."""
    tables = []
    for first in range(0, len(cells), CELLS_PER_REQUEST):
        batch = cells[first:first + CELLS_PER_REQUEST]
        print(f"Downloading weather: cells {first + 1}-{first + len(batch)} of {len(cells)} ...")
        answer = http_get_json(WEATHER_URL, params={
            "latitude": ",".join(cell.split("_")[0] for cell in batch),
            "longitude": ",".join(cell.split("_")[1] for cell in batch),
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "hourly": ",".join(WEATHER_VARIABLES),
            "timezone": TIME_ZONE,
        })
        # One location comes as an object, several as a list in the same order.
        answers = answer if isinstance(answer, list) else [answer]
        if len(answers) != len(batch):
            raise RuntimeError(f"Asked for {len(batch)} cells, got {len(answers)}")
        for cell, location in zip(batch, answers):
            table = pd.DataFrame(location["hourly"])
            table.insert(0, "cell_id", cell)
            tables.append(table)
        time.sleep(PAUSE_SECONDS)

    weather = pd.concat(tables, ignore_index=True)
    # Local time without a time zone, like the timetable. Microseconds: Spark cannot read
    # the nanoseconds older pandas versions write by default.
    weather["time"] = pd.to_datetime(weather["time"]).astype("datetime64[us]")
    return weather


def check_weather(weather, first_day, end):
    # Open-Meteo has no values yet for the last hours.
    empty = weather[WEATHER_VARIABLES].isna().any(axis=1)
    if empty.any():
        print(f"\nWarning: {empty.sum():,} hours have empty values, last full hour: "
              f"{weather.loc[~empty, 'time'].max()}")
    if weather["time"].min().date() > first_day or weather["time"].max().date() < end:
        raise RuntimeError("The weather does not cover all service days")


# ---------- all together ----------

def parse_args():
    parser = argparse.ArgumentParser(description="Download station coordinates and hourly weather")
    parser.add_argument("--input", default="/opt/project/data/dirty")
    parser.add_argument("--output-dir", default="/opt/project/data/weather")
    return parser.parse_args()


def main():
    args = parse_args()

    stations, first_day, last_day = read_stations(args.input)
    # Night trains of the last service day run after midnight.
    end = last_day + timedelta(days=1)
    print(f"{len(stations):,} stations, service days {first_day} - {last_day}")

    stations = add_coordinates(stations, download_osm_stations())
    print("\nStations by match result:")
    print(stations["match"].value_counts().to_string())

    cells = sorted(stations["cell_id"].dropna().unique())
    weather = download_weather(cells, first_day, end)
    check_weather(weather, first_day, end)

    os.makedirs(args.output_dir, exist_ok=True)
    stations_path = os.path.join(args.output_dir, "stations.csv")
    weather_path = os.path.join(args.output_dir, "hourly.parquet")
    stations.to_csv(stations_path, index=False)
    weather.to_parquet(weather_path, index=False)

    print(f"\nCells:  {len(cells):,}")
    print(f"Hours:  {len(weather):,} ({weather['time'].min()} - {weather['time'].max()})")
    print(f"Saved to: {stations_path}\n          {weather_path}")


if __name__ == "__main__":
    main()
