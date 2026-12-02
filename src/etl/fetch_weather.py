"""Download station coordinates and hourly weather for the days in the raw data.

Input:  data/dirty/*.parquet               (raw stops: station numbers, names and dates)
Output: data/weather/stations.csv          One row per station: coordinates and weather cell
        data/weather/hourly.parquet        One row per weather cell and hour

The raw data has no coordinates, so stations are found in OpenStreetMap by their name.
The weather comes from Open-Meteo (reanalysis, about 25 km resolution), hour by hour,
in Polish local time, like the timetable. Both services are free and need no key.

The files are saved next to the raw data and committed, so build_features.py
does not need the internet and every run uses exactly the same weather.

This is a plain Python script (no Spark): it only downloads small tables.
Run from the repository root:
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
# Hourly values. Precipitation, snowfall and gusts describe the hour BEFORE the time
# of the row (a sum or a maximum), temperature and snow depth the moment itself.
WEATHER_VARIABLES = ["temperature_2m", "precipitation", "snowfall", "snow_depth", "wind_gusts_10m"]
# Same local time as the timetable in the raw data.
TIME_ZONE = "Europe/Warsaw"

# Stations are grouped into square cells of this size (degrees). The weather data
# has about the same resolution, so stations in one cell would get the same values anyway.
CELL_DEGREES = 0.25
# Cells per request to Open-Meteo, and a pause between requests (the free service has limits).
CELLS_PER_REQUEST = 50
PAUSE_SECONDS = 2

# If OpenStreetMap has several stations with the same name further apart than this,
# we cannot tell which one is ours, so the station gets no coordinates.
MAX_SAME_NAME_KM = 5

# A neutral client name: the services ask automated clients to identify themselves.
USER_AGENT = "bd-train-delays-student-project"


def http_get_json(url, params=None, data=None, attempts=4):
    """Download JSON. Try again after a pause if the service is busy."""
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
    """Compare names without case, hyphens and extra spaces: 'Kraków-Płaszów' = 'kraków płaszów'."""
    return re.sub(r"\s+", " ", name.lower().replace("-", " ")).strip()


def distance_km(lat1, lon1, lat2, lon2):
    """Approximate distance between two points (good enough for a few kilometres)."""
    dx = (lon2 - lon1) * 111.3 * math.cos(math.radians((lat1 + lat2) / 2))
    dy = (lat2 - lat1) * 111.3
    return math.hypot(dx, dy)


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
    """All railway stations of Poland from OpenStreetMap: name, latitude, longitude."""
    print("Downloading stations from OpenStreetMap ...")
    answer = http_get_json(OVERPASS_URL, data={"data": OVERPASS_QUERY})
    rows = [{"name": e["tags"]["name"], "lat": e["lat"], "lon": e["lon"]}
            for e in answer["elements"] if "name" in e.get("tags", {})]
    if not rows:
        raise SystemExit(f"OpenStreetMap returned no stations: {answer.get('remark', '')}")
    print(f"  {len(rows):,} stations with a name")
    return pd.DataFrame(rows)


def add_coordinates(stations, osm):
    """Find every station in OpenStreetMap by its name.

    Several OpenStreetMap points with one name usually describe the same station
    (for example the building and the platforms), so their average is used.
    If they are far apart, these are different places, and the station stays without coordinates.
    """
    osm = osm.assign(key=osm["name"].map(normalize_name))
    places = {}
    for key, group in osm.groupby("key"):
        lat, lon = group["lat"].mean(), group["lon"].mean()
        spread = max(distance_km(lat, lon, a, b) for a, b in zip(group["lat"], group["lon"]))
        places[key] = (lat, lon) if spread <= MAX_SAME_NAME_KM / 2 else "ambiguous"

    def look_up(name):
        key = normalize_name(name)
        # "Warszawa Zachodnia (Peron 9)" is a platform: if it is not found, try the station itself.
        if key not in places:
            key = re.sub(r"\s*\([^)]*\)$", "", key)
        return places.get(key, "not_found")

    found = stations["stop_name"].map(look_up)
    is_point = found.map(lambda value: isinstance(value, tuple))
    stations = stations.assign(
        match=found.where(~is_point, "found"),
        lat=found[is_point].str[0],
        lon=found[is_point].str[1],
    )

    # The cell is the centre of the grid square the station is in.
    def snap(value):
        return round(round(value / CELL_DEGREES) * CELL_DEGREES, 4)

    has_point = stations["lat"].notna()
    cell_lat = stations.loc[has_point, "lat"].map(snap)
    cell_lon = stations.loc[has_point, "lon"].map(snap)
    stations.loc[has_point, "cell_id"] = cell_lat.map("{:.2f}".format) + "_" + cell_lon.map("{:.2f}".format)
    stations["lat"] = stations["lat"].round(5)
    stations["lon"] = stations["lon"].round(5)
    return stations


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
        # One location returns one object, several return a list in the same order.
        answers = answer if isinstance(answer, list) else [answer]
        if len(answers) != len(batch):
            raise RuntimeError(f"Asked for {len(batch)} cells, got {len(answers)}")
        for cell, location in zip(batch, answers):
            table = pd.DataFrame(location["hourly"])
            table.insert(0, "cell_id", cell)
            tables.append(table)
        time.sleep(PAUSE_SECONDS)

    weather = pd.concat(tables, ignore_index=True)
    # "2026-11-17T14:00" -> local time without a time zone, like the timetable.
    # Microseconds: Spark cannot read the nanoseconds older pandas versions write by default.
    weather["time"] = pd.to_datetime(weather["time"]).astype("datetime64[us]")
    return weather


def main():
    parser = argparse.ArgumentParser(description="Download station coordinates and hourly weather")
    parser.add_argument("--input", default="/opt/project/data/dirty")
    parser.add_argument("--output-dir", default="/opt/project/data/weather")
    args = parser.parse_args()

    stations, first_day, last_day = read_stations(args.input)
    # Night trains of the last service day run after midnight, so take one more day.
    end = last_day + timedelta(days=1)
    print(f"{len(stations):,} stations, service days {first_day} - {last_day}")

    stations = add_coordinates(stations, download_osm_stations())
    print("\nStations by match result:")
    print(stations["match"].value_counts().to_string())

    cells = sorted(stations["cell_id"].dropna().unique())
    weather = download_weather(cells, first_day, end)

    # Open-Meteo returns empty values for hours it does not have yet (the last days).
    empty = weather[WEATHER_VARIABLES].isna().any(axis=1)
    if empty.any():
        print(f"\nWarning: {empty.sum():,} hours have empty values, last full hour: "
              f"{weather.loc[~empty, 'time'].max()}")
    if weather["time"].min().date() > first_day or weather["time"].max().date() < end:
        raise RuntimeError("The weather does not cover all service days")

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
