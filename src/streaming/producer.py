"""Replay test-day train departure events into Kafka topic `train-updates`.

Reads engineered feature rows from a Parquet dataset, keeps only test days
(`service_date >= TEST_START`), and publishes each row as a JSON message keyed
by `trip_id`.

Pacing: features.parquet has no departure time column, so the events are sent
in the order day -> departure hour -> stop number -> trip, at `--speed` events
per second. One test day is about 100,000 events, i.e. about half an hour at the
default speed, so use `--limit` for a quick demo. (If the Parquet file does have
one of the time columns listed in `pick_time_column`, the pauses follow that
time divided by `--speed` instead, capped by `--max-sleep`.)

Start `stream_predictor.py` first so the streaming consumer is already
listening on `latest` offsets before events are emitted.

Run locally from the repository root (connecting to host-mapped Kafka):
  PYTHONPATH=src python src/streaming/producer.py

Or inside the Spark/Jupyter container (connecting to internal Kafka):
  PYTHONPATH=/opt/project/src python3 src/streaming/producer.py --bootstrap kafka:9092

Options:
  --features   Feature Parquet path (default: data/horizons/k3/features.parquet)
  --bootstrap  Kafka broker address (default: $KAFKA_BOOTSTRAP or localhost:9094)
  --speed      Events per second (a time multiplier if there is a time column);
               0 sends without delay (default: 60.0)
  --max-sleep  Maximum pause between consecutive events in seconds (default: 2.0)
  --limit      Optional cap on emitted events; 0 sends all test rows (default: 0)

Inputs:
  data/horizons/k3/features.parquet  (filtered to service_date >= TEST_START)

Outputs:
  Kafka topic `train-updates` (JSON records keyed by `trip_id`)
"""

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
from kafka import KafkaProducer

from common.split_dates import TEST_START

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FEATURES = ROOT / "data" / "horizons" / "k3" / "features.parquet"
TOPIC = "train-updates"
JSON_CHUNK_ROWS = 10_000


def pick_time_column(df: pd.DataFrame) -> str | None:
    for col in ("scheduled_departure", "departure_ts", "scheduled_arrival", "event_time"):
        if col in df.columns:
            return col
    return None


def iter_json_records(df: pd.DataFrame):
    """One JSON line per row, built in chunks so the whole replay is never held as text at once.

    Not `DataFrame.to_json`: it rounds floats (at most 15 decimals), and a value that sat exactly
    on a GBT split would then go to the other branch. `json.dumps` writes every float exactly.
    Arrow turns NaN into null, so empty values are sent as JSON null.
    """
    for start in range(0, len(df), JSON_CHUNK_ROWS):
        chunk = pa.Table.from_pandas(df.iloc[start:start + JSON_CHUNK_ROWS], preserve_index=False)
        for row in chunk.to_pylist():
            yield json.dumps(row, ensure_ascii=False, default=str)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default=str(DEFAULT_FEATURES))
    parser.add_argument("--bootstrap", default=os.getenv("KAFKA_BOOTSTRAP", "localhost:9094"))
    parser.add_argument(
        "--speed",
        type=float,
        default=60.0,
        help="Events per second (time multiplier if the data has a time column); 0 = max speed",
    )
    parser.add_argument(
        "--max-sleep",
        type=float,
        default=2.0,
        help="Cap pause between events in seconds",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of events (0 = all)")
    args = parser.parse_args()

    # Read only the test days: the whole file would need several times more memory.
    df = pd.read_parquet(args.features, filters=[("service_date", ">=", TEST_START)])
    df["service_date"] = pd.to_datetime(df["service_date"]).dt.date
    df = df[df["service_date"] >= TEST_START].copy()
    if df.empty:
        raise SystemExit(f"No rows with service_date >= {TEST_START} in {args.features}")

    time_col = pick_time_column(df)
    sort_cols = [
        c for c in (time_col, "service_date", "departure_hour", "stop_sequence", "trip_id")
        if c and c in df.columns
    ]
    df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    if args.limit > 0:
        df = df.head(args.limit)

    event_times = pd.to_datetime(df[time_col], errors="coerce") if time_col else None

    producer = KafkaProducer(
        bootstrap_servers=args.bootstrap,
        linger_ms=20,
    )

    print(f"Streaming {len(df):,} test events to '{TOPIC}' on {args.bootstrap} (speed={args.speed})...")
    prev_ts = None
    try:
        for idx, payload in enumerate(iter_json_records(df)):
            if args.speed > 0:
                if event_times is not None:
                    cur_ts = event_times.iloc[idx]
                    if pd.notna(cur_ts) and prev_ts is not None and cur_ts > prev_ts:
                        delay_sec = min((cur_ts - prev_ts).total_seconds() / args.speed, args.max_sleep)
                        if delay_sec > 0.005:
                            time.sleep(delay_sec)
                    if pd.notna(cur_ts):
                        prev_ts = cur_ts
                else:
                    time.sleep(min(1.0 / args.speed, args.max_sleep))

            key_bytes = str(df.at[idx, "trip_id"]).encode("utf-8") if "trip_id" in df.columns else None
            producer.send(TOPIC, key=key_bytes, value=payload.encode("utf-8"))

            if (idx + 1) % 500 == 0:
                producer.flush()
                print(f"  sent {idx + 1:,} / {len(df):,} events")

        producer.flush()
        print("Done.")
    finally:
        producer.close()


if __name__ == "__main__":
    main()