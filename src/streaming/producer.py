"""Replay test-day train departure events into Kafka topic `train-updates`.

Reads engineered feature rows from a Parquet dataset, keeps only test days
(`service_date >= TEST_START`), sorts events chronologically, and publishes
each departure as a JSON message keyed by `trip_id`. Playback pacing follows
the scheduled departure timestamps scaled by `--speed` and capped by
`--max-sleep`.

Start `stream_predictor.py` first so the streaming consumer is already
listening on `latest` offsets before events are emitted.

Run locally from the repository root (connecting to host-mapped Kafka):
  PYTHONPATH=src python src/streaming/producer.py

Or inside the Spark/Jupyter container (connecting to internal Kafka):
  PYTHONPATH=/opt/project/src python3 src/streaming/producer.py --bootstrap kafka:9092

Options:
  --features   Feature Parquet path (default: data/horizons/k3/features.parquet)
  --bootstrap  Kafka broker address (default: $KAFKA_BOOTSTRAP or localhost:9094)
  --speed      Replay speed multiplier; 0 sends without delay (default: 60.0)
  --max-sleep  Maximum pause between consecutive events in seconds (default: 2.0)
  --limit      Optional cap on emitted events; 0 sends all test rows (default: 0)

Inputs:
  data/horizons/k3/features.parquet  (filtered to service_date >= TEST_START)

Outputs:
  Kafka topic `train-updates` (JSON records keyed by `trip_id`)
"""

import argparse
import os
import time
from pathlib import Path

import pandas as pd
from kafka import KafkaProducer

from common.split_dates import TEST_START

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FEATURES = ROOT / "data" / "horizons" / "k3" / "features.parquet"
TOPIC = "train-updates"


def pick_time_column(df: pd.DataFrame) -> str | None:
    for col in ("scheduled_departure", "departure_ts", "scheduled_arrival", "event_time"):
        if col in df.columns:
            return col
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default=str(DEFAULT_FEATURES))
    parser.add_argument("--bootstrap", default=os.getenv("KAFKA_BOOTSTRAP", "localhost:9094"))
    parser.add_argument(
        "--speed",
        type=float,
        default=60.0,
        help="Replay speed (events/sec when exact timestamps are absent; 0 = max speed)",
    )
    parser.add_argument(
        "--max-sleep",
        type=float,
        default=2.0,
        help="Cap pause between events in seconds",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of events (0 = all)")
    args = parser.parse_args()

    df = pd.read_parquet(args.features)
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

    records_json = df.to_json(orient="records", date_format="iso", lines=True).splitlines()

    print(f"Streaming {len(records_json):,} test events to '{TOPIC}' on {args.bootstrap} (speed={args.speed})...")
    prev_ts = None
    try:
        for idx, payload in enumerate(records_json):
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
                print(f"  sent {idx + 1:,} / {len(records_json):,} events")

        producer.flush()
        print("Done.")
    finally:
        producer.close()


if __name__ == "__main__":
    main()