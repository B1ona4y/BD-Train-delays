"""Replay test-day feature rows (service_date >= TEST_START) into Kafka topic `train-updates`.

Start stream_predictor.py first (it subscribes to `latest` offsets).

Run locally:
  PYTHONPATH=src python src/streaming/producer.py --limit 3000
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


def iter_json_records(df: pd.DataFrame):
    """Yield (trip_id, JSON line) pairs in chunks. Uses json.dumps via Arrow instead of DataFrame.to_json
    so floats keep exact precision on GBT split boundaries and NaNs become null.
    """
    for start in range(0, len(df), JSON_CHUNK_ROWS):
        chunk = pa.Table.from_pandas(df.iloc[start:start + JSON_CHUNK_ROWS], preserve_index=False)
        for row in chunk.to_pylist():
            yield str(row["trip_id"]), json.dumps(row, ensure_ascii=False, default=str)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay test-day train events to Kafka.")
    parser.add_argument("--features", default=str(DEFAULT_FEATURES))
    parser.add_argument("--bootstrap", default=os.getenv("KAFKA_BOOTSTRAP", "localhost:9094"))
    parser.add_argument("--speed", type=float, default=60.0, help="Events per second (0 = max speed)")
    parser.add_argument("--limit", type=int, default=0, help="Max events to send (0 = all test rows)")
    args = parser.parse_args()

    df = pd.read_parquet(args.features, filters=[("service_date", ">=", TEST_START)])
    if df.empty:
        raise SystemExit(f"No rows with service_date >= {TEST_START} in {args.features}")

    df = df.sort_values(
        ["service_date", "departure_hour", "stop_sequence", "trip_id"], kind="mergesort"
    ).reset_index(drop=True)
    if args.limit > 0:
        df = df.head(args.limit)

    sleep_sec = 1.0 / args.speed if args.speed > 0 else 0.0
    producer = KafkaProducer(bootstrap_servers=args.bootstrap, linger_ms=20)

    print(f"Streaming {len(df):,} test events to '{TOPIC}' on {args.bootstrap} (speed={args.speed}/s)...")
    try:
        for idx, (trip_id, payload) in enumerate(iter_json_records(df)):
            if sleep_sec:
                time.sleep(sleep_sec)
            producer.send(TOPIC, key=trip_id.encode("utf-8"), value=payload.encode("utf-8"))
            if (idx + 1) % 500 == 0:
                producer.flush()
                print(f"  sent {idx + 1:,} / {len(df):,} events")
        producer.flush()
        print("Done.")
    finally:
        producer.close()


if __name__ == "__main__":
    main()
