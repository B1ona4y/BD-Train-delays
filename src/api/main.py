"""FastAPI service exposing live delay predictions from Kafka (`delay-predictions`).

Runs a background `AIOKafkaConsumer` (`auto_offset_reset="earliest"`, without a
consumer group so every API instance observes the full topic) and keeps the
latest prediction per `trip_id` in memory for the Streamlit live dashboard.

Run locally from the repository root (connecting to host-mapped Kafka):
  uvicorn src.api.main:app --host 0.0.0.0 --port 8000

Or inside a container (connecting to internal Kafka):
  KAFKA_BOOTSTRAP=kafka:9092 uvicorn src.api.main:app --host 0.0.0.0 --port 8000

Environment variables:
  KAFKA_BOOTSTRAP  Kafka broker address (default: localhost:9094)

Endpoints:
  GET /health       Service status, count of tracked trips, and Kafka broker
  GET /predictions  JSON list of the latest prediction object per active `trip_id`

Inputs:
  Kafka topic `delay-predictions`

Outputs:
  HTTP JSON responses on http://localhost:8000/predictions and /health
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from typing import Any

from aiokafka import AIOKafkaConsumer
from fastapi import FastAPI

TOPIC = "delay-predictions"
BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9094")

_latest_by_trip: dict[str, dict[str, Any]] = {}


async def _consume_loop() -> None:
    consumer = AIOKafkaConsumer(
        TOPIC,
        bootstrap_servers=BOOTSTRAP,
        auto_offset_reset="earliest",
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
    )
    await consumer.start()
    try:
        async for msg in consumer:
            item = msg.value
            if isinstance(item, dict) and item.get("trip_id"):
                _latest_by_trip[str(item["trip_id"])] = item
    except asyncio.CancelledError:
        pass
    finally:
        await consumer.stop()


@asynccontextmanager
async def lifespan(_: FastAPI):
    task = asyncio.create_task(_consume_loop())
    yield
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


app = FastAPI(title="TrainDelays Live Predictions API", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "active_trains": len(_latest_by_trip), "kafka_bootstrap": BOOTSTRAP}


@app.get("/predictions")
def get_predictions() -> list[dict[str, Any]]:
    return list(_latest_by_trip.values())