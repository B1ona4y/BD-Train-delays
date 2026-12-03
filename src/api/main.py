"""FastAPI service exposing live delay predictions from Kafka (`delay-predictions`).

Runs a background `AIOKafkaConsumer` (`auto_offset_reset="earliest"`, without a
consumer group so every API instance observes the full topic) and keeps the
latest prediction per `trip_id` in memory for the Streamlit live dashboard.
If Kafka is not reachable (e.g. the API starts before the broker), the consumer
tries again every RETRY_SECONDS; messages that are not a JSON object are skipped.

Run locally from the repository root (connecting to host-mapped Kafka):
  uvicorn src.api.main:app --host 0.0.0.0 --port 8000

Or inside a container (connecting to internal Kafka):
  KAFKA_BOOTSTRAP=kafka:9092 uvicorn src.api.main:app --host 0.0.0.0 --port 8000

Environment variables:
  KAFKA_BOOTSTRAP  Kafka broker address (default: localhost:9094)

Endpoints:
  GET /health       "ok" when connected to Kafka, otherwise "degraded" with the last
                    Kafka error; count of tracked trips, and Kafka broker
  GET /predictions  JSON list of the latest prediction object per active `trip_id`;
                    503 while Kafka is not reachable and nothing has been received yet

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
from aiokafka.errors import KafkaError
from fastapi import FastAPI, HTTPException

TOPIC = "delay-predictions"
BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9094")
RETRY_SECONDS = 5

_latest_by_trip: dict[str, dict[str, Any]] = {}
# "starting", "connected" or "error: <reason>"; shown by /health.
_kafka_status = "starting"


def _parse_prediction(raw: bytes | None) -> dict[str, Any] | None:
    """One message as a prediction object, or None if it is not a JSON object with a trip_id."""
    try:
        item = json.loads(raw.decode("utf-8"))
    except (AttributeError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return item if isinstance(item, dict) and item.get("trip_id") else None


async def _consume_loop() -> None:
    """Read the topic for as long as the API runs, connecting again after any Kafka error."""
    global _kafka_status
    while True:
        consumer = AIOKafkaConsumer(
            TOPIC,
            bootstrap_servers=BOOTSTRAP,
            auto_offset_reset="earliest",
        )
        try:
            await consumer.start()
            _kafka_status = "connected"
            async for msg in consumer:
                item = _parse_prediction(msg.value)
                if item is not None:
                    _latest_by_trip[str(item["trip_id"])] = item
        except asyncio.CancelledError:
            raise
        except (KafkaError, OSError) as exc:  # broker not reachable yet, connection lost, ...
            _kafka_status = f"error: {exc}"
        finally:
            await consumer.stop()
        await asyncio.sleep(RETRY_SECONDS)


@asynccontextmanager
async def lifespan(_: FastAPI):
    task = asyncio.create_task(_consume_loop())
    yield
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


app = FastAPI(title="TrainDelays Live Predictions API", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if _kafka_status == "connected" else "degraded",
        "kafka": _kafka_status,
        "active_trains": len(_latest_by_trip),
        "kafka_bootstrap": BOOTSTRAP,
    }


@app.get("/predictions")
def get_predictions() -> list[dict[str, Any]]:
    # Without this the dashboard would show "no predictions" instead of a connection problem.
    if _kafka_status != "connected" and not _latest_by_trip:
        raise HTTPException(status_code=503, detail=f"Kafka at {BOOTSTRAP} is not available: {_kafka_status}")
    return list(_latest_by_trip.values())