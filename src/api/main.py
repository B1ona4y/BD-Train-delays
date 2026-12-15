"""FastAPI service exposing live delay predictions from Kafka (`delay-predictions`).

Keeps the latest prediction per trip_id in memory via a background AIOKafkaConsumer.
Endpoints: GET /health, GET /predictions.

Run:
  uvicorn src.api.main:app --host 0.0.0.0 --port 8000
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
_kafka_status = "starting"  # "starting", "connected", or "error: <reason>"


def _parse_prediction(raw: bytes | None) -> dict[str, Any] | None:
    try:
        item = json.loads(raw.decode("utf-8"))
    except (AttributeError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return item if isinstance(item, dict) and item.get("trip_id") else None


async def _consume_loop() -> None:
    """Consume the full topic in the background, reconnecting on Kafka errors."""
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
        except (KafkaError, OSError) as exc:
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
    # Return 503 before Kafka connects so the dashboard shows a connection warning instead of an empty table
    if _kafka_status != "connected" and not _latest_by_trip:
        raise HTTPException(status_code=503, detail=f"Kafka at {BOOTSTRAP} is not available: {_kafka_status}")
    return list(_latest_by_trip.values())
