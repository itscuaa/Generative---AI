# 19.8 Health and Metrics Endpoints
import os
import time
from fastapi import APIRouter, Request
from pydantic import BaseModel

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    uptime_s: float
    version: str
    checks: dict


@router.get("/health", response_model=HealthResponse)
async def health(req: Request) -> HealthResponse:
    uptime = round(time.time() - getattr(req.app.state, "start_time", time.time()), 1)
    checks: dict = {}
    try:
        await req.app.state.openai.models.list()
        checks["openrouter"] = "ok"
    except Exception as e:
        checks["openrouter"] = f"error: {e}"

    return HealthResponse(
        status="ok" if all(v == "ok" for v in checks.values()) else "degraded",
        uptime_s=uptime,
        version=os.environ.get("APP_VERSION", "1.0.0"),
        checks=checks,
    )


@router.get("/metrics")
async def metrics(req: Request) -> dict:
    return {
        "uptime_seconds": round(
            time.time() - getattr(req.app.state, "start_time", time.time()), 1
        ),
        "requests_total": getattr(req.app.state, "requests_total", 0),
        "requests_errored": getattr(req.app.state, "requests_errored", 0),
        "tokens_total": getattr(req.app.state, "tokens_total", 0),
    }
