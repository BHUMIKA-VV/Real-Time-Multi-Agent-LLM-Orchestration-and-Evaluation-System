import os

from fastapi import FastAPI, HTTPException, Request, status
from sqlalchemy import desc, select

from app.db import get_session
from app.models import TraceEvent

app = FastAPI()

ALLOWED_API_KEYS = {key.strip() for key in os.getenv("API_KEYS", "devkey").split(",") if key.strip()}


@app.middleware("http")
async def authenticate_log_ui(request: Request, call_next):
    api_key = request.headers.get("X-API-Key")
    if api_key not in ALLOWED_API_KEYS:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing X-API-Key")
    return await call_next(request)


@app.get("/logs/recent")
def recent_logs(limit: int = 100):
    with get_session() as s:
        events = s.scalars(select(TraceEvent).order_by(desc(TraceEvent.id)).limit(limit)).all()
    return [
        {
            "timestamp": e.timestamp.isoformat(),
            "job_id": e.job_id,
            "agent_id": e.agent_id,
            "event_type": e.event_type,
            "latency_ms": e.latency_ms,
            "token_count": e.token_count,
            "policy_violation": e.policy_violation,
        }
        for e in events
    ]
