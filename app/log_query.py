from fastapi import FastAPI
from sqlalchemy import desc, select

from app.db import get_session
from app.models import TraceEvent

app = FastAPI()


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
