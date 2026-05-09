
import os

from fastapi import FastAPI, HTTPException, Request, status

from fastapi.responses import JSONResponse, StreamingResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from sqlalchemy import desc, select

from app.db import get_session
from app.evals import run_eval_and_store
from app.models import Base, EvalRun, Job, JobStatus, PromptDecision, PromptDecisionLog, PromptProposal, TraceEvent
from app.orchestrator import stream_job
from app.schemas import PromptReviewRequest, QueryRequest

app = FastAPI(docs_url="/docs", redoc_url="/redoc", openapi_url="/openapi.json")

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)

ALLOWED_API_KEYS = {key.strip() for key in os.getenv("API_KEYS", "devkey").split(",") if key.strip()}


@app.middleware("http")
async def authenticate_request(request: Request, call_next):
    # Allow unauthenticated health + docs/redoc/openapi endpoints (Swagger UI fetches these)
    if (
        request.url.path in {"/health", "/docs", "/docs/", "/redoc", "/redoc/", "/openapi.json"}
        or request.url.path.startswith("/docs/")
        or request.url.path.startswith("/redoc/")
    ):
        return await call_next(request)


    api_key = request.headers.get("X-API-Key")
    if api_key not in ALLOWED_API_KEYS:
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={"error_code": "UNAUTHORIZED", "message": "Invalid or missing X-API-Key"},
        )
    return await call_next(request)



@app.exception_handler(RateLimitExceeded)
def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={"error_code": "RATE_LIMIT_EXCEEDED", "message": "Too many requests."},
    )


@app.on_event("startup")
def startup():
    from app.db import engine

    Base.metadata.create_all(bind=engine)


def err(code: str, message: str, job_id: str | None = None, status: int = 400):
    return JSONResponse(status_code=status, content={"error_code": code, "message": message, "job_id": job_id})


@app.post("/v1/query/stream")
def submit_query_stream(payload: QueryRequest):



    with get_session() as s:
        job = Job(query=payload.query, status=JobStatus.queued)
        s.add(job)
        s.flush()
        s.add(TraceEvent(job_id=job.id, agent_id="system", event_type="job_queued", payload={"query": payload.query}))
        job_id = job.id
    return StreamingResponse(stream_job(job_id), media_type="text/event-stream", headers={"X-Job-Id": job_id})


@app.get("/v1/jobs/{job_id}/trace")
def get_trace(job_id: str):

    with get_session() as s:
        job = s.get(Job, job_id)
        if not job:
            return err("JOB_NOT_FOUND", "No job exists for the provided ID.", job_id, 404)
        status = job.status.value
        final_answer = job.final_answer
        rows = s.scalars(select(TraceEvent).where(TraceEvent.job_id == job_id).order_by(TraceEvent.id.asc())).all()
        events = [
            {
                "timestamp": e.timestamp.isoformat(),
                "agent_id": e.agent_id,
                "event_type": e.event_type,
                "input_hash": e.input_hash,
                "output_hash": e.output_hash,
                "latency_ms": e.latency_ms,
                "token_count": e.token_count,
                "policy_violation": e.policy_violation,
                "payload": e.payload,
            }
            for e in rows
        ]
    return {
        "job_id": job_id,
        "status": status,
        "final_answer": final_answer,
        "events": events,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/evals/latest-summary")
def latest_eval_summary():

    with get_session() as s:
        latest = s.scalar(select(EvalRun).order_by(desc(EvalRun.created_at)))
        if not latest:
            return err("EVAL_NOT_FOUND", "No eval run has been executed yet.", None, 404)
        payload = {"eval_run_id": latest.id, "created_at": latest.created_at.isoformat(), "summary": latest.summary}
    return payload


@app.post("/v1/prompts/{proposal_id}/review")
def review_prompt(proposal_id: str, payload: PromptReviewRequest):

    if payload.decision not in {"approved", "rejected"}:
        return err("INVALID_DECISION", "Decision must be either 'approved' or 'rejected'.")
    with get_session() as s:
        proposal = s.get(PromptProposal, proposal_id)
        if not proposal:
            return err("PROPOSAL_NOT_FOUND", "Prompt proposal does not exist.")
        proposal.decision = PromptDecision.approved if payload.decision == "approved" else PromptDecision.rejected
        s.add(PromptDecisionLog(proposal_id=proposal_id, decision=proposal.decision, reviewer_note=payload.reviewer_note))
    return {"proposal_id": proposal_id, "decision": payload.decision}


@app.post("/v1/evals/retry-failed")
def retry_failed_cases():

    with get_session() as s:
        latest = s.scalar(select(EvalRun).order_by(desc(EvalRun.created_at)))
        failed = latest.summary.get("failed_case_ids", []) if latest and latest.summary else []
    if not failed:
        return {"message": "No failed cases were found to rerun."}
    run_id = run_eval_and_store(case_ids=failed)
    return {"re_eval_run_id": run_id, "message": "Targeted re-eval executed for previously failed cases."}
