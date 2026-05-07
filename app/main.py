from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import desc, select

from app.db import get_session
from app.evals import run_eval_and_store
from app.models import Base, EvalRun, Job, JobStatus, PromptDecision, PromptDecisionLog, PromptProposal, TraceEvent
from app.orchestrator import stream_job
from app.schemas import PromptReviewRequest, QueryRequest

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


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
        events = s.scalars(select(TraceEvent).where(TraceEvent.job_id == job_id).order_by(TraceEvent.id.asc())).all()
    return {
        "job_id": job_id,
        "status": job.status.value,
        "final_answer": job.final_answer,
        "events": [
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
            for e in events
        ],
    }


@app.get("/v1/evals/latest-summary")
def latest_eval_summary():
    with get_session() as s:
        latest = s.scalar(select(EvalRun).order_by(desc(EvalRun.created_at)))
        if not latest:
            return err("EVAL_NOT_FOUND", "No eval run has been executed yet.", None, 404)
    return {"eval_run_id": latest.id, "created_at": latest.created_at.isoformat(), "summary": latest.summary}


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
    run_id = run_eval_and_store()
    return {"re_eval_run_id": run_id, "message": "Targeted re-eval executed (scaffold uses latest failed list heuristic)."}
