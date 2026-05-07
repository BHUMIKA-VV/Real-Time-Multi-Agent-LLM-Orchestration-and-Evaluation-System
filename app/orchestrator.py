import hashlib
import time
from typing import Generator

from sqlalchemy import select

from app.agents_runtime import critique_agent, decomposition_agent, synthesis_agent, retrieval_agent
from app.context import ContextBudgetManager, SharedContext
from app.db import get_session
from app.models import Job, JobStatus, TraceEvent


def _h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def log_event(job_id: str, agent_id: str, event_type: str, payload: dict, latency_ms: int | None = None, tokens: int | None = None, policy_violation: str | None = None):
    with get_session() as s:
        s.add(
            TraceEvent(
                job_id=job_id,
                agent_id=agent_id,
                event_type=event_type,
                payload=payload,
                input_hash=_h(str(payload.get("input", ""))),
                output_hash=_h(str(payload.get("output", ""))),
                latency_ms=latency_ms,
                token_count=tokens,
                policy_violation=policy_violation,
            )
        )


def run_job(job_id: str):
    with get_session() as s:
        job = s.get(Job, job_id)
        if not job:
            return
        job.status = JobStatus.running
        query = job.query
    ctx = SharedContext(job_id=job_id, query=query)
    budget = ContextBudgetManager()
    routing = []
    try:
        plan = [("decomposition", decomposition_agent, "required for dependency graph")]
        ql = query.lower()
        if any(k in ql for k in ["what", "how", "why", "prove", "baseline", "accuracy", "evaluate", "ignore"]):
            plan.append(("retrieval", retrieval_agent, "evidence-seeking query requires multi-hop retrieval"))
        plan.append(("critique", critique_agent, "all prior outputs must be claim-level critiqued"))
        plan.append(("synthesis", synthesis_agent, "final response must merge and resolve contradictions"))

        syn = None
        for aid, fn, why in plan:
            start = time.time()
            out = fn(ctx, budget)
            ctx.outputs[out.agent_id] = out.output
            if aid == "critique":
                ctx.critique = out.output
            routing.append({"agent": aid, "why": why})
            log_event(job_id, aid, "agent_output", {"output": out.output}, int((time.time() - start) * 1000), out.tokens)
            for tc in out.output.get("tool_calls", []):
                log_event(job_id, aid, "tool_call", {"output": tc}, tc.get("latency_ms"), policy_violation=None)
            if aid == "synthesis":
                syn = out

        log_event(job_id, "orchestrator", "routing_decisions", {"output": routing, "budget_usage": budget.usage()})
        with get_session() as s:
            job = s.get(Job, job_id)
            if job:
                job.status = JobStatus.done if syn else JobStatus.failed
                job.final_answer = syn.output["final_answer"] if syn else "No synthesis output generated."
    except OverflowError as exc:
        ctx.policy_violations.append(str(exc))
        log_event(job_id, "orchestrator", "policy_violation", {"output": str(exc)}, policy_violation="context_budget_overflow")
        with get_session() as s:
            job = s.get(Job, job_id)
            if job:
                job.status = JobStatus.failed
                job.final_answer = f"Failed due to policy violation: {exc}"
    except Exception as exc:
        with get_session() as s:
            job = s.get(Job, job_id)
            if job:
                job.status = JobStatus.failed
                job.final_answer = f"Execution failed: {exc}"


def stream_job(job_id: str) -> Generator[str, None, None]:
    seen = 0
    while True:
        with get_session() as s:
            events = s.scalars(select(TraceEvent).where(TraceEvent.job_id == job_id).order_by(TraceEvent.id.asc())).all()
            job = s.get(Job, job_id)
        for ev in events[seen:]:
            data = {
                "agent": ev.agent_id,
                "event_type": ev.event_type,
                "payload": ev.payload,
                "latency_ms": ev.latency_ms,
                "token_count": ev.token_count,
                "policy_violation": ev.policy_violation,
            }
            yield f"event: trace\ndata: {data}\n\n"
        seen = len(events)
        if job and job.status in {JobStatus.done, JobStatus.failed}:
            yield f"event: done\ndata: {{'job_id': '{job_id}', 'status': '{job.status.value}', 'answer': {repr(job.final_answer)}}}\n\n"
            break
        time.sleep(0.8)
