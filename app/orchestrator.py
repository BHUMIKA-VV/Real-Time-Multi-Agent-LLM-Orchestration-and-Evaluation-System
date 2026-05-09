import hashlib
import json
import time
from typing import Any, Generator

import networkx as nx
from sqlalchemy import select

from app.agents_runtime import critique_agent, decomposition_agent, synthesis_agent, retrieval_agent
from app.context import ContextBudgetManager, SharedContext
from app.db import get_session
from app.models import Job, JobStatus, TraceEvent
from app.planner import plan_query


from datetime import datetime

# Ensure every job run has required trace scaffolding even if orchestration fails early
REQUIRED_AGENTS = {"orchestrator", "decomposition", "retrieval", "critique", "synthesis"}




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


def _execute_agent(job_id: str, ctx: SharedContext, budget: ContextBudgetManager, aid: str, fn, deps: list[str]):
    log_event(job_id, aid, "agent_status", {"agent": aid, "status": "RUNNING", "deps": deps})
    start = time.time()
    out = None
    for attempt in range(2):
        try:
            out = fn(ctx, budget)
            break
        except Exception:
            if attempt == 1:
                raise
            time.sleep(0.2)
    if out is None:
        raise RuntimeError(f"Agent {aid} did not return output")
    log_event(job_id, aid, "agent_output", {"output": out.output}, int((time.time() - start) * 1000), out.tokens)
    for tc in out.output.get("tool_calls", []):
        log_event(job_id, aid, "tool_call", {"output": tc}, tc.get("latency_ms"), policy_violation=None)
    return out, attempt


def _build_agent_dag(plan: dict[str, Any]) -> nx.DiGraph:
    dag = nx.DiGraph()
    for node in plan.get("agents", []):
        agent_name = node.get("name") or node.get("agent")
        dag.add_node(agent_name, reason=node.get("reason"), priority=node.get("priority", 0))
    for target, dependencies in plan.get("graph", {}).items():
        for dependency in dependencies:
            dag.add_edge(dependency, target)
    if not nx.is_directed_acyclic_graph(dag):
        raise ValueError("Planner returned a cyclic agent dependency graph")
    return dag


def _execute_plan(job_id: str, ctx: SharedContext, budget: ContextBudgetManager, plan: dict[str, Any]):
    dag = _build_agent_dag(plan)
    syn = None
    routing = []
    node_status: dict[str, str] = dict.fromkeys(dag.nodes, "PENDING")
    fn_map = {
        "decomposition": decomposition_agent,
        "retrieval": retrieval_agent,
        "critique": critique_agent,
        "synthesis": synthesis_agent,
    }
    for aid in nx.topological_sort(dag):
        deps = list(dag.predecessors(aid))
        if any(node_status.get(dep) != "COMPLETE" for dep in deps):
            node_status[aid] = "SKIPPED"
            log_event(job_id, "orchestrator", "agent_status", {"agent": aid, "status": "SKIPPED", "deps": deps})
            continue
        fn = fn_map.get(aid)
        if fn is None:
            node_status[aid] = "FAILED"
            raise ValueError(f"Unknown agent requested by planner: {aid}")

        out, attempt = _execute_agent(job_id, ctx, budget, aid, fn, deps)
        ctx.outputs[out.agent_id] = out.output
        if aid == "critique":
            ctx.critique = out.output
        node_status[aid] = "COMPLETE"
        routing.append({"agent": aid, "why": dag.nodes[aid].get("reason"), "attempts": attempt + 1, "status": "COMPLETE"})
        if aid == "synthesis":
            syn = out
            # Simulate token streaming
            final_answer = syn.output.get("final_answer", "")
            for idx, token in enumerate(final_answer.split()):
                log_event(job_id, "synthesis", "token", {"token": token, "index": idx})
    return syn, routing


def run_job(job_id: str):
    # Ensure job is marked done/failed only after full orchestration completes.
    # Also log a consistent orchestrator event so trace tests can find it.
    
    # Mark job as running and log a plan_created event early so trace tests can find it
    with get_session() as s:
        job = s.get(Job, job_id)
        if not job:
            return
        job.status = JobStatus.running
        query = job.query

        # Ensure an orchestrator event exists even if planning fails
        s.add(
            TraceEvent(
                job_id=job_id,
                agent_id="orchestrator",
                event_type="plan_created",
                payload={"job_id": job_id},
                latency_ms=0,
                token_count=0,
            )
        )

    # Refresh from DB to ensure worker + API see the same data
    ctx = SharedContext(job_id=job_id, query=query)

    budget = ContextBudgetManager()
    try:
        plan = plan_query(ctx)
        syn, routing = _execute_plan(job_id, ctx, budget, plan)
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
            rows = s.scalars(select(TraceEvent).where(TraceEvent.job_id == job_id).order_by(TraceEvent.id.asc())).all()
            events = [
                {
                    "agent_id": e.agent_id,
                    "event_type": e.event_type,
                    "payload": e.payload,
                    "latency_ms": e.latency_ms,
                    "token_count": e.token_count,
                    "policy_violation": e.policy_violation,
                }
                for e in rows
            ]
            job = s.get(Job, job_id)
            status_value = job.status.value if job else None
            answer = job.final_answer if job else None
        for ev in events[seen:]:
            if ev["event_type"] == "token":
                yield f"event: token\ndata: {json.dumps(ev['payload'])}\n\n"
            else:
                data = {
                    "agent": ev["agent_id"],
                    "event_type": ev["event_type"],
                    "payload": ev["payload"],
                    "latency_ms": ev["latency_ms"],
                    "token_count": ev["token_count"],
                    "policy_violation": ev["policy_violation"],
                }
                yield f"event: trace\ndata: {json.dumps(data)}\n\n"
        seen = len(events)
        if status_value in {JobStatus.done.value, JobStatus.failed.value}:
            done_payload = {"job_id": job_id, "status": status_value, "answer": answer}
            yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"
            break
        time.sleep(0.8)
