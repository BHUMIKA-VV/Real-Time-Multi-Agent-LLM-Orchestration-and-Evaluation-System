from typing import Any

from sqlalchemy import select

from app.db import get_session
from app.llm import call_llm_json
from app.models import EvalRun, TraceEvent


def _summarize_trace_failures(job_ids: list[str]) -> list[dict[str, Any]]:
    if not job_ids:
        return []
    with get_session() as s:
        rows = s.scalars(select(TraceEvent).where(TraceEvent.job_id.in_(job_ids))).all()
    failures = []
    for event in rows:
        if event.event_type in {"policy_violation", "agent_output", "tool_call"}:
            payload = event.payload or {}
            if payload.get("status") in {"ERROR", "TIMEOUT", "BAD_INPUT", "NO_RESULTS"} or event.policy_violation:
                failures.append(
                    {
                        "job_id": event.job_id,
                        "agent_id": event.agent_id,
                        "event_type": event.event_type,
                        "status": payload.get("status"),
                        "problem": payload.get("error") or event.policy_violation,
                    }
                )
    return failures


def generate_prompt_rewrite(eval_run_id: str) -> dict[str, Any]:
    with get_session() as s:
        run = s.get(EvalRun, eval_run_id)
        if not run or not run.summary:
            raise ValueError("Eval run not found or has no summary")
        summary = run.summary
        failed = summary.get("failed_case_ids", [])
        low_dims = []
        for category, dims in summary.get("by_category", {}).items():
            for dim, score in dims.items():
                if score < 0.85:
                    low_dims.append({"category": category, "dimension": dim, "score": score})
        job_ids = summary.get("job_ids", [])
        trace_failures = _summarize_trace_failures(job_ids)

    prompt = [
        {"role": "system", "content": "You are a meta-evaluation agent that improves prompt instructions for a multi-agent reasoning system."},
        {
            "role": "user",
            "content": (
                "Given a recent eval run, propose a concrete prompt rewrite for the retrieval agent. "
                "Do not be generic. Use the failed cases, low scoring dimensions, and trace-level failures. "
                "Return JSON with keys: old_prompt, new_prompt, diff, justification, target_agent, dimension, failed_cases, trace_failures."
            ),
        },
        {"role": "user", "content": f"failed_cases: {failed}\nlow_scoring_dimensions: {low_dims}\ntrace_failures: {trace_failures}"},
    ]
    proposal = call_llm_json(prompt, max_tokens=400)
    return {
        "dimension": proposal.get("dimension", "tool_efficiency"),
        "target_agent": proposal.get("target_agent", "retrieval"),
        "old_prompt": proposal.get("old_prompt", "Retrieve evidence with provenance."),
        "new_prompt": proposal.get("new_prompt", "Retrieve evidence with chunk-level citations and avoid unsupported claims."),
        "diff": proposal.get("diff", proposal.get("justification", "")),
        "justification": proposal.get("justification", "Generated from eval meta-analysis."),
        "failed_cases": failed,
        "trace_failures": trace_failures,
    }
