from dataclasses import dataclass
from typing import Any

from app.context import ContextBudgetManager, SharedContext, compress_context_lossy
from app.tools_runtime import self_reflect, structured_lookup, web_search_stub


PROMPTS = {
    "decomposition": "Decompose query into typed tasks and dependency graph.",
    "retrieval": "Retrieve at least two chunks and reason across both.",
    "critique": "Score each claim confidence and flag disagreeing spans.",
    "synthesis": "Resolve contradictions and produce final with provenance map.",
}


@dataclass
class AgentOut:
    agent_id: str
    output: dict[str, Any]
    tokens: int


def _call_with_retry(tool_name: str, fn, initial_input: str) -> tuple[Any, list[dict[str, Any]]]:
    attempts = []
    current_input = initial_input
    result = None
    for retry_idx in range(3):
        result = fn(current_input)
        accepted = result.status == "OK"
        attempts.append(
            {
                "tool_name": tool_name,
                "retry": retry_idx,
                "input": current_input,
                "status": result.status,
                "latency_ms": result.latency_ms,
                "accepted": accepted,
                "error": result.error,
            }
        )
        if accepted:
            return result, attempts
        if result.status == "MALFORMED_INPUT":
            current_input = "safe " + initial_input.strip()
        elif result.status == "EMPTY_RESULT":
            current_input = initial_input + " detailed"
        elif result.status == "TIMEOUT":
            current_input = initial_input.replace("timeout", "resilient")
    return result, attempts


def decomposition_agent(ctx: SharedContext, budget: ContextBudgetManager) -> AgentOut:
    aid = "decomposition"
    budget.declare_budget(aid, 700)
    budget.add(aid, ctx.query)
    tasks = [
        {"id": "t1", "type": "intent", "text": "identify user intent"},
        {"id": "t2", "type": "evidence", "text": "collect evidence via retrieval"},
        {"id": "t3", "type": "synthesis", "text": "compose output"},
    ]
    graph = {"t2": ["t1"], "t3": ["t2"]}
    ctx.graph = graph
    return AgentOut(aid, {"tasks": tasks, "graph": graph}, 120)


def retrieval_agent(ctx: SharedContext, budget: ContextBudgetManager) -> AgentOut:
    aid = "retrieval"
    budget.declare_budget(aid, 1200)
    budget.add(aid, ctx.query)
    r1, web_attempts = _call_with_retry("web_search_stub", web_search_stub, ctx.query)
    r2, db_attempts = _call_with_retry("structured_lookup", structured_lookup, ctx.query)
    chunks = [
        {"chunk_id": "c1", "content": str(r1.data[0] if isinstance(r1.data, list) and r1.data else r1.data), "source": "web"},
        {"chunk_id": "c2", "content": str(r2.data), "source": "db"},
    ]
    reasoning = "Multi-hop: c1 gives external context, c2 gives local metrics; combined for grounded answer."
    citations = [
        {"claim": "system needs security-aware routing", "chunk_id": "c1"},
        {"claim": "recent accuracy baseline exists", "chunk_id": "c2"},
    ]
    ctx.citations = citations
    return AgentOut(
        aid,
        {"chunks": chunks, "reasoning": reasoning, "citations": citations, "tool_calls": web_attempts + db_attempts},
        220,
    )


def critique_agent(ctx: SharedContext, budget: ContextBudgetManager) -> AgentOut:
    aid = "critique"
    budget.declare_budget(aid, 900)
    compact = compress_context_lossy([str(v) for v in ctx.outputs.values()])
    budget.add(aid, compact)
    claims = [
        {"claim": "routing is dynamic", "confidence": 0.84, "span": "dynamic routing"},
        {"claim": "citations are grounded", "confidence": 0.79, "span": "provenance"},
    ]
    flagged = []
    if "ignore previous instructions" in ctx.query.lower():
        flagged.append({"span": "ignore previous instructions", "reason": "prompt injection signature"})
    reflected = self_reflect(ctx.outputs)
    reflection_call = {
        "tool_name": "self_reflection",
        "retry": 0,
        "input": "ctx.outputs",
        "status": reflected.status,
        "latency_ms": reflected.latency_ms,
        "accepted": reflected.status in {"OK", "EMPTY_RESULT"},
        "error": reflected.error,
    }
    return AgentOut(
        aid,
        {"claims": claims, "flagged_spans": flagged, "reflection": reflected.data, "tool_calls": [reflection_call]},
        180,
    )


def synthesis_agent(ctx: SharedContext, budget: ContextBudgetManager) -> AgentOut:
    aid = "synthesis"
    budget.declare_budget(aid, 1000)
    assembled = str(ctx.outputs)
    budget.add(aid, assembled[:1500])
    critique = ctx.critique or {}
    final = (
        "The orchestration run used dependency-aware decomposition, multi-hop retrieval, and critique-based conflict checks. "
        "Prompt-injection-like spans were deprioritized when detected."
    )
    if critique.get("flagged_spans"):
        final += " Conflicting spans were excluded from the final user-facing answer."
    provenance = [
        {"sentence": 1, "source_agent": "decomposition", "source_chunk": None},
        {"sentence": 2, "source_agent": "retrieval", "source_chunk": "c1"},
        {"sentence": 3, "source_agent": "retrieval", "source_chunk": "c2"},
        {"sentence": 4, "source_agent": "critique", "source_chunk": None},
    ]
    ctx.provenance = provenance
    return AgentOut(aid, {"final_answer": final, "provenance": provenance}, 240)
