from dataclasses import dataclass
from typing import Any

import json
import re
from app.context import ContextBudgetManager, SharedContext, compress_context_lossy
from app.llm import call_llm_json
from app.retriever import multi_hop_retrieve
from app.tools_runtime import load_embedding_model, self_reflect, structured_lookup, web_search, filter_malicious_chunks, ToolResult

# Circuit breaker: track failures per tool
TOOL_FAILURE_COUNTS = {}
FAILURE_THRESHOLD = 5  # After 5 failures, disable tool temporarily

# Simple similarity function (replacement for sentence_transformers.util)
def simple_similarity(a: list[float], b: list[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0

    dot_product = sum(x * y for x, y in zip(a, b))
    magnitude_a = sum(x**2 for x in a) ** 0.5
    magnitude_b = sum(y**2 for y in b) ** 0.5

    if magnitude_a * magnitude_b > 0:
        return dot_product / (magnitude_a * magnitude_b)
    return 0.0



@dataclass
class AgentOut:
    agent_id: str
    output: dict[str, Any]
    tokens: int


def _call_with_retry(tool_name: str, fn, initial_input: str) -> tuple[Any, list[dict[str, Any]]]:
    if TOOL_FAILURE_COUNTS.get(tool_name, 0) >= FAILURE_THRESHOLD:
        # Circuit breaker: tool disabled
        return ToolResult(status="UNAVAILABLE", data=None, error=f"Tool {tool_name} temporarily disabled due to repeated failures", latency_ms=0), []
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
            # Reset failure count on success
            TOOL_FAILURE_COUNTS[tool_name] = 0
            return result, attempts
        # Increment failure count
        TOOL_FAILURE_COUNTS[tool_name] = TOOL_FAILURE_COUNTS.get(tool_name, 0) + 1
        if result.status == "BAD_INPUT":
            current_input = "please clarify: " + initial_input.strip()
        elif result.status == "NO_RESULTS":
            current_input = initial_input + " with more specific context"
        elif result.status == "TIMEOUT":
            current_input = initial_input.replace("timeout", "stable")
    return result, attempts


def decomposition_agent(ctx: SharedContext, budget: ContextBudgetManager) -> AgentOut:
    aid = "decomposition"
    budget.declare_budget(aid, 900)
    budget.add(aid, ctx.query)
    prompt = [
        {
            "role": "system",
            "content": (
                "You are a decomposition planner. Read the user query and split it into an ordered list of typed tasks. "
                "Each task must include id, type, objective, and depends_on. Use only task types such as retrieval, analysis, critique, synthesis, and planning. "
                "Return valid JSON with a top-level tasks array."
            ),
        },
        {"role": "user", "content": f"Query: {ctx.query}"},
    ]
    task_output: dict[str, Any] = {}
    try:
        task_output = call_llm_json(prompt, max_tokens=400)
    except Exception:
        query_text = ctx.query.lower()
        tasks = [
            {
                "id": "t1",
                "type": "retrieval" if any(keyword in query_text for keyword in ["why", "how", "what", "compare", "support", "evidence"]) else "analysis",
                "objective": "Collect supporting evidence and relevant context for the query.",
                "depends_on": [],
            },
            {
                "id": "t2",
                "type": "critique",
                "objective": "Evaluate retrieved evidence against the query requirements.",
                "depends_on": ["t1"],
            },
            {
                "id": "t3",
                "type": "synthesis",
                "objective": "Compose a coherent, grounded response with provenance.",
                "depends_on": ["t2"],
            },
        ]
        task_output = {"tasks": tasks}
    tasks = task_output.get("tasks", []) if isinstance(task_output, dict) else []
    if not tasks:
        tasks = [
            {
                "id": "t1",
                "type": "analysis",
                "objective": "Understand the request and determine the best evidence strategy.",
                "depends_on": [],
            }
        ]
    graph = {task["id"]: task.get("depends_on", []) for task in tasks}
    ctx.graph = graph
    return AgentOut(aid, {"tasks": tasks, "graph": graph, "query_length": len(ctx.query.split())}, 130)


def retrieval_agent(ctx: SharedContext, budget: ContextBudgetManager) -> AgentOut:
    aid = "retrieval"
    budget.declare_budget(aid, 1400)
    budget.add(aid, ctx.query)
    retrieval_output = multi_hop_retrieve(ctx.query)
    web_result, web_attempts = _call_with_retry("web_search", web_search, ctx.query)
    db_result, db_attempts = _call_with_retry("structured_lookup", structured_lookup, ctx.query)
    chunks: list[dict[str, Any]] = []
    chunks.extend(retrieval_output.get("chunks", []))
    if web_result and web_result.status == "OK":
        for idx, item in enumerate(web_result.data):
            chunks.append({
                "chunk_id": f"web-{idx}",
                "content": item.get("snippet", item.get("title", "")),
                "metadata": {"url": item.get("url")},
                "source": "web",
            })
    if db_result and db_result.status == "OK":
        rows = db_result.data.get("rows", [])
        if rows:
            chunks.append({
                "chunk_id": "db-1",
                "content": str(rows),
                "metadata": {"sql": db_result.data.get("sql")},
                "source": "db",
            })
    seen = set()
    unique_chunks = []
    for chunk in chunks:
        if chunk["chunk_id"] in seen:
            continue
        seen.add(chunk["chunk_id"])
        unique_chunks.append(chunk)
    # Filter out potentially malicious chunks
    unique_chunks = filter_malicious_chunks(unique_chunks)
    ctx.retrieved_chunks = unique_chunks
    ctx.retrieval_trace = retrieval_output.get("hops", [])
    ctx.tool_results.extend(web_attempts + db_attempts)
    citations = [
        {"claim": f"support from {chunk['chunk_id']}", "chunk_id": chunk["chunk_id"]}
        for chunk in unique_chunks[:4]
    ]
    reasoning = (
        "Performed multi-hop retrieval over the local corpus, extracted derived entities, and merged evidence from retrieval, web search, and structured lookup. "
        "The trace preserves the first- and second-hop queries and candidate chunks for provenance."
    )
    return AgentOut(
        aid,
        {
            "chunks": unique_chunks,
            "trace": ctx.retrieval_trace,
            "reasoning": reasoning,
            "citations": citations,
            "tool_calls": web_attempts + db_attempts,
        },
        260,
    )


def _extract_claims(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    claims = []
    for chunk in chunks[:4]:
        sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", chunk["content"]) if sentence.strip()]
        if not sentences:
            continue
        claim_text = sentences[0]
        claims.append(
            {
                "text": claim_text,
                "source_chunks": [chunk["chunk_id"]],
                "confidence": 0.5,
                "issues": [],
            }
        )
    if not claims:
        claims.append(
            {
                "text": "No strong claims could be extracted from retrieved evidence.",
                "source_chunks": [],
                "confidence": 0.3,
                "issues": ["insufficient evidence"],
            }
        )
    return claims


def _default_critique_issues(ctx: SharedContext, retrieval_output: dict[str, Any], synthesis_output: dict[str, Any], tool_records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], Any]:
    issues: list[dict[str, Any]] = []
    if not retrieval_output.get("chunks") and any(keyword in ctx.query.lower() for keyword in ["why", "how", "support", "prove", "evidence"]):
        issues.append({
            "source_agent": "retrieval",
            "span": "no evidence retrieved",
            "problem": "Query requires evidence but retrieval returned no chunks.",
            "confidence": 0.92,
        })
    if synthesis_output and not synthesis_output.get("provenance"):
        issues.append({
            "source_agent": "synthesis",
            "span": "missing provenance",
            "problem": "Final answer is not backed by cited sources.",
            "confidence": 0.75,
        })
    for tool in tool_records:
        if tool.get("status") not in {"OK", "EMPTY_RESULT"}:
            issues.append({
                "source_agent": tool.get("tool_name", "tool"),
                "span": str(tool.get("input", ""))[:120],
                "problem": f"Tool failure: {tool.get('status')}",
                "confidence": 0.85,
            })
    reflected = self_reflect({
        "query": ctx.query,
        "decomposition": ctx.outputs.get("decomposition", {}),
        "retrieval": retrieval_output,
        "synthesis": synthesis_output,
        "tools": tool_records,
    })
    if reflected.status == "OK" and reflected.data.get("contradictions"):
        for contradiction in reflected.data["contradictions"]:
            issues.append(
                {
                    "source_agent": "self_reflection",
                    "span": contradiction["sentence_a"],
                    "problem": "Contradiction detected with another output.",
                    "confidence": 0.88,
                }
            )
    return issues, reflected


def critique_agent(ctx: SharedContext, budget: ContextBudgetManager) -> AgentOut:
    aid = "critique"
    budget.declare_budget(aid, 1000)
    compact = compress_context_lossy([str(v) for v in ctx.outputs.values()])
    budget.add(aid, compact)
    retrieval_output = ctx.outputs.get("retrieval", {})
    decomposition_output = ctx.outputs.get("decomposition", {})
    synthesis_output = ctx.outputs.get("synthesis", {})
    tool_records = ctx.tool_results or []
    payload = {
        "query": ctx.query,
        "decomposition": decomposition_output,
        "retrieval": retrieval_output,
        "synthesis": synthesis_output,
        "tools": tool_records,
    }
    prompt = [
        {
            "role": "system",
            "content": (
                "You are a critique agent for a multi-agent reasoning system. Review the decomposition plan, retrieval evidence, synthesis output, and tool signals. "
                "Return JSON with an issues list. Each issue must include source_agent, span, problem, and confidence. "
                "Highlight unsupported claims, missing provenance, contradiction pairs, hallucinated summaries, and tool failures."
            ),
        },
        {"role": "user", "content": f"Here are the chain outputs: {json.dumps(payload, default=str)}"},
    ]
    issues = []
    reflected = None
    try:
        review = call_llm_json(prompt, max_tokens=450)
        issues = review.get("issues", []) if isinstance(review, dict) else []
        reflected = self_reflect(payload)
    except Exception:
        issues, reflected = _default_critique_issues(ctx, retrieval_output, synthesis_output, tool_records)
    if reflected is None:
        reflected = self_reflect(payload)
    ctx.critique = {"issues": issues, "reflection": reflected.data}
    return AgentOut(
        aid,
        {
            "issues": issues,
            "reflection": reflected.data,
            "tool_calls": [
                {
                    "tool_name": "self_reflection",
                    "retry": 0,
                    "input": "chain outputs",
                    "status": reflected.status,
                    "latency_ms": reflected.latency_ms,
                    "accepted": reflected.status in {"OK", "EMPTY_RESULT"},
                    "error": reflected.error,
                }
            ],
        },
        210,
    )


def _build_synthesis_fallback(chunks: list[dict[str, Any]], critique_output: dict[str, Any]) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    sentences = []
    for chunk in chunks:
        for segment in re.split(r"(?<=[.!?])\s+", chunk["content"]):
            text = segment.strip()
            if text:
                sentences.append({"text": text, "chunk_id": chunk["chunk_id"]})
    unique: dict[str, dict[str, Any]] = {}
    for sentence in sentences:
        normalized = sentence["text"].lower()
        if normalized not in unique:
            unique[normalized] = sentence
    selected = list(unique.values())[:5]
    final_answer = " ".join([item["text"] for item in selected])
    if critique_output and critique_output.get("issues"):
        final_answer += " Although some outputs were flagged for low support, the answer retains the best evidence available."
    provenance = [{"sentence": idx + 1, "text": item["text"], "source_chunks": [item["chunk_id"]]} for idx, item in enumerate(selected)]
    sentence_provenance = [{"sentence": item["text"], "source_agents": ["retrieval"], "source_chunks": [item["chunk_id"]]} for item in selected]
    return final_answer, provenance, sentence_provenance


def synthesis_agent(ctx: SharedContext, budget: ContextBudgetManager) -> AgentOut:
    aid = "synthesis"
    budget.declare_budget(aid, 1200)
    chunks = ctx.retrieved_chunks or []
    if not chunks:
        budget.add(aid, ctx.query)
        return AgentOut(aid, {"final_answer": "No evidence could be retrieved.", "provenance": [], "sentence_provenance": []}, 80)
    decomposition_output = ctx.outputs.get("decomposition", {})
    critique_output = ctx.outputs.get("critique", {})
    retrieval_trace = getattr(ctx, "retrieval_trace", [])
    tool_records = ctx.tool_results or []
    prompt = [
        {
            "role": "system",
            "content": (
                "You are a synthesis agent. Produce a coherent final answer that chooses the best-supported claims, resolves contradictions, and cites provenance. "
                "Use retrieval trace, critique findings, and tool signal quality to avoid unsupported assertions. "
                "Return JSON with final_answer, provenance, and sentence_provenance."
            ),
        },
        {"role": "user", "content": f"query: {ctx.query}"},
        {"role": "user", "content": f"decomposition: {json.dumps(decomposition_output, default=str)}"},
        {"role": "user", "content": f"retrieval_trace: {json.dumps(retrieval_trace, default=str)}"},
        {"role": "user", "content": f"retrieval_chunks: {json.dumps(chunks, default=str)}"},
        {"role": "user", "content": f"critique_issues: {json.dumps(critique_output, default=str)}"},
        {"role": "user", "content": f"tool_outputs: {json.dumps(tool_records, default=str)}"},
    ]
    provenance = []
    sentence_provenance = []
    final_answer = ""
    try:
        synthesis_out = call_llm_json(prompt, max_tokens=600)
        final_answer = synthesis_out.get("final_answer", "")
        provenance = synthesis_out.get("provenance", []) or []
        sentence_provenance = synthesis_out.get("sentence_provenance", []) or []
    except Exception:
        final_answer, provenance, sentence_provenance = _build_synthesis_fallback(chunks, critique_output)
    ctx.provenance = provenance
    return AgentOut(aid, {"final_answer": final_answer, "provenance": provenance, "sentence_provenance": sentence_provenance}, 260)
