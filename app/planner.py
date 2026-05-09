import json
import os
from typing import Any

from app.context import SharedContext
from app.llm import call_llm_json


def _fallback_plan(query: str) -> dict[str, Any]:
    lower = query.lower()
    evidence_triggers = [
        "what",
        "why",
        "how",
        "prove",
        "define",
        "compare",
        "explain",
        "justify",
        "support",
        "accuracy",
        "benefit",
        "tradeoff",
    ]
    retrieval_needed = any(word in lower for word in evidence_triggers) or len(query.split()) >= 6
    agents: list[dict[str, Any]] = [
        {
            "name": "decomposition",
            "reason": "Decompose the user request into a structured task plan.",
            "estimated_tokens": 180,
            "estimated_cost": 0.002,
            "risk_level": "low",
            "priority": 1,
        }
    ]
    if retrieval_needed:
        agents.append(
            {
                "name": "retrieval",
                "reason": "Evidence lookup is useful for this query.",
                "depends_on": ["decomposition"],
                "estimated_tokens": 450,
                "estimated_cost": 0.006,
                "risk_level": "medium",
                "priority": 2,
            }
        )
    agents.append(
        {
            "name": "critique",
            "reason": "Critique the plan, evidence, and synthesis for correctness.",
            "depends_on": ["retrieval" if retrieval_needed else "decomposition"],
            "estimated_tokens": 360,
            "estimated_cost": 0.004,
            "risk_level": "low",
            "priority": 3,
        }
    )
    agents.append(
        {
            "name": "synthesis",
            "reason": "Generate the final response with contradiction resolution and provenance.",
            "depends_on": ["critique"],
            "estimated_tokens": 520,
            "estimated_cost": 0.007,
            "risk_level": "medium",
            "priority": 4,
        }
    )
    graph = {item["name"]: item.get("depends_on", []) for item in agents if item["name"] != "decomposition"}
    return {
        "agents": agents,
        "graph": graph,
        "metadata": {
            "retrieval_needed": retrieval_needed,
            "planner_version": "1.0",
            "query_length": len(query.split()),
            "plan_source": "fallback",
        },
    }


def plan_query(ctx: SharedContext) -> dict[str, Any]:
    query = ctx.query.strip()
    prompt = [
        {
            "role": "system",
            "content": "You are a runtime planner that decides which agents should run for a multi-agent LLM orchestration system.",
        },
        {
            "role": "user",
            "content": (
                "Analyze the user query and return a JSON object with 'agents' and 'graph'. "
                "Each agent should include name, reason, estimated_tokens, estimated_cost, and risk_level. "
                "The graph should describe dependencies between agents. Use only the agent names: decomposition, retrieval, critique, synthesis."
            ),
        },
        {"role": "user", "content": f"query: {query}"},
    ]
    try:
        result = call_llm_json(prompt, max_tokens=400)
        agents = result.get("agents")
        graph = result.get("graph")
        if not isinstance(agents, list) or not isinstance(graph, dict):
            raise ValueError("Planner returned invalid structure")
        return {
            "agents": agents,
            "graph": graph,
            "metadata": {"planner_version": "1.0", "query_length": len(query.split()), "plan_source": "llm"},
        }
    except Exception:
        return _fallback_plan(query)
