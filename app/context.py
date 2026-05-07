from dataclasses import dataclass, field
from typing import Any

import tiktoken


def estimate_tokens(text: str) -> int:
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


@dataclass
class SharedContext:
    job_id: str
    query: str
    graph: dict[str, list[str]] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    critique: dict[str, Any] = field(default_factory=dict)
    provenance: list[dict[str, Any]] = field(default_factory=list)
    policy_violations: list[str] = field(default_factory=list)


class ContextBudgetManager:
    def __init__(self):
        self._usage: dict[str, int] = {}
        self._limits: dict[str, int] = {}

    def declare_budget(self, agent_id: str, max_tokens: int):
        self._limits[agent_id] = max_tokens
        self._usage.setdefault(agent_id, 0)

    def remaining(self, agent_id: str) -> int:
        return self._limits.get(agent_id, 0) - self._usage.get(agent_id, 0)

    def add(self, agent_id: str, text: str):
        self._usage[agent_id] = self._usage.get(agent_id, 0) + estimate_tokens(text)
        if self._usage[agent_id] > self._limits.get(agent_id, 0):
            raise OverflowError(f"{agent_id} exceeded context budget")

    def usage(self) -> dict[str, dict[str, int]]:
        return {
            k: {"used": self._usage.get(k, 0), "limit": self._limits.get(k, 0), "remaining": self.remaining(k)}
            for k in self._limits
        }


def compress_context_lossy(messages: list[str]) -> str:
    if not messages:
        return ""
    return " | ".join(m[:120] for m in messages[-5:])
