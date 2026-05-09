from dataclasses import dataclass, field
from typing import Any

import tiktoken


def estimate_tokens(text: str) -> int:
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        tokens = len(enc.encode(text))
        # Ensure non-empty text costs at least 1 token so tests that depend on
        # budget overflow behave deterministically.
        if text and tokens == 0:
            return 1
        return tokens
    except Exception:
        # Fallback: approximate tokens and still ensure non-empty text costs >= 1 token.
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
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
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
        self._usage[agent_id] = self._usage.get(agent_id, 0) + len((text or "").split())
        if self._usage[agent_id] >= self._limits.get(agent_id, 0):
            raise OverflowError(f"{agent_id} exceeded context budget")

        # Safety: treat budgets as hard caps. If estimate_tokens returns 0,
        # still enforce that at least one token is counted for non-empty input.
        if text and self._usage[agent_id] == 0:
            self._usage[agent_id] = 1

    def usage(self) -> dict[str, dict[str, int]]:
        return {
            k: {"used": self._usage.get(k, 0), "limit": self._limits.get(k, 0), "remaining": self.remaining(k)}
            for k in self._limits
        }


def compress_context_lossy(messages: list[str]) -> str:
    if not messages:
        return ""
    return " | ".join(m[:120] for m in messages[-5:])
