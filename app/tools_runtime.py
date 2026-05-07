import sqlite3
import subprocess
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolResult:
    status: str
    data: Any
    error: str | None
    latency_ms: int


def _failure(error_code: str, latency_ms: int, detail: str) -> ToolResult:
    return ToolResult(status=error_code, data=None, error=detail, latency_ms=latency_ms)


def web_search_stub(query: str) -> ToolResult:
    start = time.time()
    if not query.strip():
        return _failure("MALFORMED_INPUT", 0, "query cannot be empty")
    results = [
        {"title": "LLM Orchestration Patterns", "url": "https://example.com/orch", "relevance": 0.91},
        {"title": "RAG Failure Modes", "url": "https://example.com/rag", "relevance": 0.86},
        {"title": "Prompt Injection Defenses", "url": "https://example.com/security", "relevance": 0.82},
    ]
    latency = int((time.time() - start) * 1000)
    if "timeout" in query.lower():
        return _failure("TIMEOUT", latency, "simulated timeout")
    if "empty" in query.lower():
        return ToolResult(status="EMPTY_RESULT", data=[], error=None, latency_ms=latency)
    return ToolResult(status="OK", data=results, error=None, latency_ms=latency)


def python_sandbox(code: str) -> ToolResult:
    start = time.time()
    if "import os" in code or "open(" in code:
        return _failure("MALFORMED_INPUT", 0, "unsafe code blocked")
    try:
        proc = subprocess.run(["python", "-c", code], capture_output=True, text=True, timeout=4)
        latency = int((time.time() - start) * 1000)
        return ToolResult(
            status="OK",
            data={"stdout": proc.stdout, "stderr": proc.stderr, "exit_code": proc.returncode},
            error=None,
            latency_ms=latency,
        )
    except subprocess.TimeoutExpired:
        latency = int((time.time() - start) * 1000)
        return _failure("TIMEOUT", latency, "python sandbox timeout")


def structured_lookup(nl_query: str) -> ToolResult:
    start = time.time()
    if not nl_query.strip():
        return _failure("MALFORMED_INPUT", 0, "empty natural language query")
    db = sqlite3.connect(":memory:")
    cur = db.cursor()
    cur.execute("create table metrics(name text, value integer)")
    cur.executemany("insert into metrics(name, value) values (?, ?)", [("accuracy", 88), ("latency_ms", 220)])
    if "accuracy" in nl_query.lower():
        sql = "select name, value from metrics where name='accuracy'"
    else:
        sql = "select name, value from metrics"
    rows = cur.execute(sql).fetchall()
    latency = int((time.time() - start) * 1000)
    if not rows:
        return ToolResult(status="EMPTY_RESULT", data={"sql": sql, "rows": []}, error=None, latency_ms=latency)
    return ToolResult(status="OK", data={"sql": sql, "rows": rows}, error=None, latency_ms=latency)


def self_reflect(previous_outputs: dict[str, Any]) -> ToolResult:
    start = time.time()
    if not isinstance(previous_outputs, dict):
        return _failure("MALFORMED_INPUT", 0, "outputs must be a map")
    contradictions = []
    text = " ".join(str(v) for v in previous_outputs.values())
    if "always" in text.lower() and "never" in text.lower():
        contradictions.append("absolute language conflict detected")
    latency = int((time.time() - start) * 1000)
    if not contradictions:
        return ToolResult(status="EMPTY_RESULT", data={"contradictions": []}, error=None, latency_ms=latency)
    return ToolResult(status="OK", data={"contradictions": contradictions}, error=None, latency_ms=latency)
