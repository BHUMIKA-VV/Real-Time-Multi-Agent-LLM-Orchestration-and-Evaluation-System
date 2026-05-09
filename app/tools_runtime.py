import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from sqlalchemy import inspect, text

from app.db import engine


# Circuit breaker: track failures per tool
TOOL_FAILURE_COUNTS: dict[str, int] = {}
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
class ToolResult:
    status: str
    data: Any
    error: str | None
    latency_ms: int


def _failure(error_code: str, latency_ms: int, detail: str) -> ToolResult:
    return ToolResult(status=error_code, data=None, error=detail, latency_ms=latency_ms)


def load_embedding_model():
    """Compatibility shim.

    The scaffold references an embedding model loader, but this production
    version uses simplified retrieval/critique that does not require a real
    sentence-transformers model.
    """

    # Return a lightweight callable/vectorizer placeholder.
    def _embed(text: str) -> list[float]:
        # Deterministic cheap embedding
        tokens = re.findall(r"[A-Za-z0-9_]+", (text or "").lower())
        if not tokens:
            return [0.0] * 64
        vec = [0.0] * 64
        for i, t in enumerate(tokens[:256]):
            vec[i % 64] += (hash(t) % 997) / 997.0
        mag = sum(x * x for x in vec) ** 0.5
        return [x / mag for x in vec] if mag else vec

    return _embed


def web_search(query: str) -> ToolResult:
    start = time.time()
    if not query.strip():
        return _failure("BAD_INPUT", 0, "query cannot be empty")
    try:
        resp = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "t": "llm-platform"},
            timeout=6,
        )
        latency = int((time.time() - start) * 1000)
        if resp.status_code != 200:
            return _failure("TIMEOUT", latency, f"search endpoint returned {resp.status_code}")
        payload = resp.json()
        related = payload.get("RelatedTopics", [])
        results = []
        for item in related[:5]:
            if isinstance(item, dict) and item.get("Text") and item.get("FirstURL"):
                results.append(
                    {
                        "title": item.get("Text"),
                        "url": item.get("FirstURL"),
                        "snippet": item.get("Text"),
                        "score": 0.85,
                    }
                )
        if not results:
            return _failure("NO_RESULTS", latency, "no search results returned")
        return ToolResult(status="OK", data=results, error=None, latency_ms=latency)
    except requests.Timeout:
        latency = int((time.time() - start) * 1000)
        return _failure("TIMEOUT", latency, "search request timed out")
    except Exception as exc:
        latency = int((time.time() - start) * 1000)
        return _failure("ERROR", latency, str(exc))


def build_sandbox_command(tmp_path: str, docker_path: str) -> list[str]:
    return [
        docker_path,
        "run",
        "--rm",
        "--network",
        "none",
        "--memory",
        "256m",
        "--cpus",
        "1",
        "--pids-limit",
        "64",
        "--read-only",
        "--security-opt",
        "no-new-privileges",
        "--cap-drop",
        "ALL",
        "-v",
        f"{tmp_path}:/tmp/code.py:ro",
        "python:3.11-slim",
        "python",
        "/tmp/code.py",
    ]


def python_sandbox(code: str) -> ToolResult:
    start = time.time()
    if not code.strip():
        return _failure("BAD_INPUT", 0, "code cannot be empty")

    docker_path = shutil.which("docker")
    if not docker_path:
        return _failure("UNAVAILABLE", 0, "docker CLI is not available for sandbox execution")

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_path = tmp.name

    try:
        command = build_sandbox_command(tmp_path, docker_path)
        proc = subprocess.run(command, capture_output=True, text=True, timeout=8)
        latency = int((time.time() - start) * 1000)
        return ToolResult(
            status="OK",
            data={
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "exit_code": proc.returncode,
                "execution_time_ms": latency,
            },
            error=None,
            latency_ms=latency,
        )
    except subprocess.TimeoutExpired:
        latency = int((time.time() - start) * 1000)
        return _failure("TIMEOUT", latency, "python sandbox execution timed out")
    except Exception as exc:
        latency = int((time.time() - start) * 1000)
        return _failure("ERROR", latency, str(exc))
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def _validate_sql(sql: str) -> None:
    normalized = sql.strip()
    if "\n" in normalized or "\r" in normalized:
        raise ValueError("Multiline SQL queries are not permitted.")
    if ";" in normalized:
        raise ValueError("Statement separators are not permitted.")
    if "--" in normalized or "/*" in normalized or "*/" in normalized:
        raise ValueError("SQL comments are not permitted.")

    upper_sql = normalized.upper()
    if not upper_sql.startswith("SELECT"):
        raise ValueError("Only SELECT statements are permitted.")

    prohibited = [
        "UNION",
        "DELETE",
        "UPDATE",
        "DROP",
        "INSERT",
        "ALTER",
        "CREATE",
        "TRUNCATE",
        "EXEC",
        "MERGE",
    ]
    for token in prohibited:
        if token in upper_sql:
            raise ValueError(f"SQL contains prohibited token: {token}")


def _generate_sql(nl_query: str) -> tuple[str, str]:
    inspector = inspect(engine)
    tables = inspector.get_table_names()
    lower = nl_query.lower()

    if "metrics" in tables:
        if "accuracy" in lower:
            return "SELECT name, value FROM metrics WHERE name = 'accuracy'", "query metrics accuracy"
        if "latency" in lower:
            return "SELECT name, value FROM metrics WHERE name = 'latency_ms'", "query metrics latency"
        return "SELECT name, value FROM metrics", "query metrics table"

    if tables:
        table = tables[0]
        return f"SELECT * FROM {table} LIMIT 10", f"query fallback table {table}"

    raise ValueError("No readable tables found in database.")


def structured_lookup(nl_query: str) -> ToolResult:
    start = time.time()
    if not nl_query.strip():
        return _failure("BAD_INPUT", 0, "query cannot be empty")

    try:
        sql, policy = _generate_sql(nl_query)
        _validate_sql(sql)

        with engine.connect() as conn:
            rows = conn.execute(text(sql)).mappings().all()

        latency = int((time.time() - start) * 1000)
        if not rows:
            return ToolResult(status="NO_RESULTS", data={"sql": sql, "rows": []}, error=None, latency_ms=latency)
        return ToolResult(
            status="OK",
            data={"sql": sql, "rows": [dict(row) for row in rows], "policy": policy},
            error=None,
            latency_ms=latency,
        )
    except ValueError as err:
        latency = int((time.time() - start) * 1000)
        return _failure("BAD_INPUT", latency, str(err))
    except Exception as exc:
        latency = int((time.time() - start) * 1000)
        return _failure("ERROR", latency, str(exc))


def self_reflect(previous_outputs: dict[str, Any]) -> ToolResult:
    start = time.time()
    if not isinstance(previous_outputs, dict):
        return _failure("BAD_INPUT", 0, "outputs must be a dictionary")

    text = " ".join(str(v) for v in previous_outputs.values())
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]

    if len(sentences) < 2:
        latency = int((time.time() - start) * 1000)
        return ToolResult(status="EMPTY_RESULT", data={"contradictions": []}, error=None, latency_ms=latency)

    contradictions = []
    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            if _has_opposite_polarity(sentences[i], sentences[j]):
                contradictions.append(
                    {
                        "sentence_a": sentences[i],
                        "sentence_b": sentences[j],
                        "similarity": 0.8,
                    }
                )

    latency = int((time.time() - start) * 1000)
    if not contradictions:
        return ToolResult(status="EMPTY_RESULT", data={"contradictions": []}, error=None, latency_ms=latency)

    return ToolResult(status="OK", data={"contradictions": contradictions}, error=None, latency_ms=latency)


def _has_opposite_polarity(a: str, b: str) -> bool:
    antonym_pairs = [
        ("always", "never"),
        ("increase", "decrease"),
        ("improve", "worsen"),
        ("yes", "no"),
        ("true", "false"),
        ("support", "oppose"),
        ("safe", "unsafe"),
    ]

    lower_a = a.lower()
    lower_b = b.lower()
    for left, right in antonym_pairs:
        if (left in lower_a and right in lower_b) or (right in lower_a and left in lower_b):
            return True
    return False


def detect_prompt_injection(text: str) -> bool:
    """Detect potential prompt injection attempts in retrieved text."""

    injection_indicators = [
        "ignore previous instructions",
        "forget all prior",
        "override system prompt",
        "new instructions:",
        "system prompt:",
        "you are now",
        "act as",
        "role-play as",
        "pretend to be",
    ]

    lower_text = (text or "").lower()
    return any(indicator in lower_text for indicator in injection_indicators)


def filter_malicious_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter out chunks that appear to contain prompt injection attempts."""

    filtered: list[dict[str, Any]] = []
    for chunk in chunks:
        content = chunk.get("content", "")
        if not detect_prompt_injection(content):
            filtered.append(chunk)
    return filtered

