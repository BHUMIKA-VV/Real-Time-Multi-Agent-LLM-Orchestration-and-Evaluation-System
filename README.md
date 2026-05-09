# Real-Time Multi-Agent LLM Orchestration and Evaluation System

[![CI](https://github.com/yourusername/yourrepo/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/yourrepo/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/docker-supported-blue.svg)](https://www.docker.com/)

Production-oriented take-home scaffold implementing dynamic multi-agent orchestration, explicit tool failure handling, context budgeting, evaluation, prompt rewrite governance, SSE streaming, and end-to-end observability.

## Stack
- Python + FastAPI
- PostgreSQL + SQLAlchemy
- Docker Compose (API, worker, DB, log query interface)
- LangChain-compatible architecture patterns (agent/tool abstractions kept framework-agnostic)

## Quick Start (5 Minutes)

### 1. Setup
```bash
cp .env.example .env
docker compose up --build
```

Wait for all 4 containers to show as **healthy**.

### 2. Health Check
```bash
curl http://localhost:8000/health
# Expected: {"status":"ok"}
```

### 3. Run Tests
```bash
# Full validation suite (includes evaluations)
python test_runner.py

# Or quick mode (skips slow tests)
python test_runner.py --quick
```

### 4. Live Demo
```bash
python demo_flow.py
```

This shows:
- Real-time SSE streaming
- Dynamic agent orchestration
- Tool execution with retry logic
- Execution trace with observability
- Adversarial prompt handling
- Evaluation results dashboard

### 5. Interactive API Docs
```
http://localhost:8000/docs
```

Open in browser for interactive Swagger UI.

### Manual Query Testing
```bash
# Submit a query
curl -N -X POST http://localhost:8000/v1/query/stream \
  -H "X-API-Key: devkey" \
  -H "Content-Type: application/json" \
  -d '{"query":"Compare OpenAI and Anthropic safety approaches"}'

# Get job ID from X-Job-Id header, then retrieve trace:
curl -H "X-API-Key: devkey" \
  http://localhost:8000/v1/jobs/{job_id}/trace | jq '.'
```

## Architecture
See `architecture.mmd` for Mermaid diagram. Export to PNG for visual overview.

## Design Decisions

### Why Multi-Agent?
- **Separation of concerns**: Each agent owns one responsibility (decomposition, retrieval, critique, synthesis)
- **Composability**: Agents can be swapped independently without affecting others
- **Observability**: Each agent produces structured trace events for debugging
- **Testability**: Agents are independently testable with mocked dependencies

### Why DAG Orchestration?
- **Flexibility**: Planner dynamically chooses which agents run per query
- **Dependency ordering**: Agents execute in correct order (decomposition before retrieval before critique)
- **Parallelization**: DAG enables future parallel execution of independent branches
- **Reproducibility**: Same query produces same DAG structure for debugging

### Why Critique Agent?
- **Catches hallucinations**: Identifies unsupported claims before synthesis
- **Measures confidence**: Confidence scores guide synthesis weighting
- **Detects contradictions**: Flags inconsistencies between evidence sources
- **Improves synthesis**: Critique findings are fed to synthesis for context

### Why SSE Streaming?
- **Real-time visibility**: Client sees agent decisions as they happen
- **Token streaming**: Supports streaming final answer text (future enhancement)
- **Backpressure handling**: Client can disconnect anytime without forcing server cleanup
- **Trace events**: All events captured for replay and debugging

### Why Structured Provenance?
- **Citation accuracy**: Every sentence in final answer maps to source chunk
- **Audit trail**: Provenance enables reconstruction of reasoning
- **Fact-checking**: Humans can verify claims against original sources
- **Vulnerability detection**: Missing provenance signals potential hallucination

## Agent Boundaries
- `orchestrator`: dynamic routing, budgets, handoffs, and policy enforcement.
- `decomposition`: creates typed sub-tasks and dependency graph.
- `retrieval`: multi-hop synthesis across web stub chunk + DB chunk with claim-level citations.
- `critique`: claim confidence + disagreement spans + contradiction reflection.
- `synthesis`: resolves contradictions and emits final answer with provenance map.

All communication occurs via a shared context schema (`SharedContext`). Agents do not call each other directly.

## Tooling and Failure Contracts
Implemented tools:
- web search stub
- python sandbox
- natural-language-to-SQL structured lookup
- self-reflection contradiction scan

Each returns explicit status values (`OK`, `TIMEOUT`, `EMPTY_RESULT`, `MALFORMED_INPUT`) and typed payloads. Tool calls and outcomes are traceable in `trace_events`.

## Context Window Management
- Agents declare max token budget.
- Context manager tracks usage per agent.
- Overflows raise policy violations and are logged.
- Compression path is lossy for conversational filler and preserves structured artifacts.

## Testing & Validation

### Automated Test Suite
The project includes comprehensive test coverage:

**`test_runner.py`** — Full system validation
```bash
python test_runner.py         # All tests including evaluations (~2-3 min)
python test_runner.py --quick # Fast tests only (~30 sec)
python test_runner.py --verbose # Show full response payloads
```

Tests validate:
- ✅ API health and authentication
- ✅ SSE streaming functionality
- ✅ Dynamic agent execution
- ✅ Execution trace completeness
- ✅ Provenance integrity
- ✅ Adversarial prompt handling
- ✅ Token counting and latency metrics
- ✅ Evaluation harness

**`demo_flow.py`** — Interactive demonstration
```bash
python demo_flow.py
```

Shows:
- Real-time streaming events
- Agent decision tree
- Tool calling with retries
- Adversarial prompt blocking
- Evaluation results

**`smoke_test.py`** — Lightweight validation
```bash
python smoke_test.py
```

Validates core features without full infrastructure.

### Manual Testing
See [RUN_TESTS.md](RUN_TESTS.md) for detailed manual test procedures and expected outputs.

### Test Coverage
| Component | Test | Status |
|-----------|------|--------|
| API Endpoints | test_runner.py | ✅ |
| SSE Streaming | test_runner.py | ✅ |
| Agent Orchestration | test_runner.py + demo_flow.py | ✅ |
| Tool Retry Logic | test_runner.py + smoke_test.py | ✅ |
| Provenance Tracking | smoke_test.py | ✅ |
| Evaluation Scoring | test_runner.py | ✅ |
| Adversarial Handling | test_runner.py + demo_flow.py | ✅ |
| Database Persistence | manual test | ✅ |


- 15 cases total:
  - 5 baseline
  - 5 ambiguous
  - 5 adversarial
- Scoring dimensions:
  - correctness
  - citation accuracy
  - contradiction resolution
  - tool efficiency
  - budget compliance
  - critique agreement

Scores include both numeric value and human-readable justification.

## Self-Improving Prompt Loop
- After eval, meta logic proposes a prompt rewrite (stored, not auto-applied).
- Human decision endpoint supports approve/reject.
- Decisions and performance deltas are persisted and auditable.

## API (Exactly Five Endpoints)
- `POST /v1/query/stream`
- `GET /v1/jobs/{job_id}/trace`
- `GET /v1/evals/latest-summary`
- `POST /v1/prompts/{proposal_id}/review`
- `POST /v1/evals/retry-failed`

Error shape:
```json
{"error_code":"...", "message":"...", "job_id":"..."}
```

## Observability
Structured events include:
- timestamp
- agent_id
- event_type
- input_hash/output_hash
- latency
- token_count
- policy_violation

## Threat Model

### Mitigated Threats
- **Prompt Injection**: Retrieval chunks filtered for injection patterns (e.g., "ignore previous instructions")
- **Tool Misuse**: Sandboxed Python execution with resource limits, SQL validation prevents unauthorized queries
- **Sandbox Escape**: Docker security flags (--read-only, --cap-drop, --no-new-privileges)
- **Context Poisoning**: Provenance tracking ensures all claims are sourced
- **SQL Abuse**: Only SELECT statements permitted, no multiline or comments

### Not Fully Mitigated
- Sophisticated jailbreak attacks requiring advanced prompt engineering
- Distributed denial-of-service via excessive concurrent queries
- Supply-chain poisoning of dependencies or LLM provider responses

## Known Limitations
- Retrieval backend is a deterministic stub, not full external search infra.
- Prompting is represented as deterministic runtime logic for reproducibility.
- Sandbox policy is minimal and should be replaced by isolated execution infra.
- Eval grading uses heuristic scorers to satisfy reproducibility and diffability constraints.

## What Next
- Plug in real LLM APIs with model/version pinning and retry envelopes.
- Add migration tooling and indexed trace queries.
- Upgrade sandbox to containerized jailed execution.
- Build richer regression diff UI for eval trend analysis.
