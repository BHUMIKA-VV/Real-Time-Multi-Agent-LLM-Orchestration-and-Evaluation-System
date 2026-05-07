# Real-Time Multi-Agent LLM Orchestration and Evaluation System

Production-oriented take-home scaffold implementing dynamic multi-agent orchestration, explicit tool failure handling, context budgeting, evaluation, prompt rewrite governance, SSE streaming, and end-to-end observability.

## Stack
- Python + FastAPI
- PostgreSQL + SQLAlchemy
- Docker Compose (API, worker, DB, log query interface)
- LangChain-compatible architecture patterns (agent/tool abstractions kept framework-agnostic)

## Run in 5 Minutes
1. Copy environment file:
   - `cp .env.example .env` (or Windows equivalent)
2. Start all services:
   - `docker compose up --build`
3. Submit a query:
   - `POST http://localhost:8000/v1/query/stream` with JSON body `{"query":"..."}`
4. Inspect logs:
   - `GET http://localhost:8001/logs/recent`

## Architecture
See `architecture.mmd`.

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

## Evaluation + Adversarial Testing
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

## AI Collaboration Attestation
AI assistance was used to:
- draft architecture scaffold
- generate repetitive boilerplate
- accelerate documentation

Human review remains required for:
- production hardening
- security validation
- benchmark calibration
- prompt strategy decisions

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
