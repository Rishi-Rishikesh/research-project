# TruthLens C3 API

The API is an HTTP adapter around the existing C3 retrieval, grounded-generation,
conversation, and citation services. It does not implement a classifier and does
not accept caller-supplied C2 predictions. OpenAPI documentation is served at
`/docs`; the schema is at `/openapi.json`.

## Contracts

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness check. Does not load an LLM or connect to PostgreSQL. |
| `POST` | `/api/v1/analysis/explanations` | Retrieve evidence and produce a validated explanation for submitted text. |
| `POST` | `/api/v1/evidence/search` | Retrieve evidence without calling an LLM. |
| `POST` | `/api/v1/conversations` | Create a persisted conversation, optionally scoped to an existing dataset. |
| `POST` | `/api/v1/conversations/{conversation_id}/messages` | Persist a user message and grounded assistant response. |
| `GET` | `/api/v1/conversations/{conversation_id}/history` | Return conversation and turns in chronological order. |
| `GET` | `/api/v1/conversations/{conversation_id}/turns/{assistant_turn_id}/citations` | Resolve citations from the assistant turn's saved evidence snapshot. Repeat `citation_ids` to select IDs. |
| `POST` | `/api/v1/feedback` | Store a 1-5 rating and optional comment linked to a submission or assistant turn. |

Example analysis request:

```json
{
  "content": "The text of a suspicious post goes here.",
  "question": "Is the claim supported by the available evidence?",
  "dataset_id": "optional-existing-dataset-id",
  "source_url": "https://example.org/post"
}
```

`content` is required (1-20,000 characters). `question`, `dataset_id`,
`source_url`, and `content_id` are optional. The API makes a new `content_id`
when one is omitted. It returns the explanation, evidence records, validated
grounded-generation details, warnings, and abstention state. Since this C3 API
does not run C2, `prediction`, `credibility_score`, and `xai_outputs` are null.
The optional `submitted_source_url` response value echoes the user's URL as
provenance metadata; the URL is neither fetched nor verified.
Submitted analysis content/results are not persisted by this endpoint; persistent
conversation turns and feedback are stored separately.

Example evidence request:

```json
{
  "query": "What evidence supports this post?",
  "dataset_id": "optional-existing-dataset-id",
  "top_k": 5,
  "modality": "text"
}
```

`top_k` is limited to 1-100. Dataset filtering is passed to the production BGE
retriever. The API explicitly leaves BM25 reranking and deduplication disabled.
Returned `similarity` and `cosine_distance` describe vector similarity; they are
not confidence or truth scores.

Example conversation flow: create with `POST /api/v1/conversations` and then
send messages to the returned `conversation_id`. Each assistant turn stores the
evidence IDs and an immutable source snapshot used later by citation resolution.
On provider failure, the endpoint returns HTTP 502 with a safe error object and
persists the user turn and failed assistant turn. Closed conversations return
409; missing conversation/dataset references return 404; invalid request fields
return 422; retrieval/database unavailability returns 503.

Feedback request fields: `rating` (integer 1-5, required), `comment` (optional,
up to 2,000 characters), `content_id` (optional client reference),
`conversation_id` and `assistant_turn_id` (optional; an assistant turn must
belong to the supplied conversation).

## Local setup and execution

Install the API dependencies after the project's base requirements:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
```

Set `DATABASE_URL` in the local environment or `.env` using the existing project
configuration. Do not place credentials in source control or frontend code.
The default CORS origins are `http://localhost:5173`,
`http://127.0.0.1:5173`, and `http://localhost:3000`. Override them with a
comma-separated `TRUTHLENS_CORS_ORIGINS` value. CORS is not authentication.

Apply the conversation and feedback schema migration explicitly before using
those endpoints. The migration does not run automatically at server startup:

```powershell
psql "$env:TRUTHLENS_PSQL_DSN" -v ON_ERROR_STOP=1 -f backend/database/migrations/0001_conversations_and_feedback.sql
```

Configure `TRUTHLENS_PSQL_DSN` locally for the same intended PostgreSQL database
as `DATABASE_URL`. The migration creates only `conversations`, `chat_turns`,
`user_feedback`, and their indexes; it does not modify benchmark or evidence
tables.

Start locally, bound to loopback:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

Check `http://127.0.0.1:8000/health` and open
`http://127.0.0.1:8000/docs` for interactive API documentation. The liveness
endpoint does not establish that database tables, model files, or provider
configuration are ready.

Run API tests without connecting to PostgreSQL or calling any LLM provider:

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q tests/test_api_schemas.py tests/test_api.py
```

## Operational boundaries

- The app does not execute migrations or initialize a database implicitly.
- The default BGE embedder and provider selection remain the existing production
  implementations. No dummy embedding model is wired into the API.
- Provider inference is lazy. Chat or explanation requests may load the local
  Hugging Face model; configure `TRUTHLENS_LLM_PROVIDER=api` only when an
  authorized provider and credentials are available.
- No authentication or user ownership system exists in this repository. Run on
  loopback for local development; before exposing the API to other users, add
  authenticated identities and bind each conversation to its owner.
- The analysis endpoint does not save raw user submissions/results. A separate
  retention and consent contract is needed before adding that persistence.
