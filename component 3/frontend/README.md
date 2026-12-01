# TruthLens C3 Frontend - API Contract Inspection

This contract was inspected from `backend/api/main.py`,
`backend/api/schemas.py`, `backend/api/README.md`, `main.py`,
`backend/schemas.py`, `backend/rag/retrieval.py`,
`backend/chatbot/orchestrator.py`, `backend/chatbot/citations.py`, and
`backend/database/models.py` before building the UI. The frontend will call only
the HTTP routes listed below.

## Implemented HTTP endpoints

| Method | Path | Frontend use | Important request/response facts |
|---|---|---|---|
| `GET` | `/health` | Backend status on dashboard. | Liveness only; does not check PostgreSQL or model readiness. |
| `POST` | `/api/v1/datasets/upload` | Upload CSV. | Multipart `file`; requires UTF-8 and supported text column; labels remain ground truth; upload limits and duplicate/blank row counts are returned. |
| `GET` | `/api/v1/datasets` | Dataset library. | Real registered datasets and stored post counts. |
| `GET` | `/api/v1/datasets/{dataset_id}/posts` | Browse/select posts. | `limit` / `offset`; includes post content, original fields, ground truth, source URL and actual prediction if any. |
| `POST` | `/api/v1/analysis/explanations` | News/text analysis. | Request requires `content`; optional `question`, `dataset_id`, `source_url`, `content_id`. Selected post dataset remains provenance; selected CSV post analysis searches the configured evidence corpus without incorrectly filtering evidence to the claim dataset. The response includes `analysis_id`, separate ground truth, explanation, evidence, grounded checks, warnings and abstention. It does not run C2. |
| `POST` | `/api/v1/evidence/search` | Evidence Explorer search. | Request has query, optional dataset/modality and `top_k`. Results include evidence ID/text/provenance and vector similarity/distance where returned. Scores are not truth probabilities. |
| `POST` | `/api/v1/conversations` | Start a persistent chat. | Optional `dataset_id`, `content_id`, `analysis_id`; analysis can anchor the conversation to its source post. |
| `GET` | `/api/v1/conversations` | Reopen prior chat. | Paged recent conversation summaries, local workspace only. |
| `POST` | `/api/v1/conversations/{conversation_id}/messages` | Chat and follow-ups. | Request `{ "message": string }`. Response has user/assistant turns, claims, evidence IDs, warnings, abstention and optional safe error. |
| `GET` | `/api/v1/conversations/{conversation_id}/history` | Load persisted chat history. | Returns `{ conversation, turns }` in chronological order. |
| `GET` | `/api/v1/conversations/{conversation_id}/turns/{assistant_turn_id}/citations` | Resolve citations for a saved answer. | Returns resolution status and citation snapshots. Optional repeated `citation_ids` query parameter. |
| `POST` | `/api/v1/feedback` | Submit feedback. | `{ rating: 1..5, comment?, content_id?, conversation_id?, assistant_turn_id? }`. It stores feedback; there is no feedback listing endpoint. |
| `GET` | `/api/v1/analytics` | Dashboard activity. | Counts computed from analysis, conversation, and feedback rows; positive=4-5, negative=1-2. |

The API base is configured only by frontend `VITE_API_BASE_URL`, for example
`http://127.0.0.1:8000`. Vite exposes `VITE_*` values to the browser bundle; no
database URL, password, API key, or other server credential belongs in a
`VITE_*` variable.

## Backend capabilities not exposed through these routes

- No detailed analysis-history endpoint. Aggregate counts are available, but
  users cannot browse or reopen stored analysis snapshots from a dedicated
  history screen.
- No C2 classification endpoint. The existing `convert_c2_result()` adapter
  consumes an upstream prediction; it is not a classifier. The UI must not
  manufacture predictions or credibility scores.
- No C3 XAI computation endpoint. `xai_outputs` is pass-through data only.
- `source_url` on the analysis request is provenance metadata. The route still
  requires text `content`; it does not fetch or extract a URL.
- No feedback listing endpoint or authentication/ownership API exists.
- PostgreSQL migrations 0001 and 0002 must be applied before persistent
  dataset/analysis/chat/feedback endpoints work. They are intentionally not
  applied automatically; see backend API README.

The UI shows only persisted analytics; null C2/XAI values remain unavailable.
It never substitutes sample analytics, predictions, or evidence. The backend CORS default already includes Vite's local origin
`http://localhost:5173`.

## Main user workflow

The ordinary navigation contains only **Datasets** and **News Feed**.

- **Datasets:** accepts CSV files by browse or drag and drop, reports upload
  status, and lists real registered dataset names, dates, row counts, available
  columns, and readiness. Opening a dataset carries its actual ID into News Feed.
- **News Feed:** pages through real dataset posts and provides current-page
  search, ground-truth-label and content-type filters, sorting, and responsive
  post cards. Headline, publisher, image, and date are shown only when present
  in the returned post metadata.
- **Post investigation:** opens in a modal with the original post, dataset
  ground truth, actual C2 prediction if present, the C3 result, retrieved
  evidence, and XAI data only when the API actually returns it. Missing XAI is
  explicitly shown as unavailable.
- **Post chat:** creates or restores a conversation anchored to the selected
  dataset post, displays persisted turns and resolved citations, and keeps the
  current conversation ID in session storage. Abstentions and safe API errors
  are shown without manufacturing an answer.
- **Conversation feedback:** appears after an assistant turn and submits a
  rating/comment linked to the current post and turn. There is no public
  feedback list or analytics view in the user navigation.

The earlier analysis, results, evidence explorer, research chat, feedback, and
overview routes remain available for existing deep links, but are not primary
navigation tabs. The overview and feedback routes are not linked from the user
navigation.

## Start and test

From the `frontend/` directory in PowerShell:

```powershell
Copy-Item .env.example .env.local
npm install
npm run dev
```

The Vite server binds to `127.0.0.1:5173`. Set `VITE_API_BASE_URL` in
`.env.local` if FastAPI runs somewhere else. Vite makes `VITE_*` values public
in the browser build, so do not put server credentials there.

Start the backend separately from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

Run the frontend screen and API-service tests:

```powershell
npm test
```

Run TypeScript validation and a production build:

```powershell
npm run build
```

For a live backend connection check, first start FastAPI on the configured
address, then run from `frontend/`:

```powershell
$env:TRUTHLENS_RUN_API_INTEGRATION = '1'
npm test
Remove-Item Env:TRUTHLENS_RUN_API_INTEGRATION
```

The live check calls the actual `GET /health` route and verifies that the
Dashboard renders the API's response. All other frontend tests use mocked API
responses; no generation endpoint or paid provider is called by the test suite.

## Source structure

```text
frontend/
  src/
    api/        typed contracts and HTTP client
    components/ app shell, evidence/status cards, post chat, feedback dialog
    context/    selected dataset post and latest analysis response
    pages/      Datasets, News Feed, investigation and retained legacy screens
    test/       test setup and opt-in live API connection test
```

## API source references

- [FastAPI contract and local API run instructions](../backend/api/README.md)
- [Vite environment variable guidance](https://vite.dev/guide/env-and-mode)
- [Vite React TypeScript setup](https://vite.dev/guide/)
