"""FastAPI application exposing the existing TruthLens C3 services.

Run locally with ``uvicorn backend.api.main:app --host 127.0.0.1 --port 8000``.
Database tables are never created automatically by importing or starting this
module; apply the documented migration before using persistence endpoints.
"""

from __future__ import annotations

import logging
import os
import threading
import hmac
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Header, Query, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from backend.analytics.user_feedback import UserFeedbackService
from backend.api.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    ChatMessageRequest,
    ChatMessageResponse,
    CreateConversationRequest,
    DatasetListResponse,
    DatasetPost,
    DatasetPostsResponse,
    DatasetSummary,
    DatasetUploadResponse,
    EvidenceSearchRequest,
    EvidenceSearchResponse,
    FeedbackRequest,
    FeedbackResponse,
    FeedbackReviewRecord,
    FeedbackReviewResponse,
    HealthResponse,
    AnalyticsResponse,
)
from backend.chatbot.citations import CitationResolutionService
from backend.chatbot.errors import (
    AnalysisNotFoundError,
    ConversationAccessDeniedError,
    ConversationClosedError,
    ConversationNotFoundError,
    ContentNotFoundError,
)
from backend.chatbot.error_responses import serialize_chatbot_error
from backend.chatbot.orchestrator import ConversationOrchestrator
from backend.chatbot.service import ConversationService
from backend.database.connection import make_engine, make_session_factory
from backend.database.conversation_repository import SQLAlchemyConversationStore
from backend.database.models import AnalysisModel, ChatTurnModel, ContentRecord, ConversationModel, Dataset, UserFeedbackModel
from backend.database.repository import TruthLensRepository
from backend.datasets.csv_import import DatasetImportError, MAX_CSV_BYTES, import_csv_dataset
from backend.llm.provider import (
    LLMProviderError,
)
from backend.llm.selection import get_llm_provider
from backend.rag.retrieval import (
    EvidenceRetrievalError,
    QueryEmbeddingError,
    retrieve_evidence,
)
from backend.schemas import C3Input, CitationResolution, Conversation, ConversationHistory
from main import run_c3

logger = logging.getLogger("truthlens.api")

def _cors_origins() -> list[str]:
    load_dotenv()
    configured = os.getenv("TRUTHLENS_CORS_ORIGINS")
    if configured is None:
        return ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"]
    return [origin.strip() for origin in configured.split(",") if origin.strip()]


def _session_factory(request: Request) -> sessionmaker[Session]:
    state = request.app.state
    if state.session_factory is not None:
        return state.session_factory
    with state.database_lock:
        if state.session_factory is None:
            engine = make_engine()
            state.database_engine = engine
            state.session_factory = make_session_factory(engine)
    return state.session_factory


def get_db_session(request: Request) -> Iterator[Session]:
    session = _session_factory(request)()
    try:
        yield session
    finally:
        if session.in_transaction():
            session.rollback()
        session.close()


def _conversation_service(session: Session) -> ConversationService:
    return ConversationService(SQLAlchemyConversationStore(session))


def _api_error(status_code: int, code: str, message: str, *, retryable: bool = False) -> JSONResponse:
    body = {"error": {"code": code, "message": message, "retryable": retryable}}
    return JSONResponse(status_code=status_code, content=body)


def create_app(
    *,
    session_factory: sessionmaker[Session] | None = None,
    retriever: Callable[..., Sequence[Mapping[str, object]]] | None = None,
    analysis_runner: Callable[..., Mapping[str, object]] | None = None,
    conversation_generator: Callable[..., object] | None = None,
    provider=None,
    conversation_top_k: int = 5,
) -> FastAPI:
    """Build the API; dependencies can be replaced by isolated test doubles."""
    if session_factory is not None and not callable(session_factory):
        raise TypeError("session_factory must be callable or None")
    if not isinstance(conversation_top_k, int) or isinstance(conversation_top_k, bool) or conversation_top_k < 1:
        raise ValueError("conversation_top_k must be a positive integer")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        engine = app.state.database_engine
        if engine is not None:
            engine.dispose()

    application = FastAPI(
        title="TruthLens Component 3 API",
        summary="Grounded evidence retrieval, explanations, conversations, and feedback.",
        description=(
            "C3 exposes existing BGE vector retrieval and validated grounded generation. "
            "It does not generate C2 predictions. Similarity scores are not truth probabilities."
        ),
        version="1.0.0",
        openapi_url="/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )
    application.state.session_factory = session_factory
    application.state.database_engine = None
    application.state.database_lock = threading.Lock()
    application.state.retriever = retriever or retrieve_evidence
    application.state.analysis_runner = analysis_runner or run_c3
    application.state.conversation_generator = conversation_generator
    # Keep one lazy provider instance per app so its loaded model/tokenizer are
    # reused across requests. Model weights still load on the first generation.
    application.state.provider = provider if provider is not None else get_llm_provider()
    application.state.conversation_top_k = conversation_top_k

    application.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @application.exception_handler(ConversationNotFoundError)
    async def conversation_not_found(_request: Request, _exc: ConversationNotFoundError):
        return _api_error(404, "conversation_not_found", "The requested conversation was not found.")

    @application.exception_handler(AnalysisNotFoundError)
    async def analysis_not_found(_request: Request, _exc: AnalysisNotFoundError):
        return _api_error(404, "analysis_not_found", "The requested analysis was not found.")

    @application.exception_handler(ContentNotFoundError)
    async def content_not_found(_request: Request, _exc: ContentNotFoundError):
        return _api_error(404, "content_not_found", "The requested content post was not found.")

    @application.exception_handler(ConversationAccessDeniedError)
    async def access_denied(_request: Request, _exc: ConversationAccessDeniedError):
        return _api_error(403, "access_denied", "Access to this conversation is denied.")

    @application.exception_handler(ConversationClosedError)
    async def conversation_closed(_request: Request, _exc: ConversationClosedError):
        return _api_error(409, "conversation_closed", "This conversation is closed.")

    @application.exception_handler(ValueError)
    async def invalid_value(_request: Request, _exc: ValueError):
        return _api_error(422, "invalid_request", "The request could not be processed.")

    async def retrieval_unavailable(request: Request, exc: Exception):
        logger.warning("retrieval_failed path=%s error_type=%s", request.url.path, type(exc).__name__)
        return _api_error(503, "retrieval_unavailable", "Evidence retrieval is temporarily unavailable.", retryable=True)

    application.add_exception_handler(QueryEmbeddingError, retrieval_unavailable)
    application.add_exception_handler(EvidenceRetrievalError, retrieval_unavailable)

    @application.exception_handler(LLMProviderError)
    async def provider_failure(request: Request, exc: Exception):
        safe = serialize_chatbot_error(exc)
        logger.warning(
            "generation_failed path=%s code=%s provider_error=%s cause=%s",
            request.url.path,
            safe.code,
            type(exc).__name__,
            type(exc.__cause__).__name__ if exc.__cause__ is not None else "none",
        )
        status = 504 if safe.code == "request_timeout" else (503 if safe.code in {"provider_configuration", "provider_unavailable", "model_loading_failure"} else 502)
        return JSONResponse(status_code=status, content={"error": safe.model_dump(mode="json")})

    @application.exception_handler(SQLAlchemyError)
    async def database_failure(request: Request, exc: SQLAlchemyError):
        logger.error("database_request_failed path=%s error_type=%s", request.url.path, type(exc).__name__)
        return _api_error(503, "database_unavailable", "The database request could not be completed.", retryable=True)

    @application.exception_handler(Exception)
    async def unexpected_failure(request: Request, exc: Exception):
        logger.error("unhandled_api_error path=%s error_type=%s", request.url.path, type(exc).__name__)
        return _api_error(500, "internal_error", "The request could not be completed.")

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        """Liveness check; deliberately does not load a model or connect to the database."""
        return HealthResponse()

    @application.post(
        "/api/v1/datasets/upload",
        response_model=DatasetUploadResponse,
        status_code=201,
        tags=["datasets"],
    )
    async def upload_dataset(file: UploadFile = File(...), session: Session = Depends(get_db_session)):
        """Validate and register a UTF-8 CSV without converting labels to predictions."""
        filename = file.filename or ""
        if not filename.lower().endswith(".csv"):
            return _api_error(422, "unsupported_dataset_file", "Upload a .csv file.")
        raw = await file.read(MAX_CSV_BYTES + 1)
        await file.close()
        try:
            with session.begin():
                result = import_csv_dataset(session, filename, raw)
        except DatasetImportError as exc:
            return _api_error(422, "invalid_dataset_csv", str(exc))
        return DatasetUploadResponse(
            dataset_id=result.dataset_id,
            name=result.dataset_name,
            content_count=result.row_count,
            duplicate_rows=result.duplicate_rows,
            skipped_rows=result.skipped_rows,
            text_column=result.text_column,
            label_column=result.label_column,
            warnings=list(result.warnings),
        )

    @application.get("/api/v1/datasets", response_model=DatasetListResponse, tags=["datasets"])
    def list_datasets(session: Session = Depends(get_db_session)):
        rows = TruthLensRepository(session).list_datasets()
        return DatasetListResponse(datasets=[DatasetSummary(**row) for row in rows])

    @application.get(
        "/api/v1/datasets/{dataset_id}/posts",
        response_model=DatasetPostsResponse,
        tags=["datasets"],
    )
    def list_dataset_posts(
        dataset_id: str,
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        session: Session = Depends(get_db_session),
    ):
        repository = TruthLensRepository(session)
        if repository.get_dataset(dataset_id) is None:
            return _api_error(404, "dataset_not_found", "The requested dataset was not found.")
        records, total = repository.list_dataset_content(dataset_id, limit=limit, offset=offset)
        posts = [DatasetPost(
            content_id=record.content_id,
            dataset_id=dataset_id,
            content=record.content or "",
            ground_truth_label=record.ground_truth,
            # Prediction is intentionally not inferred from ground truth.
            prediction=record.prediction,
            source_url=record.source_url,
            metadata=dict(record.metadata_json or {}),
        ) for record in records]
        return DatasetPostsResponse(dataset_id=dataset_id, total=total, limit=limit, offset=offset, posts=posts)

    @application.post("/api/v1/analysis/explanations", response_model=AnalysisResponse, tags=["analysis"])
    def explain_submission(
        body: AnalysisRequest,
        session: Session = Depends(get_db_session),
    ) -> AnalysisResponse:
        """Retrieve evidence and produce a grounded explanation for submitted text."""
        repository = TruthLensRepository(session)
        ground_truth_label = None
        upstream_prediction = None
        upstream_credibility_score = None
        upstream_xai_outputs = None
        source_content = body.content
        source_url = str(body.source_url) if body.source_url is not None else None
        with session.begin():
            if body.dataset_id is not None and repository.get_dataset(body.dataset_id) is None:
                return _api_error(404, "dataset_not_found", "The requested dataset was not found.")
            if body.content_id is not None:
                stored = repository.get_content(body.content_id)
                if stored is None or stored.dataset_id != body.dataset_id:
                    return _api_error(404, "dataset_post_not_found", "The selected post was not found in this dataset.")
                if stored.content is None or not stored.content.strip():
                    return _api_error(422, "dataset_post_has_no_text", "The selected post has no analyzable text.")
                if source_content.strip() != stored.content.strip():
                    return _api_error(409, "dataset_post_content_mismatch", "The submitted text does not match the selected dataset post.")
                source_content = stored.content
                ground_truth_label = stored.ground_truth
                # C2 fields are pass-through metadata from the selected source
                # post. Keep the dataset label out of C3 generation input.
                upstream_prediction = stored.prediction
                upstream_credibility_score = stored.credibility_score
                upstream_xai_outputs = stored.xai_outputs
                source_url = source_url or stored.source_url
                content_id = stored.content_id
            else:
                content_id = f"submission-{uuid4()}"
                repository.save_content({
                    "content_id": content_id,
                    "dataset_id": body.dataset_id,
                    "input_source": "user_submission",
                    "modality": "text",
                    "content": source_content,
                    "source_url": str(body.source_url) if body.source_url is not None else None,
                    "ground_truth": None,
                    "prediction": None,
                    "credibility_score": None,
                    "xai_outputs": None,
                    "metadata": {"submission": True},
                })
        analysis_id = str(uuid4())
        c3_input = C3Input(
            content_id=content_id,
            # A selected CSV dataset identifies the claim post, not an evidence
            # corpus. Preserve the post's dataset below, while keeping retrieval
            # global unless a free-form request supplied an explicit evidence scope.
            dataset_id=None if body.content_id is not None else body.dataset_id,
            input_source="dataset" if body.content_id is not None else "user_submission",
            modality="text",
            content=source_content,
            # Keep dataset labels outside the model input to prevent ground-
            # truth leakage into explanation generation.
            ground_truth=None,
            prediction=upstream_prediction,
            credibility_score=upstream_credibility_score,
            xai_outputs=upstream_xai_outputs,
            source_url=source_url,
            # No prediction, credibility value, or XAI output is fabricated.
        )
        try:
            result = application.state.analysis_runner(
                c3_input,
                body.question,
                provider=application.state.provider,
            )
        except Exception:
            with session.begin():
                session.add(AnalysisModel(
                    analysis_id=analysis_id,
                    content_id=content_id,
                    dataset_id=body.dataset_id,
                    question=body.question,
                    status="failed",
                    warnings=["Analysis failed before a result was produced."],
                ))
            raise
        grounded = result.get("grounded_generation")
        grounded = grounded if isinstance(grounded, Mapping) else None
        evidence = list(result.get("evidence") or [])
        abstained = bool(grounded.get("abstained", False)) if grounded is not None else False
        warnings = list(grounded.get("warnings") or []) if grounded is not None else []
        with session.begin():
            session.add(AnalysisModel(
                analysis_id=analysis_id,
                content_id=content_id,
                dataset_id=body.dataset_id,
                question=body.question,
                explanation=str(result.get("explanation", "")),
                evidence_ids=[str(item["evidence_id"]) for item in evidence if isinstance(item, Mapping) and item.get("evidence_id")],
                evidence_snapshot=[dict(item) for item in evidence if isinstance(item, Mapping)],
                ground_truth_label=ground_truth_label,
                status="abstained" if abstained else "succeeded",
                warnings=warnings,
            ))
        return AnalysisResponse(
            analysis_id=analysis_id,
            content_id=str(result.get("content_id", c3_input.content_id)),
            dataset_id=body.dataset_id,
            submitted_source_url=result.get("source_url"),
            explanation=str(result.get("explanation", "")),
            evidence=evidence,
            prediction=result.get("prediction"),
            ground_truth_label=ground_truth_label,
            credibility_score=result.get("credibility_score"),
            xai_outputs=result.get("xai_outputs"),
            grounded_generation=dict(grounded) if grounded is not None else None,
            abstained=abstained,
            warnings=warnings,
        )

    @application.post("/api/v1/evidence/search", response_model=EvidenceSearchResponse, tags=["evidence"])
    def search_evidence(body: EvidenceSearchRequest) -> EvidenceSearchResponse:
        """Search existing indexed evidence using the configured production embedder."""
        results = list(application.state.retriever(
            query=body.query,
            top_k=body.top_k,
            modality=body.modality,
            dataset_id=body.dataset_id,
            rerank=False,
            deduplicate=True,
            prioritize_named_sources=True,
        ))
        return EvidenceSearchResponse(
            query=body.query,
            dataset_id=body.dataset_id,
            count=len(results),
            results=results,
        )

    @application.post("/api/v1/conversations", response_model=Conversation, status_code=201, tags=["conversations"])
    def create_conversation(body: CreateConversationRequest, session: Session = Depends(get_db_session)):
        """Create a persisted conversation optionally anchored to a selected analysis/post."""
        with session.begin():
            dataset_id, content_id, analysis_id = body.dataset_id, body.content_id, body.analysis_id
            analysis = session.get(AnalysisModel, analysis_id) if analysis_id else None
            if analysis_id and analysis is None:
                return _api_error(404, "analysis_not_found", "The requested analysis was not found.")
            if analysis is not None:
                if content_id is not None and content_id != analysis.content_id:
                    return _api_error(409, "analysis_content_mismatch", "The analysis belongs to a different post.")
                if dataset_id is not None and dataset_id != analysis.dataset_id:
                    return _api_error(409, "analysis_dataset_mismatch", "The analysis belongs to a different dataset.")
                content_id, dataset_id = analysis.content_id, analysis.dataset_id
            if content_id is not None:
                content = session.get(ContentRecord, content_id)
                if content is None:
                    return _api_error(404, "content_not_found", "The selected post was not found.")
                if dataset_id is not None and content.dataset_id != dataset_id:
                    return _api_error(409, "content_dataset_mismatch", "The post belongs to a different dataset.")
                dataset_id = content.dataset_id
            if dataset_id is not None and session.get(Dataset, dataset_id) is None:
                return _api_error(404, "dataset_not_found", "The requested dataset was not found.")
            conversation = _conversation_service(session).create_conversation(
                dataset_id=dataset_id, content_id=content_id, analysis_id=analysis_id
            )
        return conversation

    @application.get("/api/v1/conversations", response_model=list[Conversation], tags=["conversations"])
    def list_conversations(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        session: Session = Depends(get_db_session),
    ):
        """List recent conversations for the current local research workspace."""
        rows = session.scalars(
            select(ConversationModel).order_by(ConversationModel.updated_at.desc()).offset(offset).limit(limit)
        ).all()
        return [SQLAlchemyConversationStore._conversation_schema(row) for row in rows]

    @application.post(
        "/api/v1/conversations/{conversation_id}/messages",
        response_model=ChatMessageResponse,
        responses={502: {"model": ChatMessageResponse}, 503: {"description": "Storage or retrieval unavailable"}},
        tags=["conversations"],
    )
    def send_message(
        conversation_id: str,
        body: ChatMessageRequest,
        session: Session = Depends(get_db_session),
    ):
        """Persist a user message, retrieve evidence, and store a grounded reply."""
        service = _conversation_service(session)
        with session.begin():
            conversation = service.get_conversation(conversation_id)
            anchor_record = session.get(ContentRecord, conversation.content_id) if conversation.content_id else None
        orchestrator = ConversationOrchestrator(
            service,
            retriever=application.state.retriever,
            **({"generator": application.state.conversation_generator} if application.state.conversation_generator else {}),
            provider=application.state.provider,
            top_k=application.state.conversation_top_k,
            anchor_content=anchor_record.content if anchor_record is not None else None,
            # Keep selected-post conversations inside that post's dataset. The
            # post itself is added as an anchor; it does not authorize retrieval
            # across unrelated datasets.
            dataset_scope_id=conversation.dataset_id,
        )
        with session.begin():
            result = orchestrator.ask(conversation_id, body.message)
        assistant_turn = result["assistant_turn"]
        status = assistant_turn.generation_status
        error = result.get("error")
        response = ChatMessageResponse(
            conversation_id=conversation_id,
            user_turn=result["user_turn"],
            assistant_turn=assistant_turn,
            explanation=assistant_turn.content if status != "failed" else None,
            claims=jsonable_encoder(result.get("claims") or []),
            evidence_ids=list(assistant_turn.evidence_ids),
            warnings=list(result.get("warnings") or []),
            abstained=status == "abstained",
            retrieval_query=result.get("retrieval_query"),
            follow_up=bool(result.get("follow_up", False)),
            generation_status=status,
            error=error,
        )
        return JSONResponse(
            status_code=502 if status == "failed" else 200,
            content=jsonable_encoder(response),
        )

    @application.get(
        "/api/v1/conversations/{conversation_id}/history",
        response_model=ConversationHistory,
        tags=["conversations"],
    )
    def get_conversation_history(conversation_id: str, session: Session = Depends(get_db_session)):
        """Return the conversation and its messages in chronological order."""
        return _conversation_service(session).get_history(conversation_id)

    @application.get(
        "/api/v1/conversations/{conversation_id}/turns/{assistant_turn_id}/citations",
        response_model=CitationResolution,
        tags=["conversations"],
    )
    def resolve_citations(
        conversation_id: str,
        assistant_turn_id: str,
        citation_ids: list[str] | None = Query(default=None),
        session: Session = Depends(get_db_session),
    ):
        """Resolve citations from the immutable evidence snapshot stored with an answer."""
        service = _conversation_service(session)
        return CitationResolutionService(service).resolve(
            conversation_id,
            assistant_turn_id,
            citation_ids=citation_ids,
        )

    @application.post("/api/v1/feedback", response_model=FeedbackResponse, status_code=201, tags=["feedback"])
    def submit_feedback(body: FeedbackRequest, session: Session = Depends(get_db_session)) -> FeedbackResponse:
        """Persist a 1-5 rating and optional comment against an analysis or chat turn."""
        with session.begin():
            record = UserFeedbackService(session).submit(body)
            response = FeedbackResponse(
                feedback_id=record.feedback_id,
                created_at=record.created_at,
            )
        return response

    @application.get(
        "/api/v1/feedback/review",
        response_model=FeedbackReviewResponse,
        responses={401: {"description": "Invalid developer review token"}, 503: {"description": "Feedback review is not configured"}},
        tags=["feedback"],
    )
    def review_feedback(
        limit: int = Query(default=50, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        review_token: str | None = Header(default=None, alias="X-TruthLens-Review-Token"),
        session: Session = Depends(get_db_session),
    ) -> FeedbackReviewResponse | JSONResponse:
        """Return feedback rows only to a developer presenting the configured token."""
        expected = os.getenv("TRUTHLENS_FEEDBACK_REVIEW_TOKEN")
        if not expected:
            return _api_error(503, "feedback_review_disabled", "Developer feedback review is not configured.")
        if not review_token or not hmac.compare_digest(review_token, expected):
            return _api_error(401, "feedback_review_unauthorized", "A valid developer review token is required.")
        total = int(session.scalar(select(func.count(UserFeedbackModel.feedback_id))) or 0)
        rows = session.scalars(
            select(UserFeedbackModel)
            .order_by(UserFeedbackModel.created_at.desc(), UserFeedbackModel.feedback_id)
            .offset(offset)
            .limit(limit)
        ).all()
        return FeedbackReviewResponse(
            total=total,
            limit=limit,
            offset=offset,
            feedback=[FeedbackReviewRecord(
                feedback_id=row.feedback_id,
                rating=row.rating,
                comment=row.comment,
                content_id=row.content_id,
                conversation_id=row.conversation_id,
                assistant_turn_id=row.assistant_turn_id,
                analysis_id=row.analysis_id,
                created_at=row.created_at,
            ) for row in rows],
        )

    @application.get("/api/v1/analytics", response_model=AnalyticsResponse, tags=["analytics"])
    def analytics(session: Session = Depends(get_db_session)) -> AnalyticsResponse:
        return AnalyticsResponse(
            analysis_count=int(session.scalar(select(func.count(AnalysisModel.analysis_id))) or 0),
            conversation_count=int(session.scalar(select(func.count(ConversationModel.conversation_id))) or 0),
        )

    return application


app = create_app()
