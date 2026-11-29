"""FastAPI application exposing the existing TruthLens C3 services.

Run locally with ``uvicorn backend.api.main:app --host 127.0.0.1 --port 8000``.
Database tables are never created automatically by importing or starting this
module; apply the documented migration before using persistence endpoints.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import Depends, FastAPI, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from backend.analytics.user_feedback import UserFeedbackService
from backend.api.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    ChatMessageRequest,
    ChatMessageResponse,
    CreateConversationRequest,
    EvidenceSearchRequest,
    EvidenceSearchResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
)
from backend.chatbot.citations import CitationResolutionService
from backend.chatbot.errors import (
    ConversationAccessDeniedError,
    ConversationClosedError,
    ConversationNotFoundError,
)
from backend.chatbot.error_responses import serialize_chatbot_error
from backend.chatbot.orchestrator import ConversationOrchestrator
from backend.chatbot.service import ConversationService
from backend.database.connection import make_engine, make_session_factory
from backend.database.conversation_repository import SQLAlchemyConversationStore
from backend.database.models import Dataset
from backend.llm.provider import (
    LLMProviderError,
)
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
    application.state.provider = provider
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
        logger.warning("generation_failed path=%s code=%s", request.url.path, safe.code)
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

    @application.post("/api/v1/analysis/explanations", response_model=AnalysisResponse, tags=["analysis"])
    def explain_submission(body: AnalysisRequest) -> AnalysisResponse:
        """Retrieve evidence and produce a grounded explanation for submitted text."""
        c3_input = C3Input(
            content_id=body.content_id or f"submission-{uuid4()}",
            dataset_id=body.dataset_id,
            input_source="user_submission",
            modality="text",
            content=body.content,
            source_url=str(body.source_url) if body.source_url is not None else None,
            # No prediction, ground-truth label, credibility value, or XAI output
            # is fabricated by the C3 API.
        )
        result = application.state.analysis_runner(
            c3_input,
            body.question,
            provider=application.state.provider,
        )
        grounded = result.get("grounded_generation")
        grounded = grounded if isinstance(grounded, Mapping) else None
        return AnalysisResponse(
            content_id=str(result.get("content_id", c3_input.content_id)),
            dataset_id=result.get("dataset_id"),
            submitted_source_url=result.get("source_url"),
            explanation=str(result.get("explanation", "")),
            evidence=list(result.get("evidence") or []),
            prediction=result.get("prediction"),
            credibility_score=result.get("credibility_score"),
            xai_outputs=result.get("xai_outputs"),
            grounded_generation=dict(grounded) if grounded is not None else None,
            abstained=bool(grounded.get("abstained", False)) if grounded is not None else False,
            warnings=list(grounded.get("warnings") or []) if grounded is not None else [],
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
            deduplicate=False,
        ))
        return EvidenceSearchResponse(
            query=body.query,
            dataset_id=body.dataset_id,
            count=len(results),
            results=results,
        )

    @application.post("/api/v1/conversations", response_model=Conversation, status_code=201, tags=["conversations"])
    def create_conversation(body: CreateConversationRequest, session: Session = Depends(get_db_session)):
        """Create a persisted conversation, optionally scoped to an existing dataset."""
        with session.begin():
            if body.dataset_id is not None and session.get(Dataset, body.dataset_id) is None:
                return _api_error(404, "dataset_not_found", "The requested dataset was not found.")
            conversation = _conversation_service(session).create_conversation(dataset_id=body.dataset_id)
        return conversation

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
        orchestrator = ConversationOrchestrator(
            service,
            retriever=application.state.retriever,
            **({"generator": application.state.conversation_generator} if application.state.conversation_generator else {}),
            provider=application.state.provider,
            top_k=application.state.conversation_top_k,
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
                rating=record.rating,
                comment=record.comment,
                content_id=record.content_id,
                conversation_id=record.conversation_id,
                assistant_turn_id=record.assistant_turn_id,
                created_at=record.created_at,
            )
        return response

    return application


app = create_app()
