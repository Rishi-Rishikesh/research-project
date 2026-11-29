"""SQLite unit tests and an opt-in, rolled-back PostgreSQL integration test."""

import os
import uuid

import numpy as np
import pytest
from PIL import Image
from sqlalchemy import create_engine, func, inspect, select, text
from sqlalchemy.orm import Session, sessionmaker

from backend.database.models import Base, ContentRecord, EmbeddingRecord, EvidenceRecordModel
from backend.database.repository import TruthLensRepository
from backend.embeddings.embedder import BGEEmbedder
from backend.processors.image_evidence_builder import ImageEvidenceBuilder
from backend.processors.image_ingestion import ImageIngestionService
from backend.processors.image_processor import ProcessedImage
from backend.processors.ocr_processor import OCRResult, OCRTextRegion
from backend.processors.vision_processor import VisionDescription


class DummyEmbeddingModel:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        vectors = np.zeros((len(texts), 768), dtype=np.float32)
        vectors[:, 0] = 3.0
        vectors[:, 1] = 4.0
        return vectors


@pytest.fixture
def session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    with factory() as value:
        yield value
    engine.dispose()


def bundle(*, ocr=True, vision=True, content_id=None):
    image = Image.new("RGB", (24, 16), "white")
    processed = ProcessedImage(
        image=image,
        original_width=24,
        original_height=16,
        processed_width=24,
        processed_height=16,
        original_path="image.png",
        image_format="PNG",
        metadata={"color_mode": "RGB"},
    )
    ocr_result = OCRResult(
        text="Visible words" if ocr else "",
        regions=[OCRTextRegion("Visible words", [[1.0, 2.0], [8.0, 2.0], [8.0, 5.0], [1.0, 5.0]], 0.91)] if ocr else [],
        model_name="RapidOCR test",
        processing_status="succeeded" if ocr else "no_text",
    )
    vision_result = VisionDescription(
        description="A sign on a wall" if vision else "",
        model_name="Florence test",
        task_performed="caption",
        processing_device="cpu",
        processing_status="succeeded" if vision else "empty",
    )
    return ImageEvidenceBuilder().build(processed, ocr_result, vision_result, content_id=content_id)


def make_embedder(model=None):
    return BGEEmbedder(model=model or DummyEmbeddingModel(), device="cpu")


def test_persists_shared_content_separate_evidence_and_embeddings(session):
    model = DummyEmbeddingModel()
    result = ImageIngestionService(session, make_embedder(model)).ingest(bundle())

    assert result.content_record.modality == "image"
    assert result.content_record.media_path == "image.png"
    assert len(result.evidence_records) == 2
    assert {record.evidence_type for record in result.evidence_records} == {"ocr", "visual_description"}
    assert len(result.embedding_records) == 2
    assert model.calls == [["Visible words", "A sign on a wall"]]
    assert all(record.content_id == result.content_record.content_id for record in result.evidence_records)
    assert {record.evidence_id for record in result.embedding_records} == {
        record.evidence_id for record in result.evidence_records
    }
    assert all(record.dimension == 768 for record in result.embedding_records)
    assert all(np.linalg.norm(record.values) == pytest.approx(1.0) for record in result.embedding_records)

    stored_content = session.get(ContentRecord, result.content_record.content_id)
    assert len(stored_content.evidence_records) == 2
    for evidence in stored_content.evidence_records:
        assert evidence.embedding is not None
        assert evidence.embedding.evidence_id == evidence.evidence_id
    ocr = next(record for record in result.evidence_records if record.evidence_type == "ocr")
    visual = next(record for record in result.evidence_records if record.evidence_type == "visual_description")
    assert ocr.ocr_text == "Visible words" and ocr.visual_description is None
    assert visual.visual_description == "A sign on a wall" and visual.ocr_text is None
    assert ocr.processing_model == "RapidOCR test"
    assert visual.processing_model == "Florence test"


@pytest.mark.parametrize(
    ("ocr", "vision", "expected_type"),
    [(True, False, "ocr"), (False, True, "visual_description")],
)
def test_persists_one_modality_without_creating_other_evidence(session, ocr, vision, expected_type):
    result = ImageIngestionService(session, make_embedder()).ingest(bundle(ocr=ocr, vision=vision))

    assert len(result.evidence_records) == 1
    assert result.evidence_records[0].evidence_type == expected_type
    assert len(result.embedding_records) == 1
    assert result.embedding_records[0].evidence_id == result.evidence_records[0].evidence_id


def test_empty_bundle_persists_content_without_loading_or_calling_embedder(session):
    model = DummyEmbeddingModel()
    result = ImageIngestionService(session, make_embedder(model)).ingest(bundle(ocr=False, vision=False))

    assert result.content_record is not None
    assert result.evidence_records == []
    assert result.embedding_records == []
    assert model.calls == []
    assert session.scalar(select(func.count()).select_from(ContentRecord)) == 1
    assert session.scalar(select(func.count()).select_from(EmbeddingRecord)) == 0


def test_empty_evidence_is_persisted_without_embedding(session):
    image_bundle = bundle(ocr=False, vision=False)
    # Exercise defensive handling for malformed legacy/in-memory records;
    # normal EvidenceRecord validation and M6.4 output reject empty text.
    from backend.schemas import EvidenceRecord

    empty_record = EvidenceRecord.model_construct(
        evidence_id="empty-evidence",
        content_id=image_bundle.content_record.content_id,
        modality="image",
        evidence_type="ocr",
        extracted_content="   ",
        processing_status="succeeded",
    )
    image_bundle = type(image_bundle)(image_bundle.content_record, [empty_record])
    model = DummyEmbeddingModel()

    result = ImageIngestionService(session, make_embedder(model)).ingest(image_bundle)

    assert len(result.evidence_records) == 1
    assert result.embedding_records == []
    assert model.calls == []
    assert session.scalar(select(func.count()).select_from(EmbeddingRecord)) == 0


@pytest.mark.parametrize(
    "invalid_vectors, message",
    [
        (np.zeros((1, 767), dtype=np.float32), "shape"),
        (np.ones((1, 768), dtype=np.float32), "normalized"),
    ],
)
def test_rejects_bad_embedding_dimension_or_normalization(session, invalid_vectors, message):
    class InvalidEmbedder:
        model_name = "test-embedder"

        def encode(self, texts):
            return invalid_vectors

    with pytest.raises(ValueError, match=message):
        ImageIngestionService(session, InvalidEmbedder()).ingest(bundle(ocr=True, vision=False))

    assert session.scalar(select(func.count()).select_from(ContentRecord)) == 0


def test_duplicate_processing_is_idempotent_for_stable_ids(session):
    source_bundle = bundle()
    service = ImageIngestionService(session, make_embedder())

    first = service.ingest(source_bundle)
    second = service.ingest(source_bundle)

    assert first.content_record.content_id == second.content_record.content_id
    assert [item.evidence_id for item in first.evidence_records] == [
        item.evidence_id for item in second.evidence_records
    ]
    assert [item.embedding_id for item in first.embedding_records] == [
        item.embedding_id for item in second.embedding_records
    ]
    assert session.scalar(select(func.count()).select_from(ContentRecord)) == 1
    assert session.scalar(select(func.count()).select_from(EvidenceRecordModel)) == 2
    assert session.scalar(select(func.count()).select_from(EmbeddingRecord)) == 2


def test_database_failure_rolls_back_content_evidence_and_embeddings(session, monkeypatch):
    def fail_after_evidence(self, *args, **kwargs):
        raise RuntimeError("simulated embedding persistence failure")

    monkeypatch.setattr(TruthLensRepository, "save_embedding", fail_after_evidence)

    with pytest.raises(RuntimeError, match="simulated embedding persistence failure"):
        ImageIngestionService(session, make_embedder()).ingest(bundle())

    assert session.scalar(select(func.count()).select_from(ContentRecord)) == 0
    assert session.scalar(select(func.count()).select_from(EvidenceRecordModel)) == 0
    assert session.scalar(select(func.count()).select_from(EmbeddingRecord)) == 0


TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")
pytestmark_postgres = pytest.mark.skipif(
    not TEST_DATABASE_URL, reason="TEST_DATABASE_URL is not configured"
)


@pytestmark_postgres
def test_postgres_retrieves_ocr_and_visual_description_evidence():
    """Verify real BGE + pgvector retrieval of image-derived evidence."""
    from backend.database.connection import make_engine

    engine = make_engine(TEST_DATABASE_URL)
    suffix = uuid.uuid4().hex

    try:
        with engine.connect() as connection:
            required = {"content_records", "evidence_records", "embeddings"}
            if not required.issubset(set(inspect(connection).get_table_names())):
                pytest.skip("TruthLens tables are not initialized")

            extension = connection.execute(text(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            )).scalar_one_or_none()
            if extension is None:
                pytest.skip("pgvector is not enabled")

            connection.commit()
            transaction = connection.begin()
            session = Session(
                bind=connection,
                expire_on_commit=False,
                join_transaction_mode="create_savepoint",
            )

            try:
                # Use the actual BGE model, not the dummy test embedder.
                embedder = BGEEmbedder()
                image_bundle = bundle(content_id=f"retrieval-{suffix}")

                ingested = ImageIngestionService(
                    session, embedder
                ).ingest(image_bundle)

                assert len(ingested.embedding_records) == 2

                # Query using a real BGE vector and PostgreSQL pgvector.
                query_vector = embedder.encode_one(
                    "Visible words and a sign on a wall"
                )

                results = TruthLensRepository(session).semantic_search(
                    query_vector,
                    top_k=100,
                    modality="image",
                    model_name=embedder.model_name,
                    include_provenance=True,
                )

                target_ids = {
                    item.evidence_id for item in ingested.evidence_records
                }
                retrieved = [
                    item for item in results
                    if item["evidence_id"] in target_ids
                ]

                assert {item["evidence_type"] for item in retrieved} == {
                    "ocr", "visual_description"
                }
                assert all(item["modality"] == "image" for item in retrieved)
                assert all(item["processing_model"] for item in retrieved)
                assert all(item["metadata"] is not None for item in retrieved)

            finally:
                session.close()
                transaction.rollback()

    finally:
        engine.dispose()
