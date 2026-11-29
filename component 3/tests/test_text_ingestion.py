import numpy as np
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from backend.database.models import Base, ContentRecord, EmbeddingRecord, EvidenceRecordModel
from backend.database.repository import TruthLensRepository
from backend.embeddings.embedder import BGEEmbedder
from backend.embeddings.embedder import get_default_embedder
from backend.processors.image_ingestion import ImageIngestionService
from backend.processors.text_ingestion import TextIngestionService
from backend.schemas import C3Input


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


def text_item(**overrides):
    values = {
        "content_id": "article-1",
        "dataset_id": "dataset-1",
        "input_source": "url",
        "modality": "text",
        "content": "The original article says the bridge reopened on Monday. A second source confirms the date.",
        "source_url": "https://source.test/article",
        "prediction": "Real",
        "ground_truth": "false",
        "metadata": {"publisher": "Example News"},
    }
    values.update(overrides)
    return C3Input(**values)


def make_embedder(model=None):
    return BGEEmbedder(model=model or DummyEmbeddingModel(), device="cpu")


def test_persists_text_chunks_embeddings_and_separate_labels(session):
    model = DummyEmbeddingModel()
    result = TextIngestionService(session, make_embedder(model)).ingest(
        text_item(), chunk_size=50, chunk_overlap=5
    )

    assert result.content_record.content_id == "article-1"
    assert result.content_record.content == text_item().content
    assert result.content_record.ground_truth == "false"
    assert result.content_record.prediction == "Real"
    assert result.content_record.dataset_id == "dataset-1"
    assert len(result.evidence_records) == 2
    assert len(result.embedding_records) == 2
    assert model.calls == [[record.extracted_content for record in result.evidence_records]]
    assert all(record.content_id == "article-1" for record in result.evidence_records)
    assert all(record.dataset_id == "dataset-1" for record in result.evidence_records)
    assert all(record.source_url == "https://source.test/article" for record in result.evidence_records)
    assert all(record.evidence_type == "text" for record in result.evidence_records)
    assert all(record.modality == "text" for record in result.evidence_records)
    assert all(record.dimension == 768 for record in result.embedding_records)
    assert all(record.model_name == "BAAI/bge-base-en-v1.5" for record in result.embedding_records)
    assert all(np.linalg.norm(record.values) == pytest.approx(1.0) for record in result.embedding_records)
    assert all("ground_truth" not in record.metadata_json for record in result.evidence_records)

    stored = session.get(ContentRecord, "article-1")
    assert len(stored.evidence_records) == 2
    assert stored.source_url == "https://source.test/article"


def test_text_ingestion_is_idempotent_for_unchanged_content(session):
    service = TextIngestionService(session, make_embedder())

    first = service.ingest(text_item(), chunk_size=50, chunk_overlap=5)
    second = service.ingest(text_item(), chunk_size=50, chunk_overlap=5)

    assert [row.evidence_id for row in first.evidence_records] == [
        row.evidence_id for row in second.evidence_records
    ]
    assert [row.embedding_id for row in first.embedding_records] == [
        row.embedding_id for row in second.embedding_records
    ]
    assert session.scalar(select(func.count()).select_from(ContentRecord)) == 1
    assert session.scalar(select(func.count()).select_from(EvidenceRecordModel)) == 2
    assert session.scalar(select(func.count()).select_from(EmbeddingRecord)) == 2


def test_reingestion_removes_stale_chunks_and_vectors_without_touching_other_content(session):
    service = TextIngestionService(session, make_embedder())
    initial_text = (
        "This is the opening stable sentence. "
        "This obsolete paragraph should disappear from the current source evidence."
    )
    initial = service.ingest(
        text_item(content=initial_text), chunk_size=40, chunk_overlap=0
    )
    unrelated = service.ingest(
        text_item(
            content_id="unrelated-article",
            content="This unrelated article remains searchable.",
            source_url="https://source.test/unrelated",
            prediction=None,
            ground_truth=None,
        ),
        chunk_size=100,
        chunk_overlap=0,
    )
    updated = service.ingest(
        text_item(content="This is the opening stable sentence."),
        chunk_size=40,
        chunk_overlap=0,
    )

    initial_ids = {record.evidence_id for record in initial.evidence_records}
    updated_ids = {record.evidence_id for record in updated.evidence_records}
    unrelated_ids = {record.evidence_id for record in unrelated.evidence_records}
    assert updated_ids < initial_ids
    assert session.scalar(
        select(func.count()).select_from(EvidenceRecordModel).where(
            EvidenceRecordModel.content_id == "article-1",
            EvidenceRecordModel.modality == "text",
        )
    ) == len(updated_ids)
    assert session.scalar(
        select(func.count()).select_from(EmbeddingRecord).where(
            EmbeddingRecord.evidence_id.in_(initial_ids - updated_ids)
        )
    ) == 0
    remaining_unrelated = set(session.scalars(
        select(EvidenceRecordModel.evidence_id).where(
            EvidenceRecordModel.content_id == "unrelated-article"
        )
    ).all())
    assert remaining_unrelated == unrelated_ids


def test_stale_evidence_deletion_rolls_back_with_reingestion(session, monkeypatch):
    service = TextIngestionService(session, make_embedder())
    initial = service.ingest(
        text_item(content="Original passage remains if the update fails."),
        chunk_size=100,
        chunk_overlap=0,
    )
    original_ids = {record.evidence_id for record in initial.evidence_records}
    delete_stale = TruthLensRepository.delete_stale_evidence

    def delete_then_fail(repository, *args, **kwargs):
        delete_stale(repository, *args, **kwargs)
        raise RuntimeError("failure after stale evidence deletion")

    monkeypatch.setattr(TruthLensRepository, "delete_stale_evidence", delete_then_fail)
    with pytest.raises(RuntimeError, match="after stale evidence deletion"):
        service.ingest(
            text_item(content="Replacement source text."),
            chunk_size=100,
            chunk_overlap=0,
        )

    stored = session.get(ContentRecord, "article-1")
    assert stored.content == "Original passage remains if the update fails."
    assert set(session.scalars(
        select(EvidenceRecordModel.evidence_id).where(
            EvidenceRecordModel.content_id == "article-1"
        )
    ).all()) == original_ids
    assert session.scalar(select(func.count()).select_from(EmbeddingRecord)) == len(original_ids)


def test_ingestion_uses_savepoint_inside_caller_transaction(session):
    service = TextIngestionService(session, make_embedder())

    with session.begin():
        result = service.ingest(text_item(), chunk_size=50, chunk_overlap=5)
        assert session.in_transaction()
        assert len(result.evidence_records) == 2

    assert session.scalar(select(func.count()).select_from(ContentRecord)) == 1
    assert session.scalar(select(func.count()).select_from(EvidenceRecordModel)) == 2


def test_ingestion_respects_caller_transaction_rollback(session):
    service = TextIngestionService(session, make_embedder())

    with pytest.raises(RuntimeError, match="caller rollback"):
        with session.begin():
            service.ingest(text_item())
            raise RuntimeError("caller rollback")

    assert session.scalar(select(func.count()).select_from(ContentRecord)) == 0
    assert session.scalar(select(func.count()).select_from(EvidenceRecordModel)) == 0
    assert session.scalar(select(func.count()).select_from(EmbeddingRecord)) == 0


def test_failed_ingestion_rolls_back_its_savepoint_inside_active_transaction(
    session, monkeypatch
):
    def fail_during_embedding_save(self, *args, **kwargs):
        raise RuntimeError("savepoint rollback")

    monkeypatch.setattr(TruthLensRepository, "save_embedding", fail_during_embedding_save)
    with session.begin():
        with pytest.raises(RuntimeError, match="savepoint rollback"):
            TextIngestionService(session, make_embedder()).ingest(text_item())
        assert session.in_transaction()
        assert session.scalar(select(func.count()).select_from(ContentRecord)) == 0
        assert session.scalar(select(func.count()).select_from(EvidenceRecordModel)) == 0

    assert session.scalar(select(func.count()).select_from(ContentRecord)) == 0


def test_text_and_image_services_share_the_default_embedder(session):
    get_default_embedder.cache_clear()
    text_service = TextIngestionService(session)
    image_service = ImageIngestionService(session)

    assert text_service.embedder is image_service.embedder is get_default_embedder()
    assert text_service.embedder._model is None
    get_default_embedder.cache_clear()


def test_text_ingestion_rolls_back_content_evidence_and_embeddings(session, monkeypatch):
    def fail_during_embedding_save(self, *args, **kwargs):
        raise RuntimeError("simulated database failure")

    monkeypatch.setattr(TruthLensRepository, "save_embedding", fail_during_embedding_save)

    with pytest.raises(RuntimeError, match="simulated database failure"):
        TextIngestionService(session, make_embedder()).ingest(
            text_item(), chunk_size=50, chunk_overlap=5
        )

    assert session.scalar(select(func.count()).select_from(ContentRecord)) == 0
    assert session.scalar(select(func.count()).select_from(EvidenceRecordModel)) == 0
    assert session.scalar(select(func.count()).select_from(EmbeddingRecord)) == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"modality": "image"},
        {"content": "   ", "media_path": "empty.txt"},
    ],
)
def test_rejects_non_text_or_empty_source(kwargs, session):
    service = TextIngestionService(session, make_embedder())
    item = text_item(**kwargs)

    with pytest.raises(ValueError):
        service.ingest(item)


@pytest.mark.parametrize(
    ("vector", "message"),
    [
        (np.eye(1, 12, 0, dtype=np.float32)[0], "shape"),
        (np.ones(768, dtype=np.float32), "normalized"),
        (np.asarray([float("nan")] + [0.0] * 767, dtype=np.float32), "non-finite"),
    ],
)
def test_rejects_invalid_embedding_output(session, vector, message):
    class InvalidEmbedder:
        model_name = "BAAI/bge-base-en-v1.5"

        def encode(self, texts):
            return np.tile(vector, (len(texts), 1))

    service = TextIngestionService(session, InvalidEmbedder())
    with pytest.raises(ValueError, match=message):
        service.ingest(text_item())

