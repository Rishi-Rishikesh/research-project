"""Opt-in PostgreSQL checks. Set TEST_DATABASE_URL to a dedicated test DB."""

import os
import uuid

import numpy as np
import pytest
from sqlalchemy import text
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from backend.chatbot.citations import CitationResolutionService
from backend.chatbot.service import ConversationService
from backend.database.conversation_repository import SQLAlchemyConversationStore
from backend.database.connection import make_engine
from backend.database.models import AnalysisModel, Base, ChatTurnModel, ConversationModel
from backend.database.repository import TruthLensRepository
from backend.embeddings.embedder import BGEEmbedder
from backend.processors.text_ingestion import TextIngestionService
from backend.schemas import C3Input


URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not configured")


class FixedBGEEmbedder:
    model_name = BGEEmbedder.MODEL_NAME

    def encode(self, texts):
        vectors = np.zeros((len(texts), 768), dtype=np.float32)
        vectors[:, 0] = 1.0
        return vectors


def test_postgres_pgvector_schema_and_transactional_round_trip():
    engine = make_engine(URL)
    try:
        with engine.connect() as connection:
            # Read-only extension availability probe; no schema/data changes.
            extension = connection.execute(text(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            )).scalar_one_or_none()
            if extension is None:
                pytest.skip("pgvector is not enabled in TEST_DATABASE_URL database")
            dimension = connection.execute(text(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = to_regclass('public.embeddings') AND attname = 'values'"
            )).scalar_one_or_none()
            if dimension is None:
                pytest.skip("embeddings table is not initialized in TEST_DATABASE_URL database")
            assert dimension == 768

            # All probe rows are uniquely identified and live inside one
            # savepoint, so rollback removes the complete FK-linked fixture.
            transaction = connection.begin_nested()
            suffix = uuid.uuid4().hex
            content_id = f"probe-c-{suffix}"
            evidence_id = f"probe-e-{suffix}"
            embedding_id = f"probe-{suffix}"
            vector = np.zeros(768, dtype=np.float32)
            vector[0] = 1
            connection.execute(text(
                "INSERT INTO public.content_records "
                "(content_id, input_source, modality, media_path, metadata) "
                "VALUES (:content, 'c1_c2', 'image', 'probe.png', CAST(:metadata AS json))"
            ), {"content": content_id, "metadata": "{}"})
            connection.execute(text(
                "INSERT INTO public.evidence_records "
                "(evidence_id, content_id, modality, evidence_type, extracted_content, "
                "processing_status, metadata) "
                "VALUES (:evidence, :content, 'image', 'ocr', 'probe text', 'succeeded', "
                "CAST(:metadata AS json))"
            ), {"evidence": evidence_id, "content": content_id, "metadata": "{}"})
            connection.execute(text(
                "INSERT INTO public.embeddings "
                "(embedding_id, evidence_id, model_name, dimension, values) "
                "VALUES (:id, :evidence, :model, 768, CAST(:vector AS vector))"
            ), {"id": embedding_id, "evidence": evidence_id,
                "model": "test-probe", "vector": "[" + ",".join(map(str, vector.tolist())) + "]"})
            stored = connection.execute(text(
                "SELECT vector_dims(values), values::text FROM public.embeddings WHERE embedding_id=:id"
            ), {"id": embedding_id}).one()
            assert stored[0] == 768
            assert stored[1].startswith("[1,")
            transaction.rollback()
    finally:
        engine.dispose()


def test_postgres_semantic_search_returns_nearest_evidence():
    """Exercise real pgvector ordering and evidence joins in a rolled-back transaction."""
    engine = make_engine(URL)
    try:
        with engine.connect() as connection:
            extension = connection.execute(text(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            )).scalar_one_or_none()
            if extension is None:
                pytest.skip("pgvector is not enabled in TEST_DATABASE_URL database")
            required = {"datasets", "content_records", "evidence_records", "embeddings"}
            if not required.issubset(set(inspect(connection).get_table_names())):
                pytest.skip("TruthLens tables are not initialized in TEST_DATABASE_URL database")

            connection.commit()
            transaction = connection.begin()
            session = Session(bind=connection, expire_on_commit=False, join_transaction_mode="create_savepoint")
            suffix = uuid.uuid4().hex
            dataset_id = f"search-ds-{suffix}"
            vector = np.zeros(768, dtype=np.float32)
            vector[0] = 1.0
            near = vector.copy()
            near[1] = 0.1
            near /= np.linalg.norm(near)
            try:
                repo = TruthLensRepository(session)
                repo.save_dataset(dataset_id, "semantic search integration probe")
                for index, item_vector in enumerate((near, np.eye(1, 768, 1, dtype=np.float32)[0])):
                    content_id = f"search-c-{suffix}-{index}"
                    evidence_id = f"search-e-{suffix}-{index}"
                    repo.save_content({
                        "content_id": content_id, "dataset_id": dataset_id,
                        "input_source": "dataset", "modality": "text", "content": "probe",
                    })
                    repo.save_evidence({
                        "evidence_id": evidence_id, "content_id": content_id,
                        "dataset_id": dataset_id, "modality": "text", "evidence_type": "text",
                        "extracted_content": f"probe evidence {index}", "processing_status": "succeeded",
                    })
                    repo.save_embedding(
                        f"search-em-{suffix}-{index}", evidence_id, "integration-test", item_vector
                    )
                session.flush()

                results = repo.semantic_search(
                    vector, top_k=2, dataset_id=dataset_id, modality="text",
                    model_name="integration-test",
                )

                assert [item["extracted_content"] for item in results] == [
                    "probe evidence 0", "probe evidence 1"
                ]
                assert results[0]["cosine_distance"] < results[1]["cosine_distance"]
                assert results[0]["similarity"] == pytest.approx(1 - results[0]["cosine_distance"])
                assert all(item["dataset_id"] == dataset_id for item in results)
            finally:
                session.close()
                transaction.rollback()
    finally:
        engine.dispose()


def test_postgres_retrieves_text_ocr_and_visual_evidence_with_provenance():
    """Exercise mixed image/text retrieval and modality filters in a rollback."""
    engine = make_engine(URL)
    try:
        with engine.connect() as connection:
            extension = connection.execute(text(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            )).scalar_one_or_none()
            if extension is None:
                pytest.skip("pgvector is not enabled in TEST_DATABASE_URL database")
            required = {"datasets", "content_records", "evidence_records", "embeddings"}
            if not required.issubset(set(inspect(connection).get_table_names())):
                pytest.skip("TruthLens tables are not initialized in TEST_DATABASE_URL database")

            connection.commit()
            transaction = connection.begin()
            session = Session(bind=connection, expire_on_commit=False, join_transaction_mode="create_savepoint")
            suffix = uuid.uuid4().hex
            dataset_id = f"mixed-search-{suffix}"
            query = np.zeros(768, dtype=np.float32)
            query[0] = 1.0
            vectors = []
            for similarity in (1.0, 0.8, 0.6):
                vector = np.zeros(768, dtype=np.float32)
                vector[0] = similarity
                vector[1] = np.sqrt(1.0 - similarity**2)
                vectors.append(vector)
            items = [
                ("text", "text", "Text fact-check evidence", "text-model", {"origin": "article"}),
                ("image", "ocr", "OCR reads: SALE TODAY", "RapidOCR", {"regions": 1}),
                ("image", "visual_description", "A red sale sign in a shop", "Florence-2", {
                    "is_ai_generated": True, "is_verified": False, "task_performed": "caption",
                }),
            ]
            try:
                repo = TruthLensRepository(session)
                repo.save_dataset(dataset_id, "rolled-back mixed-modality retrieval probe")
                for index, (modality, evidence_type, value, model_name, metadata) in enumerate(items):
                    content_id = f"mixed-content-{suffix}-{index}"
                    evidence_id = f"mixed-evidence-{suffix}-{index}"
                    repo.save_content({
                        "content_id": content_id,
                        "dataset_id": dataset_id,
                        "input_source": "dataset",
                        "modality": modality,
                        "content": value,
                    })
                    repo.save_evidence({
                        "evidence_id": evidence_id,
                        "content_id": content_id,
                        "dataset_id": dataset_id,
                        "modality": modality,
                        "evidence_type": evidence_type,
                        "extracted_content": value,
                        "source_url": f"https://source.test/{index}",
                        "media_path": "source.png" if modality == "image" else None,
                        "media_id": f"media-{index}" if modality == "image" else None,
                        "processing_model": model_name,
                        "processing_status": "succeeded",
                        "metadata": metadata,
                    })
                    repo.save_embedding(
                        f"mixed-embedding-{suffix}-{index}", evidence_id,
                        "integration-test", vectors[index],
                    )
                other_content_id = f"mixed-content-{suffix}-other-model"
                other_evidence_id = f"mixed-evidence-{suffix}-other-model"
                repo.save_content({
                    "content_id": other_content_id,
                    "dataset_id": dataset_id,
                    "input_source": "dataset",
                    "modality": "text",
                    "content": "incompatible embedding model distractor",
                })
                repo.save_evidence({
                    "evidence_id": other_evidence_id,
                    "content_id": other_content_id,
                    "dataset_id": dataset_id,
                    "modality": "text",
                    "evidence_type": "text",
                    "extracted_content": "incompatible embedding model distractor",
                    "processing_status": "succeeded",
                })
                repo.save_embedding(
                    f"mixed-embedding-{suffix}-other-model", other_evidence_id,
                    "different-model-same-dimension", query,
                )
                session.flush()

                mixed = repo.semantic_search(
                    query, top_k=3, dataset_id=dataset_id,
                    model_name="integration-test", include_provenance=True
                )
                image_only = repo.semantic_search(
                    query, top_k=3, dataset_id=dataset_id, modality="image",
                    model_name="integration-test", include_provenance=True,
                )
                text_only = repo.semantic_search(
                    query, top_k=3, dataset_id=dataset_id, modality="text",
                    model_name="integration-test", include_provenance=True,
                )

                assert [row["evidence_type"] for row in mixed] == [
                    "text", "ocr", "visual_description"
                ]
                assert [row["similarity"] for row in mixed] == sorted(
                    (row["similarity"] for row in mixed), reverse=True
                )
                assert [row["evidence_type"] for row in image_only] == [
                    "ocr", "visual_description"
                ]
                assert [row["evidence_type"] for row in text_only] == ["text"]
                caption = next(row for row in mixed if row["evidence_type"] == "visual_description")
                assert caption["processing_model"] == "Florence-2"
                assert caption["metadata"]["is_ai_generated"] is True
                assert caption["metadata"]["is_verified"] is False
                assert all("distance" in row and "similarity" in row for row in mixed)
                assert all("content_id" in row for row in mixed)
                assert all("processing_status" in row for row in mixed)
                assert next(row for row in image_only if row["evidence_type"] == "ocr")["media_id"] == "media-1"
                other_model_results = repo.semantic_search(
                    query, top_k=10, dataset_id=dataset_id,
                    model_name="different-model-same-dimension",
                )
                assert [row["evidence_id"] for row in other_model_results] == [
                    other_evidence_id
                ]
            finally:
                session.close()
                transaction.rollback()
    finally:
        engine.dispose()


def test_postgres_text_ingestion_is_semantically_retrievable():
    engine = make_engine(URL)
    try:
        with engine.connect() as connection:
            extension = connection.execute(text(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            )).scalar_one_or_none()
            if extension is None:
                pytest.skip("pgvector is not enabled in TEST_DATABASE_URL database")
            required = {"content_records", "evidence_records", "embeddings"}
            if not required.issubset(set(inspect(connection).get_table_names())):
                pytest.skip("TruthLens tables are not initialized in TEST_DATABASE_URL database")

            connection.commit()
            transaction = connection.begin()
            session = Session(bind=connection, expire_on_commit=False, join_transaction_mode="create_savepoint")
            content_id = f"text-ingestion-{uuid.uuid4().hex}"
            dataset_id = f"text-dataset-{uuid.uuid4().hex}"
            try:
                connection.execute(text(
                    "INSERT INTO public.datasets (dataset_id, name, provenance) "
                    "VALUES (:dataset_id, 'text ingestion integration probe', CAST('{}' AS json))"
                ), {"dataset_id": dataset_id})
                item = C3Input(
                    content_id=content_id,
                    dataset_id=dataset_id,
                    input_source="url",
                    modality="text",
                    content="A report says the city reopened the bridge on Monday.",
                    source_url="https://source.test/bridge",
                    ground_truth="false",
                    prediction="Real",
                )
                ingested = TextIngestionService(
                    session, FixedBGEEmbedder()
                ).ingest(item)
                query = np.zeros(768, dtype=np.float32)
                query[0] = 1.0
                results = TruthLensRepository(session).semantic_search(
                    query,
                    top_k=5,
                    dataset_id=dataset_id,
                    model_name=BGEEmbedder.MODEL_NAME,
                    include_provenance=True,
                )
                target_ids = {row.evidence_id for row in ingested.evidence_records}
                retrieved = [row for row in results if row["evidence_id"] in target_ids]

                assert len(retrieved) == len(ingested.evidence_records) == 1
                assert retrieved[0]["content_id"] == content_id
                assert retrieved[0]["source_url"] == "https://source.test/bridge"
                assert retrieved[0]["processing_status"] == "succeeded"
                assert ingested.content_record.ground_truth == "false"
                assert ingested.content_record.prediction == "Real"
            finally:
                session.close()
                transaction.rollback()
    finally:
        engine.dispose()


def test_postgres_conversation_citation_snapshot_round_trip():
    """Resolve historical citation data from PostgreSQL turn snapshots."""
    engine = make_engine(URL)
    conversation_tables = [AnalysisModel.__table__, ConversationModel.__table__, ChatTurnModel.__table__]
    created_tables = []
    try:
        existing_tables = set(inspect(engine).get_table_names())
        if "datasets" not in existing_tables:
            pytest.skip("datasets table is not initialized in TEST_DATABASE_URL database")
        created_tables = [table for table in conversation_tables if table.name not in existing_tables]
        if created_tables:
            # These are created only in the configured test database and
            # removed below if they were absent before this test.
            Base.metadata.create_all(engine, tables=created_tables)

        with engine.connect() as connection:
            connection.commit()
            transaction = connection.begin()
            session = Session(bind=connection, expire_on_commit=False, join_transaction_mode="create_savepoint")
            try:
                service = ConversationService(SQLAlchemyConversationStore(session))
                conversation = service.create_conversation()
                turn = service.add_assistant_response(
                    conversation.conversation_id,
                    "A supported historical answer.",
                    evidence_ids=["pg-citation-1", "pg-citation-2"],
                    evidence_snapshot=[
                        {
                            "evidence_id": "pg-citation-1",
                            "dataset_id": None,
                            "extracted_content": "Snapshot one.",
                            "source_url": "https://source.test/one",
                            "metadata": {"source_reference": "source-one"},
                        },
                        {
                            "evidence_id": "pg-citation-2",
                            "dataset_id": None,
                            "extracted_content": "Snapshot two.",
                            "source_url": "https://source.test/two",
                            "metadata": {"source_reference": "source-two"},
                        },
                    ],
                )
                session.flush()
                resolution = CitationResolutionService(service).resolve(
                    conversation.conversation_id, turn.turn_id, ["pg-citation-2", "pg-citation-1"]
                )

                assert resolution.resolution_status == "resolved"
                assert [item.evidence_id for item in resolution.citations] == [
                    "pg-citation-1", "pg-citation-2"
                ]
                assert [item.evidence_excerpt for item in resolution.citations] == [
                    "Snapshot one.", "Snapshot two."
                ]
                assert resolution.citations[0].source_identifier == "source-one"
            finally:
                session.close()
                transaction.rollback()
    finally:
        if created_tables:
            Base.metadata.drop_all(engine, tables=created_tables)
        engine.dispose()
