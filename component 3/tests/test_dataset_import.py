import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from backend.database.models import Base, ContentRecord
from backend.datasets.csv_import import DatasetImportError, import_csv_dataset


@pytest.fixture
def session():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as value:
        yield value
    engine.dispose()


def test_csv_import_preserves_original_fields_and_stores_label_as_ground_truth(session):
    raw = b"statement,label,speaker\nA checked claim,false,Reporter\n"
    result = import_csv_dataset(session, "claims.csv", raw)
    session.commit()

    record = session.scalar(select(ContentRecord))
    assert result.row_count == 1
    assert record.content == "A checked claim"
    assert record.ground_truth == "false"
    assert record.prediction is None
    assert record.metadata_json["original_fields"] == {
        "statement": "A checked claim", "label": "false", "speaker": "Reporter"
    }
    assert record.metadata_json["csv_row"] == 2


def test_csv_import_counts_duplicate_and_blank_rows_without_dropping_distinct_labels(session):
    raw = (
        b"text,label\nClaim,real\nClaim,real\nClaim,false\n ,real\n"
    )
    result = import_csv_dataset(session, "claims.csv", raw)
    session.commit()
    records = list(session.scalars(select(ContentRecord)).all())
    assert result.row_count == 2
    assert result.duplicate_rows == 1
    assert result.skipped_rows == 1
    assert {row.ground_truth for row in records} == {"real", "false"}
    assert all(row.prediction is None for row in records)


@pytest.mark.parametrize("raw", [
    b"label\nfalse\n",
    b"statement,label\n",
    b"statement,label\nA,real,unexpected\n",
    b"\xff",
])
def test_csv_import_rejects_unsupported_or_malformed_input(session, raw):
    with pytest.raises(DatasetImportError):
        import_csv_dataset(session, "bad.csv", raw)


def test_reupload_is_idempotent_for_identical_file(session):
    raw = b"statement,label\nSame post,real\n"
    first = import_csv_dataset(session, "claims.csv", raw)
    second = import_csv_dataset(session, "claims.csv", raw)
    session.commit()
    records = list(session.scalars(select(ContentRecord)).all())
    assert first.dataset_id == second.dataset_id
    assert len(records) == 1
