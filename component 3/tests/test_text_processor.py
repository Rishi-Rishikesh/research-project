import pytest
from pydantic import ValidationError

from backend.processors.text_processor import clean_text, chunk_text, process_text_input
from backend.schemas import C3Input


def make_chunks(text, **kwargs):
    return chunk_text(text, content_id="C1", dataset_id="D1", **kwargs)


def test_normal_text_and_metadata_preserved():
    chunks = make_chunks(" Hello,   world!\nDate: 2026-11-23.", source_url="https://example.org", metadata={"source": "news"})
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk["chunk_text"] == "Hello, world! Date: 2026-11-23."
    assert chunk["original_content"].startswith(" Hello")
    assert chunk["content_id"] == "C1" and chunk["dataset_id"] == "D1"
    assert chunk["source_url"] == "https://example.org"
    assert chunk["metadata"] == {"source": "news"}
    assert chunk["chunk_index"] == 0


@pytest.mark.parametrize("value", [None, "", " \n\t "])
def test_empty_and_none_return_no_chunks(value):
    assert make_chunks(value) == []
    assert clean_text(value) == ""


def test_reject_non_string_text():
    with pytest.raises(TypeError):
        clean_text(42)


def test_short_text_is_one_nonempty_chunk():
    chunks = make_chunks("Short claim.", chunk_size=30, chunk_overlap=3)
    assert [c["chunk_text"] for c in chunks] == ["Short claim."]


def test_long_text_chunks_and_preserves_sentence_boundaries():
    text = "First sentence ends. Second sentence ends! Third sentence ends?"
    chunks = make_chunks(text, chunk_size=25, chunk_overlap=0)
    assert len(chunks) > 1
    assert all(0 < len(c["chunk_text"]) <= 25 for c in chunks)
    assert "First sentence ends." in chunks[0]["chunk_text"]


def test_unicode_is_preserved():
    text = "??,??! Café naïve — ?? ????"
    assert clean_text(text) == text
    assert make_chunks(text)[0]["chunk_text"] == text


def test_overlap_carries_previous_chunk_tail():
    chunks = make_chunks("Alpha beta gamma. Delta epsilon zeta.", chunk_size=30, chunk_overlap=6)
    assert len(chunks) >= 2
    assert chunks[1]["chunk_text"].startswith(chunks[0]["chunk_text"][-6:].strip())


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, 11), (10, -1), (True, 0)])
def test_invalid_chunk_settings(size, overlap):
    with pytest.raises(ValueError):
        make_chunks("Some text.", chunk_size=size, chunk_overlap=overlap)


def test_stable_chunk_ids():
    assert make_chunks("Stable claim.") == make_chunks("Stable claim.")


def test_no_empty_chunks():
    chunks = make_chunks("One.   Two.\n\nThree.", chunk_size=7, chunk_overlap=1)
    assert chunks and all(c["chunk_text"].strip() for c in chunks)


def test_process_c3_input_reuses_schema_metadata():
    item = C3Input(content_id="X7", dataset_id="DATA", input_source="dataset", content="A claim.", metadata={"k": "v"})
    chunk = process_text_input(item)[0]
    assert (chunk["content_id"], chunk["dataset_id"], chunk["metadata"]) == ("X7", "DATA", {"k": "v"})


