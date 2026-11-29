import numpy as np
import pytest

from backend.embeddings.embedder import BGEEmbedder


class DummyModel:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        return np.asarray([[3.0, 4.0] for _ in texts], dtype=np.float32)


def test_single_embedding_normalized_and_model_reused():
    model = DummyModel()
    embedder = BGEEmbedder(model=model, device="cpu")
    np.testing.assert_allclose(embedder.encode_one("claim"), [0.6, 0.8])
    embedder.encode_one("another")
    assert len(model.calls) == 2
    assert model.calls[0][1]["normalize_embeddings"] is True


def test_batch_embeddings_and_chunk_metadata():
    embedder = BGEEmbedder(model=DummyModel())
    chunks = [
        {"chunk_id": "a", "chunk_text": "one", "dataset_id": "d"},
        {"chunk_id": "b", "chunk_text": "two", "dataset_id": "d"},
    ]
    embedded = embedder.embed_chunks(chunks, batch_size=2)
    assert [x["chunk_id"] for x in embedded] == ["a", "b"]
    assert embedded[0]["dataset_id"] == "d"
    assert embedded[0]["embedding"].dtype == np.float32
    assert len(embedder.encode(["one", "two"])) == 2


@pytest.mark.parametrize("texts", [[], ["ok", " "]])
def test_rejects_empty_texts(texts):
    with pytest.raises(ValueError):
        BGEEmbedder(model=DummyModel()).encode(texts)


def test_rejects_invalid_types_and_batch_size():
    embedder = BGEEmbedder(model=DummyModel())
    with pytest.raises(TypeError):
        embedder.encode(["ok", None])
    with pytest.raises(ValueError):
        embedder.encode("ok", batch_size=0)


def test_empty_chunk_batch_does_not_load_model():
    embedder = BGEEmbedder()
    assert embedder.embed_chunks([]) == []
    assert embedder._model is None
