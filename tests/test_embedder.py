import hashlib
import math

from app.rag.embedder import QUERY_PREFIX, EmbeddingService

DIM = 512


class FakeBackend:
    model_name = "fake-model"
    dimension = DIM

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode()).digest()
            vectors.append(
                [((digest[i % len(digest)] - 127.5) / 127.5) for i in range(DIM)]
            )
        return vectors


def make_service() -> tuple[EmbeddingService, FakeBackend]:
    backend = FakeBackend()
    return EmbeddingService(backend, batch_size=2), backend


def test_dimension_and_normalization() -> None:
    service, _ = make_service()
    vector = service.embed_query("你好")
    assert len(vector) == DIM
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-9)


def test_same_text_is_cached() -> None:
    service, backend = make_service()
    first = service.embed_documents(["同一段文本"])
    second = service.embed_documents(["同一段文本"])
    assert first == second
    assert len(backend.calls) == 1


def test_batch_matches_single() -> None:
    texts = ["甲", "乙", "丙"]
    batch_service, _ = make_service()
    batch = batch_service.embed_documents(texts)

    single_service, _ = make_service()
    singles = [single_service.embed_documents([text])[0] for text in texts]
    assert batch == singles


def test_duplicate_texts_deduplicated() -> None:
    service, backend = make_service()
    vectors = service.embed_documents(["重复", "重复"])
    assert vectors[0] == vectors[1]
    assert backend.calls == [["重复"]]


def test_query_uses_prefix_but_document_does_not() -> None:
    service, backend = make_service()
    service.embed_query("问题")
    assert backend.calls[-1] == [QUERY_PREFIX + "问题"]

    service.embed_documents(["问题"])
    assert backend.calls[-1] == ["问题"]
    assert service.embed_query("问题") != service.embed_documents(["问题"])[0]


def test_empty_documents_returns_empty() -> None:
    service, backend = make_service()
    assert service.embed_documents([]) == []
    assert backend.calls == []
