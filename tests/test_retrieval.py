import math
from collections.abc import Iterator
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import get_settings
from app.db import get_session_factory
from app.errors import AppError
from app.main import app
from app.models import KB, Chunk, Document, SearchIn
from app.services.retrieval import search_kb

pytestmark = pytest.mark.integration

USER_HEADERS = {"X-User-Id": "search-test-user"}
DIM = 512
QUERY_VECTOR = [1.0, 0.0] + [0.0] * 510


def _vector(cosine: float) -> list[float]:
    sine = math.sqrt(max(0.0, 1.0 - cosine * cosine))
    return [cosine, sine] + [0.0] * 510


class FakeQueryEmbedder:
    def __init__(self, vector: list[float] = QUERY_VECTOR) -> None:
        self.vector = vector
        self.queries: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return self.vector


class FailingEmbedder:
    def embed_query(self, query: str) -> list[float]:
        raise RuntimeError("embedding boom")


@pytest.fixture(scope="module", autouse=True)
def require_db() -> None:
    try:
        with psycopg.connect(
            get_settings().database_url.get_secret_value(), connect_timeout=3
        ):
            pass
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL 不可用，先执行 docker compose up -d：{exc}")


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture()
def created_kbs() -> Iterator[list[int]]:
    ids: list[int] = []
    yield ids
    session = get_session_factory()()
    try:
        for kb_id in ids:
            kb = session.get(KB, kb_id)
            if kb is not None:
                session.delete(kb)
        session.commit()
    finally:
        session.close()


def _create_kb(strict: bool = False, top_k: int = 5, min_score: float = 0.6) -> int:
    session = get_session_factory()()
    try:
        kb = KB(
            name=f"search-kb-{uuid4().hex[:8]}",
            strict=strict,
            top_k=top_k,
            min_score=min_score,
        )
        session.add(kb)
        session.commit()
        session.refresh(kb)
        return kb.id
    finally:
        session.close()


def _seed_chunks(kb_id: int, cosines: list[float]) -> int:
    session = get_session_factory()()
    try:
        document = Document(kb_id=kb_id, title="doc.txt", content="seed")
        session.add(document)
        session.flush()
        for index, cosine in enumerate(cosines):
            session.add(
                Chunk(
                    doc_id=document.id,
                    kb_id=kb_id,
                    content=f"chunk-{index}",
                    token_count=10,
                    embedding=_vector(cosine),
                )
            )
        session.commit()
        return document.id
    finally:
        session.close()


def _search(kb_id: int, payload: SearchIn, embedder=None):
    session = get_session_factory()()
    try:
        return search_kb(
            session,
            kb_id,
            payload,
            embedder=embedder or FakeQueryEmbedder(),
        )
    finally:
        session.close()


def test_search_in_rejects_blank_query() -> None:
    with pytest.raises(ValidationError):
        SearchIn(query="   ")


def test_search_in_rejects_bad_bounds() -> None:
    with pytest.raises(ValidationError):
        SearchIn(query="q", top_k=0)
    with pytest.raises(ValidationError):
        SearchIn(query="q", min_score=1.1)


def test_score_clamped_to_unit_range(created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    _seed_chunks(kb_id, [-1.0])

    result = _search(kb_id, SearchIn(query="q", min_score=0.0))

    assert len(result.hits) == 1
    assert 0.0 <= result.hits[0].score <= 1.0
    assert result.hits[0].score == 0.0


def test_search_returns_hits_sorted(created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    _seed_chunks(kb_id, [0.6, 1.0, 0.8])

    result = _search(kb_id, SearchIn(query="q", min_score=0.0))

    assert [hit.score for hit in result.hits] == pytest.approx([1.0, 0.8, 0.6])


def test_min_score_filters_hits(created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    _seed_chunks(kb_id, [1.0, 0.8, 0.4])

    result = _search(kb_id, SearchIn(query="q", min_score=0.7))

    assert [hit.score for hit in result.hits] == pytest.approx([1.0, 0.8])


def test_top_k_limits_hits(created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    _seed_chunks(kb_id, [1.0, 0.8, 0.6])

    result = _search(kb_id, SearchIn(query="q", top_k=2, min_score=0.0))

    assert [hit.score for hit in result.hits] == pytest.approx([1.0, 0.8])


def test_strict_no_hit_returns_refusal(created_kbs: list[int]) -> None:
    kb_id = _create_kb(strict=True)
    created_kbs.append(kb_id)
    _seed_chunks(kb_id, [0.0])

    result = _search(kb_id, SearchIn(query="q"))

    assert result.hits == []
    assert result.max_score is None
    assert result.has_evidence is False
    assert result.strict is True
    assert result.refusal == "当前知识库没有找到相关内容"


def test_non_strict_no_hit_has_no_refusal(created_kbs: list[int]) -> None:
    kb_id = _create_kb(strict=False)
    created_kbs.append(kb_id)
    _seed_chunks(kb_id, [0.0])

    result = _search(kb_id, SearchIn(query="q"))

    assert result.hits == []
    assert result.has_evidence is False
    assert result.refusal is None


def test_low_score_is_no_evidence(created_kbs: list[int]) -> None:
    kb_id = _create_kb(strict=True)
    created_kbs.append(kb_id)
    _seed_chunks(kb_id, [0.4])

    result = _search(kb_id, SearchIn(query="q", min_score=0.3))

    assert len(result.hits) == 1
    assert result.hits[0].score == pytest.approx(0.4, abs=1e-6)
    assert result.has_evidence is False
    assert result.refusal == "当前知识库没有找到相关内容"


def test_kb_not_found() -> None:
    session = get_session_factory()()
    try:
        with pytest.raises(AppError) as exc:
            search_kb(
                session,
                999999999,
                SearchIn(query="q"),
                embedder=FakeQueryEmbedder(),
            )
    finally:
        session.close()

    assert exc.value.code == "KB_NOT_FOUND"
    assert exc.value.status_code == 404


def test_api_search_success(
    client: TestClient, created_kbs: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    _seed_chunks(kb_id, [1.0])
    monkeypatch.setattr(
        "app.services.retrieval.get_embedding_service",
        lambda: FakeQueryEmbedder(),
    )

    resp = client.post(
        f"/api/kbs/{kb_id}/search",
        headers=USER_HEADERS,
        json={"query": "张伟负责哪个项目？"},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["has_evidence"] is True
    assert body["refusal"] is None
    assert body["hits"][0]["title"] == "doc.txt"
    assert body["hits"][0]["chunk_id"] > 0
    assert 0.0 <= body["hits"][0]["score"] <= 1.0


def test_api_search_validation(client: TestClient) -> None:
    resp = client.post(
        "/api/kbs/1/search",
        headers=USER_HEADERS,
        json={"query": "   "},
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "SYS_VALIDATION_ERROR"


def test_api_embedding_failure(
    client: TestClient, created_kbs: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    _seed_chunks(kb_id, [1.0])
    monkeypatch.setattr(
        "app.services.retrieval.get_embedding_service",
        lambda: FailingEmbedder(),
    )

    resp = client.post(
        f"/api/kbs/{kb_id}/search",
        headers=USER_HEADERS,
        json={"query": "q"},
    )

    assert resp.status_code == 500
    assert resp.json()["code"] == "RET_EMBED_FAILED"
