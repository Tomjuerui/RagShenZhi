from collections.abc import Iterator
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.db import get_session_factory
from app.main import app
from app.models import KB, Chunk, Document

pytestmark = pytest.mark.integration

USER_HEADERS = {"X-User-Id": "chunk-test-user"}
EMBEDDING = [1.0] + [0.0] * 511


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


def _create_kb() -> int:
    session = get_session_factory()()
    try:
        kb = KB(name=f"chunk-kb-{uuid4().hex[:8]}")
        session.add(kb)
        session.commit()
        session.refresh(kb)
        return kb.id
    finally:
        session.close()


def _create_document(kb_id: int) -> int:
    session = get_session_factory()()
    try:
        document = Document(kb_id=kb_id, title="doc.txt", content="seed")
        session.add(document)
        session.commit()
        session.refresh(document)
        return document.id
    finally:
        session.close()


def _seed_chunks(kb_id: int, count: int) -> tuple[int, list[int]]:
    session = get_session_factory()()
    try:
        document = Document(kb_id=kb_id, title="doc.txt", content="seed")
        session.add(document)
        session.flush()
        chunk_ids: list[int] = []
        for index in range(count):
            chunk = Chunk(
                doc_id=document.id,
                kb_id=kb_id,
                content=f"chunk-{index}",
                token_count=index + 1,
                hit_count=index % 3,
                embedding=EMBEDDING,
            )
            session.add(chunk)
            session.flush()
            chunk_ids.append(chunk.id)
        session.commit()
        return document.id, chunk_ids
    finally:
        session.close()


def _get_chunks(client: TestClient, doc_id: int, query: str = ""):
    return client.get(
        f"/api/documents/{doc_id}/chunks{query}",
        headers=USER_HEADERS,
    )


def test_chunks_empty(client: TestClient, created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id)

    resp = _get_chunks(client, doc_id)

    assert resp.status_code == 200
    body = resp.json()
    assert body == {"items": [], "total": 0, "page": 1, "size": 20}


def test_chunks_first_page(client: TestClient, created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id, chunk_ids = _seed_chunks(kb_id, 25)

    resp = _get_chunks(client, doc_id)

    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 25
    assert body["page"] == 1
    assert body["size"] == 20
    assert [item["chunk_id"] for item in body["items"]] == chunk_ids[:20]


def test_chunks_second_page(client: TestClient, created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id, chunk_ids = _seed_chunks(kb_id, 25)

    resp = _get_chunks(client, doc_id, "?page=2&size=20")

    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 25
    assert [item["chunk_id"] for item in body["items"]] == chunk_ids[20:]


def test_chunks_page_beyond_total(client: TestClient, created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id, _ = _seed_chunks(kb_id, 5)

    resp = _get_chunks(client, doc_id, "?page=99&size=20")

    assert resp.status_code == 200
    body = resp.json()
    assert body["items"] == []
    assert body["total"] == 5


def test_chunks_fields(client: TestClient, created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id, chunk_ids = _seed_chunks(kb_id, 1)

    resp = _get_chunks(client, doc_id)

    assert resp.status_code == 200
    item = resp.json()["items"][0]
    assert item == {
        "chunk_id": chunk_ids[0],
        "content": "chunk-0",
        "token_count": 1,
        "hit_count": 0,
        "kind": "text",
        "section_path": [],
        "table_no": None,
        "figure_no": None,
        "asset_id": None,
        "asset_url": None,
        "meta": {},
    }


def test_chunks_document_not_found(client: TestClient) -> None:
    resp = _get_chunks(client, 999999999)

    assert resp.status_code == 404
    assert resp.json()["code"] == "DOC_NOT_FOUND"


@pytest.mark.parametrize("query", ["?page=0", "?size=0", "?size=101"])
def test_chunks_invalid_pagination(client: TestClient, query: str) -> None:
    resp = _get_chunks(client, 1, query)

    assert resp.status_code == 422
    assert resp.json()["code"] == "SYS_VALIDATION_ERROR"


def test_chunks_missing_user_id(client: TestClient, created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id)

    resp = client.get(f"/api/documents/{doc_id}/chunks")

    assert resp.status_code == 400
    assert resp.json()["code"] == "SYS_USER_ID_REQUIRED"
