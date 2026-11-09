from collections.abc import Iterator
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import get_settings
from app.db import get_session_factory
from app.main import app
from app.models import KB, Chunk, Conversation, Document, Message, RetrievalRef

pytestmark = pytest.mark.integration

USER_HEADERS = {"X-User-Id": "test-user"}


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
def created_kbs(client: TestClient) -> Iterator[list[int]]:
    ids: list[int] = []
    yield ids
    for kb_id in ids:
        client.delete(f"/api/kbs/{kb_id}", headers=USER_HEADERS)


@pytest.fixture()
def cascade_rows() -> Iterator[dict[str, int]]:
    rows: dict[str, int] = {}
    yield rows
    conversation_id = rows.get("conversation_id")
    if conversation_id is None:
        return
    session = get_session_factory()()
    try:
        conversation = session.get(Conversation, conversation_id)
        if conversation is not None:
            session.delete(conversation)
            session.commit()
    finally:
        session.close()


def _name() -> str:
    return f"test-kb-{uuid4().hex[:8]}"


def _create(client: TestClient, payload: dict[str, object]):
    return client.post("/api/kbs", json=payload, headers=USER_HEADERS)


def test_missing_user_id(client: TestClient) -> None:
    resp = client.post("/api/kbs", json={"name": "x"})
    assert resp.status_code == 400
    assert resp.json()["code"] == "SYS_USER_ID_REQUIRED"


def test_invalid_user_id(client: TestClient) -> None:
    resp = client.post(
        "/api/kbs",
        json={"name": "x"},
        headers={"X-User-Id": "bad id"},
    )
    assert resp.status_code == 400
    assert resp.json()["code"] == "SYS_USER_ID_INVALID"


def test_create_defaults(client: TestClient, created_kbs: list[int]) -> None:
    raw_name = f"  {_name()}  "
    resp = _create(client, {"name": raw_name})
    assert resp.status_code == 201
    body = resp.json()
    assert body["name"] == raw_name.strip()
    assert body["strict"] is False
    assert body["chunk_size"] == 500
    assert body["chunk_overlap"] == 50
    assert body["top_k"] == 5
    assert body["min_score"] == 0.6
    assert body["max_hops"] == 3
    assert body["document_count"] == 0
    assert body["active_count"] == 0
    assert body["failed_count"] == 0
    assert body["id"] > 0
    assert body["created_at"]
    created_kbs.append(body["id"])


def test_create_custom(client: TestClient, created_kbs: list[int]) -> None:
    resp = _create(
        client,
        {
            "name": _name(),
            "strict": True,
            "chunk_size": 300,
            "chunk_overlap": 30,
            "top_k": 3,
            "min_score": 0.7,
            "max_hops": 2,
        },
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["strict"] is True
    assert body["chunk_size"] == 300
    assert body["chunk_overlap"] == 30
    assert body["top_k"] == 3
    assert body["min_score"] == 0.7
    assert body["max_hops"] == 2
    created_kbs.append(body["id"])


def test_list_orders_by_id(client: TestClient, created_kbs: list[int]) -> None:
    first_resp = _create(client, {"name": _name()})
    second_resp = _create(client, {"name": _name()})
    assert first_resp.status_code == 201
    assert second_resp.status_code == 201
    first = first_resp.json()
    second = second_resp.json()
    created_kbs.extend([first["id"], second["id"]])

    resp = client.get("/api/kbs", headers=USER_HEADERS)
    assert resp.status_code == 200
    target = {first["id"], second["id"]}
    ids = [item["id"] for item in resp.json() if item["id"] in target]
    assert ids == sorted(ids)


def test_list_document_counts(client: TestClient, created_kbs: list[int]) -> None:
    resp = _create(client, {"name": _name()})
    assert resp.status_code == 201
    kb_id = resp.json()["id"]
    created_kbs.append(kb_id)

    session = get_session_factory()()
    try:
        session.add_all(
            [
                Document(
                    kb_id=kb_id,
                    title="done.md",
                    content="x",
                    embed_status="done",
                    graph_status="done",
                ),
                Document(
                    kb_id=kb_id,
                    title="retry.md",
                    content="x",
                    embed_status="pending",
                    graph_status="failed",
                ),
            ]
        )
        session.commit()
    finally:
        session.close()

    items = client.get("/api/kbs", headers=USER_HEADERS).json()
    item = next(entry for entry in items if entry["id"] == kb_id)
    assert item["document_count"] == 2
    assert item["active_count"] == 1
    assert item["failed_count"] == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"name": "   "},
        {"name": "x", "chunk_size": 100, "chunk_overlap": 100},
        {"name": "x", "max_hops": 4},
    ],
)
def test_create_validation(client: TestClient, payload: dict[str, object]) -> None:
    resp = _create(client, payload)
    assert resp.status_code == 422
    body = resp.json()
    assert body["code"] == "SYS_VALIDATION_ERROR"
    assert isinstance(body["details"], list)


def test_delete_and_hide(client: TestClient, created_kbs: list[int]) -> None:
    resp = _create(client, {"name": _name()})
    assert resp.status_code == 201
    kb_id = resp.json()["id"]
    created_kbs.append(kb_id)

    deleted = client.delete(f"/api/kbs/{kb_id}", headers=USER_HEADERS)
    assert deleted.status_code == 204
    assert deleted.content == b""

    listed = client.get("/api/kbs", headers=USER_HEADERS).json()
    assert all(item["id"] != kb_id for item in listed)

    again = client.delete(f"/api/kbs/{kb_id}", headers=USER_HEADERS)
    assert again.status_code == 404
    assert again.json()["code"] == "KB_NOT_FOUND"


def test_delete_missing(client: TestClient) -> None:
    resp = client.delete("/api/kbs/999999999", headers=USER_HEADERS)
    assert resp.status_code == 404
    assert resp.json()["code"] == "KB_NOT_FOUND"


def test_delete_cascade_boundary(
    client: TestClient,
    created_kbs: list[int],
    cascade_rows: dict[str, int],
) -> None:
    resp = _create(client, {"name": _name()})
    assert resp.status_code == 201
    kb_id = resp.json()["id"]
    created_kbs.append(kb_id)

    session = get_session_factory()()
    try:
        document = Document(kb_id=kb_id, title="doc", content="hello")
        session.add(document)
        session.flush()
        chunk = Chunk(
            doc_id=document.id,
            kb_id=kb_id,
            content="hello",
            token_count=1,
            embedding=[0.0] * 512,
        )
        conversation = Conversation(
            user_id=f"cascade-{uuid4().hex[:8]}",
            kb_id=kb_id,
            title="cascade",
        )
        session.add_all([chunk, conversation])
        session.flush()
        message = Message(
            conversation_id=conversation.id,
            role="user",
            content="hi",
        )
        session.add(message)
        session.flush()
        ref = RetrievalRef(
            message_id=message.id,
            source_type="vector",
            ref_id=str(chunk.id),
            score=0.9,
            meta={},
        )
        session.add(ref)
        session.commit()
        cascade_rows.update(
            conversation_id=conversation.id,
            message_id=message.id,
            ref_id=ref.id,
        )
    finally:
        session.close()

    deleted = client.delete(f"/api/kbs/{kb_id}", headers=USER_HEADERS)
    assert deleted.status_code == 204

    session = get_session_factory()()
    try:
        assert session.get(KB, kb_id) is None
        assert session.scalars(
            select(Document).where(Document.kb_id == kb_id)
        ).all() == []
        assert session.scalars(
            select(Chunk).where(Chunk.kb_id == kb_id)
        ).all() == []
        conversation_after = session.get(
            Conversation, cascade_rows["conversation_id"]
        )
        assert conversation_after is not None
        assert conversation_after.kb_id is None
        assert session.get(Message, cascade_rows["message_id"]) is not None
        assert session.get(RetrievalRef, cascade_rows["ref_id"]) is not None
    finally:
        session.close()
