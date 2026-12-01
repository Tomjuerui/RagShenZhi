from collections.abc import Iterator
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.config import get_settings
from app.db import get_session_factory
from app.main import app
from app.models import KB, Conversation, Message, RetrievalRef
from app.services.conversations import append_message

pytestmark = pytest.mark.integration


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


@pytest.fixture()
def created_conversations() -> Iterator[list[tuple[int, str]]]:
    items: list[tuple[int, str]] = []
    yield items
    session = get_session_factory()()
    try:
        for conversation_id, user_id in items:
            conversation = session.get(Conversation, conversation_id)
            if conversation is not None and conversation.user_id == user_id:
                session.delete(conversation)
        session.commit()
    finally:
        session.close()


def _user() -> str:
    return f"conv-user-{uuid4().hex[:8]}"


def _headers(user_id: str) -> dict[str, str]:
    return {"X-User-Id": user_id}


def _create_kb() -> int:
    session = get_session_factory()()
    try:
        kb = KB(name=f"conv-kb-{uuid4().hex[:8]}")
        session.add(kb)
        session.commit()
        session.refresh(kb)
        return kb.id
    finally:
        session.close()


def _create_conversation(
    client: TestClient,
    user_id: str,
    *,
    kb_id: int | None = None,
    title: str | None = None,
) -> dict:
    payload: dict[str, object] = {}
    if kb_id is not None:
        payload["kb_id"] = kb_id
    if title is not None:
        payload["title"] = title
    resp = client.post(
        "/api/conversations", headers=_headers(user_id), json=payload
    )
    assert resp.status_code == 201
    return resp.json()


def _append(
    conversation_id: int,
    user_id: str,
    role: str,
    content: str,
) -> int:
    session = get_session_factory()()
    try:
        message = append_message(
            session, conversation_id, user_id, role, content
        )
        return message.id
    finally:
        session.close()


def _count(model, **filters) -> int:
    session = get_session_factory()()
    try:
        statement = select(func.count()).select_from(model)
        for key, value in filters.items():
            statement = statement.where(getattr(model, key) == value)
        return session.scalar(statement) or 0
    finally:
        session.close()


def _seed_messages(
    conversation_id: int, user_id: str, count: int
) -> list[int]:
    ids: list[int] = []
    for index in range(count):
        role = "user" if index % 2 == 0 else "assistant"
        ids.append(_append(conversation_id, user_id, role, f"message-{index}"))
    return ids


def test_create_with_kb(
    client: TestClient,
    created_kbs: list[int],
    created_conversations: list[tuple[int, str]],
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    user_id = _user()

    body = _create_conversation(
        client, user_id, kb_id=kb_id, title="测试会话"
    )
    created_conversations.append((body["id"], user_id))

    assert body["kb_id"] == kb_id
    assert body["title"] == "测试会话"
    assert body["created_at"]
    assert body["updated_at"]


def test_create_without_kb(
    client: TestClient, created_conversations: list[tuple[int, str]]
) -> None:
    user_id = _user()

    body = _create_conversation(client, user_id)
    created_conversations.append((body["id"], user_id))

    assert body["kb_id"] is None
    assert body["title"] is None


def test_create_invalid_kb(client: TestClient) -> None:
    user_id = _user()

    resp = client.post(
        "/api/conversations",
        headers=_headers(user_id),
        json={"kb_id": 999999999},
    )

    assert resp.status_code == 404
    assert resp.json()["code"] == "KB_NOT_FOUND"


def test_blank_title_becomes_null(
    client: TestClient, created_conversations: list[tuple[int, str]]
) -> None:
    user_id = _user()

    body = _create_conversation(client, user_id, title="   ")
    created_conversations.append((body["id"], user_id))

    assert body["title"] is None


def test_list_order_and_user_isolation(
    client: TestClient, created_conversations: list[tuple[int, str]]
) -> None:
    user_a = _user()
    user_b = _user()
    first = _create_conversation(client, user_a, title="first")
    second = _create_conversation(client, user_a, title="second")
    other = _create_conversation(client, user_b, title="other")
    created_conversations.extend(
        [(first["id"], user_a), (second["id"], user_a), (other["id"], user_b)]
    )
    _append(first["id"], user_a, "user", "touch first")

    listed = client.get("/api/conversations", headers=_headers(user_a)).json()
    ids = [item["id"] for item in listed]
    assert ids[0] == first["id"]
    assert second["id"] in ids
    assert other["id"] not in ids

    other_list = client.get(
        "/api/conversations", headers=_headers(user_b)
    ).json()
    assert [item["id"] for item in other_list] == [other["id"]]

    resp = client.delete(
        f"/api/conversations/{first['id']}", headers=_headers(user_b)
    )
    assert resp.status_code == 404
    assert resp.json()["code"] == "CONV_NOT_FOUND"


def test_delete_cascade(
    client: TestClient, created_conversations: list[tuple[int, str]]
) -> None:
    user_id = _user()
    conversation = _create_conversation(client, user_id)
    created_conversations.append((conversation["id"], user_id))
    message_id = _append(
        conversation["id"], user_id, "user", "hello"
    )
    session = get_session_factory()()
    try:
        session.add(
            RetrievalRef(
                message_id=message_id,
                source_type="vector",
                ref_id="1",
                score=0.9,
                meta={},
            )
        )
        session.commit()
    finally:
        session.close()

    resp = client.delete(
        f"/api/conversations/{conversation['id']}",
        headers=_headers(user_id),
    )

    assert resp.status_code == 204
    assert _count(Conversation, id=conversation["id"]) == 0
    assert _count(Message, conversation_id=conversation["id"]) == 0
    assert _count(RetrievalRef, message_id=message_id) == 0


def test_delete_missing(client: TestClient) -> None:
    resp = client.delete(
        "/api/conversations/999999999", headers=_headers(_user())
    )

    assert resp.status_code == 404
    assert resp.json()["code"] == "CONV_NOT_FOUND"


def test_messages_latest_page(
    client: TestClient, created_conversations: list[tuple[int, str]]
) -> None:
    user_id = _user()
    first = _create_conversation(client, user_id)
    second = _create_conversation(client, user_id)
    created_conversations.extend(
        [(first["id"], user_id), (second["id"], user_id)]
    )
    ids = _seed_messages(first["id"], user_id, 25)
    _append(second["id"], user_id, "user", "other-conversation")

    resp = client.get(
        f"/api/conversations/{first['id']}/messages?limit=10",
        headers=_headers(user_id),
    )

    assert resp.status_code == 200
    body = resp.json()
    assert [item["id"] for item in body["items"]] == ids[15:]
    assert all(item["content"] != "other-conversation" for item in body["items"])
    assert body["has_more"] is True
    assert body["next_before"] == ids[15]


def test_messages_before_cursor(
    client: TestClient, created_conversations: list[tuple[int, str]]
) -> None:
    user_id = _user()
    conversation = _create_conversation(client, user_id)
    created_conversations.append((conversation["id"], user_id))
    ids = _seed_messages(conversation["id"], user_id, 25)

    page_two = client.get(
        f"/api/conversations/{conversation['id']}/messages"
        f"?before={ids[15]}&limit=10",
        headers=_headers(user_id),
    ).json()
    assert [item["id"] for item in page_two["items"]] == ids[5:15]
    assert page_two["has_more"] is True
    assert page_two["next_before"] == ids[5]

    page_three = client.get(
        f"/api/conversations/{conversation['id']}/messages"
        f"?before={ids[5]}&limit=10",
        headers=_headers(user_id),
    ).json()
    assert [item["id"] for item in page_three["items"]] == ids[:5]
    assert page_three["has_more"] is False
    assert page_three["next_before"] is None


def test_messages_empty(
    client: TestClient, created_conversations: list[tuple[int, str]]
) -> None:
    user_id = _user()
    conversation = _create_conversation(client, user_id)
    created_conversations.append((conversation["id"], user_id))

    body = client.get(
        f"/api/conversations/{conversation['id']}/messages",
        headers=_headers(user_id),
    ).json()

    assert body == {
        "items": [],
        "limit": 20,
        "has_more": False,
        "next_before": None,
    }


def test_pagination_validation_and_user_header(
    client: TestClient, created_conversations: list[tuple[int, str]]
) -> None:
    user_id = _user()
    conversation = _create_conversation(client, user_id)
    created_conversations.append((conversation["id"], user_id))
    path = f"/api/conversations/{conversation['id']}/messages"

    for query in ("?limit=0", "?limit=101", "?before=0"):
        resp = client.get(path + query, headers=_headers(user_id))
        assert resp.status_code == 422
        assert resp.json()["code"] == "SYS_VALIDATION_ERROR"

    resp = client.get(path)
    assert resp.status_code == 400
    assert resp.json()["code"] == "SYS_USER_ID_REQUIRED"
