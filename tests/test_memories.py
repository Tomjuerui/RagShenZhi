from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select

from app.config import get_settings
from app.db import get_session_factory
from app.main import app
from app.models import Memory
from app.services.memory_extract import content_hash
from app.services.memory_recall import search_memories

QUERY_VECTOR = [1.0, 0.0] + [0.0] * 510
BASE_TIME = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture(scope="module")
def database() -> None:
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
def users() -> Iterator[list[str]]:
    ids = [f"mem-admin-{uuid4().hex[:8]}" for _ in range(2)]
    yield ids
    session = get_session_factory()()
    try:
        session.execute(delete(Memory).where(Memory.user_id.in_(ids)))
        session.commit()
    finally:
        session.close()


def _seed(
    user_id: str,
    content: str,
    *,
    memory_type: str = "fact",
    status: str = "active",
    importance: int = 3,
    updated_at: datetime | None = None,
) -> int:
    session = get_session_factory()()
    try:
        row = Memory(
            user_id=user_id,
            type=memory_type,
            content=content,
            content_hash=content_hash(user_id, content),
            importance=importance,
            embedding=list(QUERY_VECTOR),
            status=status,
        )
        if updated_at is not None:
            row.updated_at = updated_at
        session.add(row)
        session.commit()
        session.refresh(row)
        return row.id
    finally:
        session.close()


def _seed_many(user_id: str, count: int) -> list[int]:
    session = get_session_factory()()
    try:
        rows = [
            Memory(
                user_id=user_id,
                type="fact",
                content=f"fact-{index}",
                content_hash=content_hash(user_id, f"fact-{index}"),
                importance=3,
                embedding=list(QUERY_VECTOR),
                status="active",
                updated_at=BASE_TIME + timedelta(minutes=index),
            )
            for index in range(count)
        ]
        session.add_all(rows)
        session.flush()
        ids = [row.id for row in rows]
        session.commit()
        return ids
    finally:
        session.close()


def _get_memory(memory_id: int) -> Memory | None:
    session = get_session_factory()()
    try:
        return session.get(Memory, memory_id)
    finally:
        session.close()


def _active_count(user_id: str) -> int:
    session = get_session_factory()()
    try:
        return session.scalar(
            select(func.count())
            .select_from(Memory)
            .where(Memory.user_id == user_id, Memory.status == "active")
        ) or 0
    finally:
        session.close()


def _headers(user_id: str) -> dict[str, str]:
    return {"X-User-Id": user_id}


def test_list_default_active_and_order(
    client: TestClient, database: None, users: list[str]
) -> None:
    older = _seed(users[0], "较早事实", updated_at=BASE_TIME)
    newer = _seed(
        users[0], "较新事实", updated_at=BASE_TIME + timedelta(minutes=1)
    )
    _seed(
        users[0],
        "已删除事实",
        status="deleted",
        updated_at=BASE_TIME + timedelta(minutes=2),
    )

    resp = client.get("/api/memories", headers=_headers(users[0]))

    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 2
    assert [item["id"] for item in body["items"]] == [newer, older]
    assert all(item["status"] == "active" for item in body["items"])


def test_list_filters_type_and_status(
    client: TestClient, database: None, users: list[str]
) -> None:
    fact_active = _seed(users[0], "事实-有效")
    event_active = _seed(users[0], "事件-有效", memory_type="event")
    fact_deleted = _seed(users[0], "事实-删除", status="deleted")

    event_resp = client.get(
        "/api/memories?type=event&status=active",
        headers=_headers(users[0]),
    ).json()
    assert [item["id"] for item in event_resp["items"]] == [event_active]

    deleted_resp = client.get(
        "/api/memories?type=fact&status=deleted",
        headers=_headers(users[0]),
    ).json()
    assert [item["id"] for item in deleted_resp["items"]] == [fact_deleted]

    all_resp = client.get(
        "/api/memories?type=all&status=all",
        headers=_headers(users[0]),
    ).json()
    assert set(item["id"] for item in all_resp["items"]) == {
        fact_active,
        event_active,
        fact_deleted,
    }


def test_list_pagination(
    client: TestClient, database: None, users: list[str]
) -> None:
    ids = _seed_many(users[0], 25)

    resp = client.get(
        "/api/memories?page=2&size=10", headers=_headers(users[0])
    ).json()

    assert resp["total"] == 25
    assert len(resp["items"]) == 10
    expected = list(reversed(ids))[10:20]
    assert [item["id"] for item in resp["items"]] == expected


def test_list_user_isolation(
    client: TestClient, database: None, users: list[str]
) -> None:
    mine = _seed(users[0], "我的事实")
    _seed(users[1], "别人的事实")

    body = client.get("/api/memories", headers=_headers(users[0])).json()

    assert [item["id"] for item in body["items"]] == [mine]


def test_list_validation(
    client: TestClient, database: None, users: list[str]
) -> None:
    for query in (
        "?page=0",
        "?size=101",
        "?type=foo",
        "?status=foo",
    ):
        resp = client.get(f"/api/memories{query}", headers=_headers(users[0]))
        assert resp.status_code == 422


def test_delete_soft_and_idempotent(
    client: TestClient, database: None, users: list[str]
) -> None:
    memory_id = _seed(users[0], "待删除事实")

    first = client.delete(
        f"/api/memories/{memory_id}", headers=_headers(users[0])
    )
    assert first.status_code == 204
    assert _get_memory(memory_id).status == "deleted"

    second = client.delete(
        f"/api/memories/{memory_id}", headers=_headers(users[0])
    )
    assert second.status_code == 204

    active = client.get("/api/memories", headers=_headers(users[0])).json()
    assert active["total"] == 0
    deleted = client.get(
        "/api/memories?status=deleted", headers=_headers(users[0])
    ).json()
    assert [item["id"] for item in deleted["items"]] == [memory_id]


def test_delete_foreign_or_missing(
    client: TestClient, database: None, users: list[str]
) -> None:
    foreign = _seed(users[1], "别人的事实")

    resp = client.delete(
        f"/api/memories/{foreign}", headers=_headers(users[0])
    )
    assert resp.status_code == 404
    assert resp.json()["code"] == "MEM_NOT_FOUND"

    missing = client.delete(
        "/api/memories/999999999", headers=_headers(users[0])
    )
    assert missing.status_code == 404
    assert missing.json()["code"] == "MEM_NOT_FOUND"


def test_deleted_not_recalled(
    client: TestClient, database: None, users: list[str]
) -> None:
    memory_id = _seed(users[0], "偏好简洁回答")
    client.delete(f"/api/memories/{memory_id}", headers=_headers(users[0]))
    session = get_session_factory()()

    try:
        hits = search_memories(session, users[0], QUERY_VECTOR)
    finally:
        session.close()

    assert hits == []


def test_clear_confirm_mismatch(
    client: TestClient, database: None, users: list[str]
) -> None:
    _seed(users[0], "事实")

    wrong = client.request(
        "DELETE",
        "/api/memories",
        headers=_headers(users[0]),
        json={"confirm": "确定"},
    )
    assert wrong.status_code == 400
    assert wrong.json()["code"] == "MEM_CONFIRM_MISMATCH"

    missing = client.request(
        "DELETE", "/api/memories", headers=_headers(users[0])
    )
    assert missing.status_code == 422
    assert _active_count(users[0]) == 1


def test_clear_only_current_user(
    client: TestClient, database: None, users: list[str]
) -> None:
    _seed(users[0], "A-事实1")
    _seed(users[0], "A-事实2")
    _seed(users[0], "A-已删", status="deleted")
    _seed(users[1], "B-事实")

    resp = client.request(
        "DELETE",
        "/api/memories",
        headers=_headers(users[0]),
        json={"confirm": "清空"},
    )

    assert resp.status_code == 200
    assert resp.json() == {"deleted": 2}
    assert _active_count(users[0]) == 0
    session = get_session_factory()()
    try:
        deleted_count = session.scalar(
            select(func.count())
            .select_from(Memory)
            .where(Memory.user_id == users[0], Memory.status == "deleted")
        )
    finally:
        session.close()
    assert deleted_count == 3
    assert _active_count(users[1]) == 1

    again = client.request(
        "DELETE",
        "/api/memories",
        headers=_headers(users[0]),
        json={"confirm": "清空"},
    ).json()
    assert again == {"deleted": 0}
