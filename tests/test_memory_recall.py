import json
from collections.abc import Iterator
from datetime import UTC, datetime
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete

from app.config import get_settings
from app.db import get_session_factory
from app.main import app
from app.models import KB, Conversation, Memory
from app.rag.graph_search import GraphSearchResult
from app.rag.llm import LlmReply, StreamUsage
from app.services.memory_extract import content_hash
from app.services.memory_recall import MemoryHit, rank_memory_hits, search_memories

QUERY_VECTOR = [1.0, 0.0] + [0.0] * 510
BASE_TIME = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _disable_memory_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.services.ask.submit_memory_job", lambda job: None)


def _hit(
    memory_id: int,
    score: float,
    importance: int = 3,
    updated_at: datetime = BASE_TIME,
) -> MemoryHit:
    return MemoryHit(
        id=memory_id,
        content=f"memory-{memory_id}",
        importance=importance,
        updated_at=updated_at,
        score=score,
    )


def test_rank_prefers_importance_within_window() -> None:
    low_importance = _hit(1, 0.91, importance=1)
    high_importance = _hit(2, 0.90, importance=5)

    ranked = rank_memory_hits([low_importance, high_importance])

    assert [hit.id for hit in ranked] == [2, 1]


def test_rank_keeps_score_priority() -> None:
    high_score = _hit(1, 0.95, importance=1)
    low_score = _hit(2, 0.80, importance=5)

    ranked = rank_memory_hits([high_score, low_score])

    assert [hit.id for hit in ranked] == [1, 2]


def test_rank_truncates_top_k() -> None:
    hits = [
        _hit(1, 0.95),
        _hit(2, 0.90),
        _hit(3, 0.85),
        _hit(4, 0.80),
    ]

    ranked = rank_memory_hits(hits)

    assert [hit.id for hit in ranked] == [1, 2, 3]


def test_rank_tie_uses_updated_at() -> None:
    older = _hit(1, 0.90, updated_at=BASE_TIME)
    newer = _hit(2, 0.90, updated_at=BASE_TIME.replace(day=2))

    ranked = rank_memory_hits([older, newer])

    assert [hit.id for hit in ranked] == [2, 1]


# ---------------- 集成测试（需要 PostgreSQL） ----------------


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


@pytest.fixture()
def memory_user() -> Iterator[str]:
    user_id = f"recall-user-{uuid4().hex[:8]}"
    yield user_id
    session = get_session_factory()()
    try:
        session.execute(delete(Memory).where(Memory.user_id == user_id))
        session.commit()
    finally:
        session.close()


class FakeEmbedder:
    def __init__(self, vector: list[float] | None = None) -> None:
        self.vector = vector or QUERY_VECTOR
        self.queries: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return list(self.vector)


class FakeAskLlm:
    def __init__(self, answer: str = "回答") -> None:
        self.answer = answer
        self.messages: list[dict[str, str]] | None = None
        self.stream_calls = 0

    def chat_with_usage(self, messages, **kwargs) -> LlmReply:
        return LlmReply("原问题", 5, 3)

    def stream_chat(
        self, messages, *, timeout=None, temperature=0.0, max_tokens=4096
    ):
        self.stream_calls += 1
        self.messages = messages

        def generate():
            yield self.answer

        return generate(), StreamUsage(prompt_tokens=10, completion_tokens=2)


def _empty_graph(question: str, kb_id: int, *, max_hops: int = 3):
    return GraphSearchResult((), (), (), max_hops, False, False)


def _seed_memory(
    user_id: str,
    content: str,
    vector: list[float],
    *,
    importance: int = 3,
    status: str = "active",
) -> int:
    session = get_session_factory()()
    try:
        row = Memory(
            user_id=user_id,
            type="fact",
            content=content,
            content_hash=content_hash(user_id, content),
            importance=importance,
            embedding=list(vector),
            status=status,
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        return row.id
    finally:
        session.close()


def _create_kb(*, strict: bool = False) -> int:
    session = get_session_factory()()
    try:
        kb = KB(name=f"recall-kb-{uuid4().hex[:8]}", strict=strict)
        session.add(kb)
        session.commit()
        session.refresh(kb)
        return kb.id
    finally:
        session.close()


def _create_conversation(
    client: TestClient, user_id: str, kb_id: int | None = None
) -> dict:
    payload = {} if kb_id is None else {"kb_id": kb_id}
    resp = client.post(
        "/api/conversations",
        headers={"X-User-Id": user_id},
        json=payload,
    )
    assert resp.status_code == 201
    return resp.json()


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in body.split("\n\n"):
        event = None
        data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: ") :])
        if event is not None:
            events.append((event, data))
    return events


def _ask(
    client: TestClient, conversation_id: int, user_id: str, question: str
) -> str:
    with client.stream(
        "POST",
        f"/api/conversations/{conversation_id}/ask",
        headers={"X-User-Id": user_id},
        json={"question": question},
    ) as response:
        assert response.status_code == 200
        return "".join(response.iter_text())


def _patch_ask(
    monkeypatch: pytest.MonkeyPatch,
    llm: FakeAskLlm,
    embedder: FakeEmbedder | None = None,
) -> None:
    monkeypatch.setattr("app.services.ask.get_llm_client", lambda: llm)
    monkeypatch.setattr("app.services.ask.graph_search", _empty_graph)
    monkeypatch.setattr(
        "app.services.ask.get_embedding_service",
        lambda: embedder or FakeEmbedder(),
    )


def test_search_filters_active_and_min_score(
    database: None, memory_user: str
) -> None:
    high = _seed_memory(memory_user, "高度相关", QUERY_VECTOR)
    near = _seed_memory(
        memory_user, "中等相关", [0.8, 0.6] + [0.0] * 510
    )
    _seed_memory(memory_user, "正交", [0.0, 1.0] + [0.0] * 510)
    deleted = _seed_memory(
        memory_user, "已删除", QUERY_VECTOR, status="deleted"
    )
    session = get_session_factory()()

    try:
        hits = search_memories(session, memory_user, QUERY_VECTOR)
    finally:
        session.close()

    assert [hit.id for hit in hits] == [high, near]
    assert deleted not in [hit.id for hit in hits]


def test_ask_injects_memory_and_refs(
    client: TestClient,
    database: None,
    memory_user: str,
    created_conversations: list[tuple[int, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversation = _create_conversation(client, memory_user)
    created_conversations.append((conversation["id"], memory_user))
    memory_id = _seed_memory(
        memory_user, "偏好简洁回答", QUERY_VECTOR, importance=4
    )
    llm = FakeAskLlm()
    _patch_ask(monkeypatch, llm)

    body = _ask(
        client, conversation["id"], memory_user, "我偏好什么样的回答？"
    )
    events = _parse_sse(body)

    prompt = llm.messages[1]["content"]
    assert "## 长期记忆" in prompt
    assert "- 偏好简洁回答" in prompt
    assert prompt.startswith("（未检索到资料）")

    refs = next(data["refs"] for event, data in events if event == "refs")
    memory_refs = [ref for ref in refs if ref["source_type"] == "memory"]
    assert len(memory_refs) == 1
    assert memory_refs[0]["ref_id"] == str(memory_id)
    assert memory_refs[0]["score"] == 1.0
    assert memory_refs[0]["meta"]["content"] == "偏好简洁回答"
    assert memory_refs[0]["meta"]["importance"] == 4

    done = next(data for event, data in events if event == "done")
    resp = client.get(
        f"/api/conversations/{conversation['id']}/messages/{done['message_id']}/refs",
        headers={"X-User-Id": memory_user},
    )
    assert resp.status_code == 200
    assert any(
        item["source_type"] == "memory" for item in resp.json()["items"]
    )


def test_strict_kb_memory_only_not_refused(
    client: TestClient,
    database: None,
    memory_user: str,
    created_kbs: list[int],
    created_conversations: list[tuple[int, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_id = _create_kb(strict=True)
    created_kbs.append(kb_id)
    conversation = _create_conversation(client, memory_user, kb_id)
    created_conversations.append((conversation["id"], memory_user))
    _seed_memory(memory_user, "偏好简洁回答", QUERY_VECTOR)
    llm = FakeAskLlm()
    _patch_ask(monkeypatch, llm)

    body = _ask(client, conversation["id"], memory_user, "我偏好什么？")
    events = _parse_sse(body)

    assert "event: error" not in body
    assert llm.stream_calls == 1
    deltas = "".join(
        data["text"] for event, data in events if event == "delta"
    )
    assert deltas == "回答"
    prompt = llm.messages[1]["content"]
    assert "（未检索到资料）" in prompt
    assert "## 长期记忆" in prompt
    refs = next(data["refs"] for event, data in events if event == "refs")
    assert any(ref["source_type"] == "memory" for ref in refs)


def test_memory_recall_failure_degrades(
    client: TestClient,
    database: None,
    memory_user: str,
    created_conversations: list[tuple[int, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversation = _create_conversation(client, memory_user)
    created_conversations.append((conversation["id"], memory_user))
    _seed_memory(memory_user, "偏好简洁回答", QUERY_VECTOR)
    llm = FakeAskLlm()
    _patch_ask(monkeypatch, llm)

    def boom(*args, **kwargs):
        raise RuntimeError("memory recall boom")

    monkeypatch.setattr("app.services.ask.search_memories", boom)

    body = _ask(client, conversation["id"], memory_user, "我偏好什么？")
    events = _parse_sse(body)

    assert "event: done" in body
    assert "event: error" not in body
    assert llm.stream_calls == 1
    assert "## 长期记忆" not in llm.messages[1]["content"]
    refs = next(data["refs"] for event, data in events if event == "refs")
    assert refs == []
