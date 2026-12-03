import json
import threading
from collections.abc import Iterator
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.config import get_settings
from app.db import get_session_factory
from app.main import app
from app.models import KB, Chunk, Conversation, Document, Message, RetrievalRef
from app.rag.graph_search import GraphSearchResult
from app.rag.llm import LlmReply, StreamUsage
from app.services.ask import prepare_ask, stream_ask_events
from app.services.refs import dedupe_refs

QUERY_VECTOR = [1.0, 0.0] + [0.0] * 510


@pytest.fixture(autouse=True)
def _disable_memory_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.services.ask.submit_memory_job", lambda job: None)


class CharCounter:
    def count(self, text: str) -> int:
        return len(text)

    def split(self, text: str, max_tokens: int) -> list[str]:
        return [text[i : i + max_tokens] for i in range(0, len(text), max_tokens)]

    def tail(self, text: str, token_count: int) -> str:
        return text[-token_count:] if token_count > 0 else ""


COUNTER = CharCounter()


def test_dedupe_keeps_first() -> None:
    refs = [
        {"source_type": "vector", "ref_id": "11", "score": 0.9, "meta": {}},
        {"source_type": "vector", "ref_id": "11", "score": 0.8, "meta": {}},
    ]

    assert dedupe_refs(refs) == [refs[0]]


def test_dedupe_keeps_same_id_across_sources() -> None:
    refs = [
        {"source_type": "vector", "ref_id": "11", "score": 0.9, "meta": {}},
        {"source_type": "graph", "ref_id": "11", "score": 1.0, "meta": {}},
    ]

    assert dedupe_refs(refs) == refs


def test_dedupe_drops_unknown_source() -> None:
    refs = [
        {"source_type": "foo", "ref_id": "11", "score": 0.9, "meta": {}},
        {"source_type": "vector", "ref_id": "12", "score": 0.8, "meta": {}},
    ]

    assert dedupe_refs(refs) == [refs[1]]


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


class FakeEmbedder:
    def embed_query(self, query: str) -> list[float]:
        return list(QUERY_VECTOR)


class FakeAskLlm:
    def __init__(self, tokens: tuple[str, ...] = ("回答",)) -> None:
        self.tokens = tokens

    def chat_with_usage(self, messages, **kwargs) -> LlmReply:
        return LlmReply("原问题", 5, 3)

    def stream_chat(
        self, messages, *, timeout=None, temperature=0.0, max_tokens=4096
    ):
        usage = StreamUsage(prompt_tokens=10, completion_tokens=2)

        def generate():
            yield from self.tokens

        return generate(), usage


def _empty_graph(question: str, kb_id: int, *, max_hops: int = 3):
    return GraphSearchResult((), (), (), max_hops, False, False)


def _patch_pipeline(monkeypatch: pytest.MonkeyPatch, llm: FakeAskLlm) -> None:
    monkeypatch.setattr("app.services.ask.get_llm_client", lambda: llm)
    monkeypatch.setattr("app.services.ask.graph_search", _empty_graph)
    monkeypatch.setattr(
        "app.services.ask.get_embedding_service", lambda: FakeEmbedder()
    )


def _user() -> str:
    return f"refs-user-{uuid4().hex[:8]}"


def _headers(user_id: str) -> dict[str, str]:
    return {"X-User-Id": user_id}


def _create_kb(*, strict: bool = False) -> int:
    session = get_session_factory()()
    try:
        kb = KB(name=f"refs-kb-{uuid4().hex[:8]}", strict=strict)
        session.add(kb)
        session.commit()
        session.refresh(kb)
        return kb.id
    finally:
        session.close()


def _create_conversation(client: TestClient, user_id: str, kb_id: int) -> dict:
    resp = client.post(
        "/api/conversations",
        headers=_headers(user_id),
        json={"kb_id": kb_id},
    )
    assert resp.status_code == 201
    return resp.json()


def _seed_chunk(kb_id: int, text: str) -> int:
    session = get_session_factory()()
    try:
        document = Document(kb_id=kb_id, title="handbook.pdf", content=text)
        session.add(document)
        session.commit()
        session.refresh(document)
        chunk = Chunk(
            doc_id=document.id,
            kb_id=kb_id,
            content=text,
            token_count=COUNTER.count(text),
            embedding=list(QUERY_VECTOR),
        )
        session.add(chunk)
        session.commit()
        session.refresh(chunk)
        return chunk.id
    finally:
        session.close()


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
) -> list[tuple[str, dict]]:
    with client.stream(
        "POST",
        f"/api/conversations/{conversation_id}/ask",
        headers=_headers(user_id),
        json={"question": question},
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())
    return _parse_sse(body)


def _messages(conversation_id: int) -> list[Message]:
    session = get_session_factory()()
    try:
        statement = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.id)
        )
        return list(session.scalars(statement))
    finally:
        session.close()


def _ref_count(message_id: int) -> int:
    session = get_session_factory()()
    try:
        return session.scalar(
            select(func.count())
            .select_from(RetrievalRef)
            .where(RetrievalRef.message_id == message_id)
        ) or 0
    finally:
        session.close()


def test_refs_saved_and_listed(
    client: TestClient,
    database: None,
    created_kbs: list[int],
    created_conversations: list[tuple[int, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    chunk_id = _seed_chunk(kb_id, "张伟是星河项目负责人")
    user_id = _user()
    conversation = _create_conversation(client, user_id, kb_id)
    created_conversations.append((conversation["id"], user_id))
    _patch_pipeline(monkeypatch, FakeAskLlm())

    events = _ask(client, conversation["id"], user_id, "谁负责星河项目？")

    done = next(data for event, data in events if event == "done")
    message_id = done["message_id"]
    event_refs = next(data["refs"] for event, data in events if event == "refs")
    resp = client.get(
        f"/api/conversations/{conversation['id']}/messages/{message_id}/refs",
        headers=_headers(user_id),
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["message_id"] == message_id
    assert body["total"] == len(event_refs)
    assert body["total"] >= 1
    first = body["items"][0]
    assert first["source_type"] == "vector"
    assert first["ref_id"] == str(chunk_id)
    assert first["score"] == 1.0
    assert first["meta"]["title"] == "handbook.pdf"
    assert _ref_count(message_id) == body["total"]

    session = get_session_factory()()
    try:
        chunk = session.get(Chunk, chunk_id)
        assert chunk is not None
        assert first["ref_id"] == str(chunk.id)
        assert "张伟" in chunk.content
    finally:
        session.close()


def test_refs_empty_for_refusal(
    client: TestClient,
    database: None,
    created_kbs: list[int],
    created_conversations: list[tuple[int, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_id = _create_kb(strict=True)
    created_kbs.append(kb_id)
    user_id = _user()
    conversation = _create_conversation(client, user_id, kb_id)
    created_conversations.append((conversation["id"], user_id))
    _patch_pipeline(monkeypatch, FakeAskLlm())

    events = _ask(client, conversation["id"], user_id, "库里没有的问题")

    done = next(data for event, data in events if event == "done")
    resp = client.get(
        f"/api/conversations/{conversation['id']}/messages/{done['message_id']}/refs",
        headers=_headers(user_id),
    )

    assert resp.status_code == 200
    assert resp.json() == {
        "message_id": done["message_id"],
        "total": 0,
        "items": [],
    }
    assert _ref_count(done["message_id"]) == 0


def test_refs_ownership_and_missing(
    client: TestClient,
    database: None,
    created_kbs: list[int],
    created_conversations: list[tuple[int, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    user_id = _user()
    conversation = _create_conversation(client, user_id, kb_id)
    created_conversations.append((conversation["id"], user_id))
    _patch_pipeline(monkeypatch, FakeAskLlm())
    events = _ask(client, conversation["id"], user_id, "问题")
    message_id = next(data["message_id"] for event, data in events if event == "done")
    path = f"/api/conversations/{conversation['id']}/messages"

    other = client.get(
        f"{path}/{message_id}/refs", headers=_headers(_user())
    )
    assert other.status_code == 404
    assert other.json()["code"] == "CONV_NOT_FOUND"

    missing = client.get(
        f"{path}/999999999/refs", headers=_headers(user_id)
    )
    assert missing.status_code == 404
    assert missing.json()["code"] == "CONV_MESSAGE_NOT_FOUND"

    no_header = client.get(f"{path}/{message_id}/refs")
    assert no_header.status_code == 400
    assert no_header.json()["code"] == "SYS_USER_ID_REQUIRED"


def test_partial_refs_saved(
    client: TestClient,
    database: None,
    created_kbs: list[int],
    created_conversations: list[tuple[int, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    _seed_chunk(kb_id, "张伟是星河项目负责人")
    user_id = _user()
    conversation = _create_conversation(client, user_id, kb_id)
    created_conversations.append((conversation["id"], user_id))
    monkeypatch.setattr("app.services.ask.graph_search", _empty_graph)
    llm = FakeAskLlm(tokens=("一", "二"))

    session = get_session_factory()()
    try:
        context = prepare_ask(
            session, conversation["id"], user_id, "取消测试", counter=COUNTER
        )
    finally:
        session.close()

    cancel = threading.Event()
    events = stream_ask_events(
        context,
        cancel_event=cancel,
        llm=llm,
        embedder=FakeEmbedder(),
        counter=COUNTER,
    )
    for event, _data in events:
        if event == "delta":
            cancel.set()
            break
    for _ in events:
        pass

    messages = _messages(conversation["id"])
    assert messages[-1].role == "assistant"
    assert messages[-1].status == "partial"

    resp = client.get(
        f"/api/conversations/{conversation['id']}/messages/{messages[-1].id}/refs",
        headers=_headers(user_id),
    )

    assert resp.status_code == 200
    assert resp.json()["total"] >= 1
    assert resp.json()["items"][0]["source_type"] == "vector"
