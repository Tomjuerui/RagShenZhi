import json
import threading
from collections.abc import Iterator
from types import SimpleNamespace
from uuid import uuid4

import httpx2
import openai
import psycopg
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import get_settings
from app.db import get_session_factory
from app.main import app
from app.models import KB, Chunk, Conversation, Document, Message
from app.rag.graph_search import GraphEntityHit, GraphRelationHit, GraphSearchResult
from app.rag.llm import LlmClient, LlmError, LlmReply, LlmTimeout, StreamUsage
from app.rag.vector_store import ChunkHit
from app.services.ask import (
    GRAPH_REF_LIMIT,
    _graph_items,
    _has_knowledge,
    prepare_ask,
    stream_ask_events,
)
from app.services.prompt import PromptItem
from app.services.retrieval import STRICT_REFUSAL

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


def _hit(score: float) -> ChunkHit:
    return ChunkHit(
        chunk_id=1,
        doc_id=1,
        title="handbook.pdf",
        content="片段",
        token_count=2,
        score=score,
    )


def _entity(key: str, name: str, hop: int = 0) -> GraphEntityHit:
    return GraphEntityHit(
        key=key,
        id=f"id-{name}",
        name=name,
        type="PERSON",
        description="负责人",
        hop=hop,
        chunk_ids=(11,),
    )


def _relation(
    key: str, source_key: str, target_key: str, weight: int = 5, hop: int = 1
) -> GraphRelationHit:
    return GraphRelationHit(
        key=key,
        source_key=source_key,
        target_key=target_key,
        description="负责",
        weight=weight,
        hop=hop,
        chunk_ids=(11,),
    )


def test_graph_items_scores_and_refs() -> None:
    source = _entity("kb|PERSON|张伟", "张伟")
    target = _entity("kb|ORG|星河公司", "星河公司", hop=1)
    relation = _relation("kb|张伟|星河公司", source.key, target.key)
    result = GraphSearchResult(
        entities=(source, target),
        relations=(relation,),
        paths=(),
        max_hops=3,
        truncated=False,
        timed_out=False,
    )

    items, refs = _graph_items(result)

    by_id = {ref["ref_id"]: ref for ref in refs}
    assert by_id[source.id]["score"] == 1.0
    assert by_id[relation.key]["score"] == 0.5  # 5/5/(1+1)
    assert by_id[relation.key]["meta"]["weight"] == 5
    assert any("张伟 —负责→ 星河公司" in item.content for item in items)


def test_graph_refs_capped() -> None:
    relations = tuple(
        _relation(f"rel-{index}", "src", "dst", weight=1)
        for index in range(GRAPH_REF_LIMIT + 10)
    )
    result = GraphSearchResult(
        entities=(),
        relations=relations,
        paths=(),
        max_hops=3,
        truncated=False,
        timed_out=False,
    )

    items, refs = _graph_items(result)

    assert len(items) == GRAPH_REF_LIMIT + 10
    assert len(refs) == GRAPH_REF_LIMIT


def test_evidence_requires_score_or_graph() -> None:
    assert _has_knowledge([_hit(0.4)], ()) is False
    assert _has_knowledge([_hit(0.5)], ()) is True
    assert _has_knowledge([], (PromptItem("图谱事实", 0.1),)) is True


class _FakeStream:
    def __init__(self, chunks: list, error: Exception | None = None) -> None:
        self.chunks = chunks
        self.error = error

    def __enter__(self) -> "_FakeStream":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def __iter__(self) -> Iterator:
        yield from self.chunks
        if self.error is not None:
            raise self.error


class _FakeCompletions:
    def __init__(self, outcomes: list) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeOpenAi:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.chat = SimpleNamespace(completions=completions)


def _chunk(text: str | None = None, usage=None):
    choices = (
        [SimpleNamespace(delta=SimpleNamespace(content=text))]
        if text is not None
        else []
    )
    return SimpleNamespace(choices=choices, usage=usage)


def _client_with(completions: _FakeCompletions) -> LlmClient:
    client = LlmClient("http://127.0.0.1:9/v1", "not-needed", "fake")
    client._client = _FakeOpenAi(completions)
    return client


def _timeout_error() -> openai.APITimeoutError:
    return openai.APITimeoutError(request=httpx2.Request("POST", "http://x"))


def test_stream_chat_usage_and_text() -> None:
    chunks = [
        _chunk("你"),
        _chunk("好"),
        _chunk(usage=SimpleNamespace(prompt_tokens=12, completion_tokens=2)),
    ]
    client = _client_with(_FakeCompletions([_FakeStream(chunks)]))

    iterator, usage = client.stream_chat([{"role": "user", "content": "hi"}])

    assert list(iterator) == ["你", "好"]
    assert usage.prompt_tokens == 12
    assert usage.completion_tokens == 2


def test_stream_chat_maps_timeout() -> None:
    client = _client_with(
        _FakeCompletions([_FakeStream([], error=_timeout_error())])
    )

    iterator, _ = client.stream_chat([{"role": "user", "content": "hi"}])

    with pytest.raises(LlmTimeout):
        list(iterator)


def test_stream_chat_falls_back_without_stream_options() -> None:
    request = httpx2.Request("POST", "http://x")
    bad_request = openai.BadRequestError(
        "stream_options unsupported",
        response=httpx2.Response(400, request=request),
        body=None,
    )
    completions = _FakeCompletions(
        [bad_request, _FakeStream([_chunk("ok")])]
    )
    client = _client_with(completions)

    iterator, _ = client.stream_chat([{"role": "user", "content": "hi"}])

    assert list(iterator) == ["ok"]
    assert "stream_options" in completions.calls[0]
    assert "stream_options" not in completions.calls[1]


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
    def __init__(self, vector: list[float] | None = None) -> None:
        self.vector = vector or QUERY_VECTOR
        self.queries: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return list(self.vector)


class FakeAskLlm:
    def __init__(
        self,
        tokens: tuple[str, ...] = ("回答", "完成"),
        error_after: int | None = None,
        error: Exception | None = None,
    ) -> None:
        self.tokens = tokens
        self.error_after = error_after
        self.error = error
        self.messages: list[dict[str, str]] | None = None
        self.stream_calls = 0

    def chat_with_usage(self, messages, **kwargs) -> LlmReply:
        return LlmReply("原问题", 5, 3)

    def stream_chat(
        self, messages, *, timeout=None, temperature=0.0, max_tokens=4096
    ):
        self.stream_calls += 1
        self.messages = messages
        usage = StreamUsage(prompt_tokens=120, completion_tokens=8)

        def generate():
            for index, token in enumerate(self.tokens):
                yield token
                if self.error_after is not None and index == self.error_after:
                    raise self.error or LlmError("boom")

        return generate(), usage


def _empty_graph(question: str, kb_id: int, *, max_hops: int = 3):
    return GraphSearchResult((), (), (), max_hops, False, False)


def _patch_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    llm: FakeAskLlm,
    *,
    graph=_empty_graph,
    embedder: FakeEmbedder | None = None,
) -> None:
    monkeypatch.setattr("app.services.ask.get_llm_client", lambda: llm)
    monkeypatch.setattr("app.services.ask.graph_search", graph)
    monkeypatch.setattr(
        "app.services.ask.get_embedding_service",
        lambda: embedder or FakeEmbedder(),
    )


def _user() -> str:
    return f"ask-user-{uuid4().hex[:8]}"


def _headers(user_id: str) -> dict[str, str]:
    return {"X-User-Id": user_id}


def _create_kb(
    *, strict: bool = False, top_k: int = 5, min_score: float = 0.6
) -> int:
    session = get_session_factory()()
    try:
        kb = KB(
            name=f"ask-kb-{uuid4().hex[:8]}",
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
        assert response.headers["content-type"].startswith("text/event-stream")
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


def _conversation(conversation_id: int) -> Conversation:
    session = get_session_factory()()
    try:
        return session.get(Conversation, conversation_id)
    finally:
        session.close()


def test_ask_sse_sequence(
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
    llm = FakeAskLlm()
    _patch_pipeline(monkeypatch, llm)

    events = _ask(client, conversation["id"], user_id, "张伟负责哪个项目？")

    states = [data["state"] for event, data in events if event == "state"]
    assert states == ["rewriting", "retrieving", "generating"]
    assert [event for event, _ in events[-2:]] == ["refs", "done"]
    assert events[-2][1] == {"refs": []}
    assert "".join(
        data["text"] for event, data in events if event == "delta"
    ) == "回答完成"
    done = events[-1][1]
    assert isinstance(done["message_id"], int)
    assert done["usage"] == {"input_tokens": 120, "output_tokens": 8}

    messages = _messages(conversation["id"])
    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[0].content == "张伟负责哪个项目？"
    assert messages[1].content == "回答完成"
    assert messages[1].status == "done"
    assert _conversation(conversation["id"]).title == "张伟负责哪个项目？"


def test_ask_with_vector_evidence(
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
    llm = FakeAskLlm()
    _patch_pipeline(monkeypatch, llm, embedder=FakeEmbedder())

    events = _ask(client, conversation["id"], user_id, "谁负责星河项目？")

    refs = next(data["refs"] for event, data in events if event == "refs")
    assert refs[0]["source_type"] == "vector"
    assert refs[0]["ref_id"] == str(chunk_id)
    assert refs[0]["score"] == 1.0
    assert refs[0]["meta"]["title"] == "handbook.pdf"
    prompt = llm.messages[1]["content"]
    assert "[K1]" in prompt
    assert "张伟是星河项目负责人" in prompt
    assert "（未检索到资料）" not in prompt


def test_strict_refusal_skips_llm(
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
    llm = FakeAskLlm()
    _patch_pipeline(monkeypatch, llm)

    events = _ask(client, conversation["id"], user_id, "库里没有的问题")

    states = [data["state"] for event, data in events if event == "state"]
    assert states == ["rewriting", "retrieving"]
    deltas = "".join(
        data["text"] for event, data in events if event == "delta"
    )
    assert deltas == STRICT_REFUSAL
    assert next(data["refs"] for event, data in events if event == "refs") == []
    assert [event for event, _ in events][-1] == "done"
    assert llm.stream_calls == 0
    messages = _messages(conversation["id"])
    assert messages[-1].role == "assistant"
    assert messages[-1].content == STRICT_REFUSAL
    assert messages[-1].status == "done"


def test_llm_error_persists_partial(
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
    llm = FakeAskLlm(tokens=("半句",), error_after=0, error=LlmError("boom"))
    _patch_pipeline(monkeypatch, llm)

    events = _ask(client, conversation["id"], user_id, "触发中断")

    names = [event for event, _ in events]
    assert "refs" not in names
    assert "done" not in names
    error = next(data for event, data in events if event == "error")
    assert error["code"] == "LLM_FAILED"
    messages = _messages(conversation["id"])
    assert messages[-1].role == "assistant"
    assert messages[-1].content == "半句"
    assert messages[-1].status == "partial"


def test_cancel_persists_partial(
    database: None,
    created_kbs: list[int],
    created_conversations: list[tuple[int, str]],
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    user_id = _user()
    conversation = _create_conversation(client, user_id, kb_id)
    created_conversations.append((conversation["id"], user_id))
    monkeypatch.setattr("app.services.ask.graph_search", _empty_graph)
    llm = FakeAskLlm(tokens=("一", "二", "三"))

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
    seen: list[tuple[str, dict]] = []
    for item in events:
        seen.append(item)
        if item[0] == "delta":
            cancel.set()
            break
    for item in events:
        seen.append(item)

    names = [event for event, _ in seen]
    assert names.count("delta") == 1
    assert "done" not in names
    messages = _messages(conversation["id"])
    assert messages[-1].role == "assistant"
    assert messages[-1].content == "一"
    assert messages[-1].status == "partial"


def test_ask_rejects_foreign_conversation(
    client: TestClient,
    database: None,
    created_kbs: list[int],
    created_conversations: list[tuple[int, str]],
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    owner = _user()
    conversation = _create_conversation(client, owner, kb_id)
    created_conversations.append((conversation["id"], owner))

    resp = client.post(
        f"/api/conversations/{conversation['id']}/ask",
        headers=_headers(_user()),
        json={"question": "你好"},
    )

    assert resp.status_code == 404
    assert resp.json()["code"] == "CONV_NOT_FOUND"
    assert _messages(conversation["id"]) == []

    blank = client.post(
        f"/api/conversations/{conversation['id']}/ask",
        headers=_headers(owner),
        json={"question": "   "},
    )
    assert blank.status_code == 422
