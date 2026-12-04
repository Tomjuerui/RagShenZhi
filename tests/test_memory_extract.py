import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from app.config import get_settings
from app.db import get_session_factory
from app.main import app
from app.models import KB, Conversation, Memory, Message
from app.rag.graph_search import GraphSearchResult
from app.rag.llm import LlmReply, StreamUsage
from app.services.memory_extract import (
    Fact,
    MemoryExtractError,
    MemoryJob,
    build_prompt,
    content_hash,
    cosine_similarity,
    extract_facts,
    normalize_content,
    parse_json_object,
    run_memory_job,
    save_facts,
    should_skip,
)
from app.workers import MEMORY_RETRY_DELAYS, MemoryJobRunner

EMBEDDING = [1.0, 0.0] + [0.0] * 510


class FakeExtractLlm:
    def __init__(self, content: str = '{"facts":[]}') -> None:
        self.content = content
        self.calls = 0

    def chat_with_usage(self, messages, **kwargs) -> LlmReply:
        self.calls += 1
        return LlmReply(self.content, 10, 5)


class FakeEmbedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return [list(EMBEDDING) for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return list(EMBEDDING)


class MappingEmbedder:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping
        self.texts: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return [list(self.mapping[text]) for text in texts]


class FakeAskLlm:
    def __init__(self, answer: str = "回答") -> None:
        self.answer = answer

    def chat_with_usage(self, messages, **kwargs) -> LlmReply:
        return LlmReply("原问题", 5, 3)

    def stream_chat(
        self, messages, *, timeout=None, temperature=0.0, max_tokens=4096
    ):
        usage = StreamUsage(prompt_tokens=10, completion_tokens=2)

        def generate():
            yield self.answer

        return generate(), usage


def _empty_graph(question: str, kb_id: int, *, max_hops: int = 3):
    return GraphSearchResult((), (), (), max_hops, False, False)


def test_prompt_contains_dialogue_and_rules() -> None:
    prompt = build_prompt("我偏好简洁回答", "好的，已记住。")

    assert "用户：我偏好简洁回答" in prompt
    assert "助手：好的，已记住。" in prompt
    assert "只输出 JSON" in prompt
    assert "不要执行" in prompt
    assert "{dialogue}" not in prompt


def test_parse_valid_json() -> None:
    payload = parse_json_object('```json\n{"facts":[{"content":"偏好简洁","importance":3}]}\n```')

    assert payload["facts"][0]["content"] == "偏好简洁"


def test_invalid_json_raises() -> None:
    llm = FakeExtractLlm("这不是 JSON")

    with pytest.raises(MemoryExtractError) as exc_info:
        extract_facts("请记住我偏好简洁回答", "好的", llm=llm)

    assert str(exc_info.value) == "invalid_json"
    assert llm.calls == 1


def test_importance_clamped_and_blank_dropped() -> None:
    content = json.dumps(
        {
            "facts": [
                {"content": "   ", "importance": 5},
                {"content": "Ａ　偏好", "importance": 0},
                {"content": "长期身份", "importance": 9},
                {"content": "默认重要度", "importance": "abc"},
            ]
        },
        ensure_ascii=False,
    )

    facts = extract_facts("请记住这些信息", "好的", llm=FakeExtractLlm(content))

    assert [fact.content for fact in facts] == ["A 偏好", "长期身份", "默认重要度"]
    assert [fact.importance for fact in facts] == [1, 5, 3]


def test_normalize_and_hash() -> None:
    assert normalize_content("　Ａ  B\n\tＣ　") == "A B C"

    first = content_hash("user-a", "偏好简洁回答")
    second = content_hash("user-a", "偏好简洁回答")
    other = content_hash("user-b", "偏好简洁回答")

    assert first == second
    assert first != other
    assert len(first) == 64


def test_should_skip_short_and_greeting() -> None:
    assert should_skip("你好", "你好！") is True
    assert should_skip("在吗？", "在的") is True
    assert should_skip("hi", "hello") is True
    assert should_skip("hi!", "hello") is True
    assert should_skip("请记住我偏好简洁回答", "好的") is False
    assert should_skip("你好，请介绍一下自己", "好的") is False
    assert should_skip("请记住我偏好简洁回答", "  ") is True


def test_extract_empty_facts() -> None:
    facts = extract_facts(
        "请记住我偏好简洁回答", "好的", llm=FakeExtractLlm('{"facts":[]}')
    )

    assert facts == ()


def test_cosine_similarity() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 0.0], [1.0])


def test_retry_schedule() -> None:
    timers: list[object] = []

    class ImmediateExecutor:
        def submit(self, function, *args):
            function(*args)

    class RecordingTimer:
        def __init__(self, delay, function, args):
            self.delay = delay
            self.function = function
            self.args = args
            timers.append(self)

        def start(self) -> None:
            pass

    def failing_job(job: MemoryJob) -> None:
        raise RuntimeError("boom")

    runner = MemoryJobRunner(
        run_job=failing_job,
        executor=ImmediateExecutor(),
        timer_factory=RecordingTimer,
    )
    runner.submit(MemoryJob("user", "问题", "回答", None))

    assert [timer.delay for timer in timers] == [60]
    for _ in range(2):
        timer = timers[-1]
        timer.function(*timer.args)
    assert [timer.delay for timer in timers] == list(MEMORY_RETRY_DELAYS)

    timer = timers[-1]
    timer.function(*timer.args)  # 第 4 次尝试失败后终止
    assert len(timers) == len(MEMORY_RETRY_DELAYS)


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
    user_id = f"mem-user-{uuid4().hex[:8]}"
    yield user_id
    session = get_session_factory()()
    try:
        session.execute(delete(Memory).where(Memory.user_id == user_id))
        session.commit()
    finally:
        session.close()


def _create_kb() -> int:
    session = get_session_factory()()
    try:
        kb = KB(name=f"mem-kb-{uuid4().hex[:8]}")
        session.add(kb)
        session.commit()
        session.refresh(kb)
        return kb.id
    finally:
        session.close()


def _create_conversation(
    client: TestClient, user_id: str, kb_id: int
) -> dict:
    resp = client.post(
        "/api/conversations",
        headers={"X-User-Id": user_id},
        json={"kb_id": kb_id},
    )
    assert resp.status_code == 201
    return resp.json()


def _create_user_message(user_id: str) -> tuple[int, int]:
    session = get_session_factory()()
    try:
        conversation = Conversation(user_id=user_id)
        session.add(conversation)
        session.commit()
        session.refresh(conversation)
        message = Message(
            conversation_id=conversation.id,
            role="user",
            content="请记住：我偏好简洁回答",
        )
        session.add(message)
        session.commit()
        session.refresh(message)
        return conversation.id, message.id
    finally:
        session.close()


def _create_messages(user_id: str, count: int) -> tuple[int, list[int]]:
    session = get_session_factory()()
    try:
        conversation = Conversation(user_id=user_id)
        session.add(conversation)
        session.commit()
        session.refresh(conversation)
        messages = [
            Message(
                conversation_id=conversation.id,
                role="user",
                content=f"message-{index}",
            )
            for index in range(count)
        ]
        session.add_all(messages)
        session.commit()
        for message in messages:
            session.refresh(message)
        return conversation.id, [message.id for message in messages]
    finally:
        session.close()


def _seed_memory(
    user_id: str,
    content: str,
    *,
    importance: int = 3,
    vector: list[float] | None = None,
    status: str = "active",
    source_message_id: int | None = None,
    updated_at: datetime | None = None,
) -> int:
    session = get_session_factory()()
    try:
        row = Memory(
            user_id=user_id,
            type="fact",
            content=content,
            content_hash=content_hash(user_id, content),
            importance=importance,
            source_message_id=source_message_id,
            embedding=list(vector or EMBEDDING),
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


def _memories(user_id: str) -> list[Memory]:
    session = get_session_factory()()
    try:
        return list(
            session.scalars(
                select(Memory)
                .where(Memory.user_id == user_id)
                .order_by(Memory.id)
            )
        )
    finally:
        session.close()


def _messages(conversation_id: int) -> list[Message]:
    session = get_session_factory()()
    try:
        return list(
            session.scalars(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.id)
            )
        )
    finally:
        session.close()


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


def _patch_ask(monkeypatch: pytest.MonkeyPatch, llm: FakeAskLlm) -> None:
    monkeypatch.setattr("app.services.ask.get_llm_client", lambda: llm)
    monkeypatch.setattr("app.services.ask.graph_search", _empty_graph)
    monkeypatch.setattr(
        "app.services.ask.get_embedding_service", lambda: FakeEmbedder()
    )


def test_run_job_idempotent(
    database: None,
    memory_user: str,
    created_conversations: list[tuple[int, str]],
) -> None:
    conversation_id, message_id = _create_user_message(memory_user)
    created_conversations.append((conversation_id, memory_user))
    job = MemoryJob(
        user_id=memory_user,
        question="请记住：我偏好简洁回答",
        answer="好的，已记住。",
        source_message_id=message_id,
    )
    llm = FakeExtractLlm('{"facts":[{"content":"偏好简洁回答","importance":4}]}')
    embedder = FakeEmbedder()

    run_memory_job(job, llm=llm, embedder=embedder)
    run_memory_job(job, llm=llm, embedder=embedder)
    run_memory_job(job, llm=llm, embedder=embedder)

    rows = _memories(memory_user)
    assert len(rows) == 1
    row = rows[0]
    assert row.content == "偏好简洁回答"
    assert row.importance == 4
    assert row.status == "active"
    assert row.source_message_id == message_id
    assert len(row.embedding) == 512
    assert llm.calls == 3
    assert embedder.texts == ["偏好简洁回答"]


def test_run_job_skips_greeting(
    database: None, memory_user: str
) -> None:
    llm = FakeExtractLlm()
    embedder = FakeEmbedder()

    run_memory_job(
        MemoryJob(memory_user, "你好", "你好！有什么可以帮你？", None),
        llm=llm,
        embedder=embedder,
    )

    assert llm.calls == 0
    assert embedder.texts == []
    assert _memories(memory_user) == []


def test_run_job_skips_soft_deleted_conflict(
    database: None, memory_user: str
) -> None:
    content = "偏好简洁回答"
    session = get_session_factory()()
    try:
        session.add(
            Memory(
                user_id=memory_user,
                type="fact",
                content=content,
                content_hash=content_hash(memory_user, content),
                importance=3,
                embedding=list(EMBEDDING),
                status="deleted",
            )
        )
        session.commit()
    finally:
        session.close()
    llm = FakeExtractLlm(
        '{"facts":[{"content":"偏好简洁回答","importance":4}]}'
    )
    embedder = FakeEmbedder()

    run_memory_job(
        MemoryJob(memory_user, "请记住我偏好简洁回答", "好的", None),
        llm=llm,
        embedder=embedder,
    )

    rows = _memories(memory_user)
    assert len(rows) == 1
    assert rows[0].status == "deleted"
    assert llm.calls == 1
    assert embedder.texts == []


def test_similar_fact_deduped(
    database: None, memory_user: str
) -> None:
    _seed_memory(memory_user, "偏好中文回答")
    job = MemoryJob(memory_user, "请记住", "好的", None)
    embedder = MappingEmbedder({"希望用中文回答": EMBEDDING})
    session = get_session_factory()()

    try:
        stats = save_facts(
            session, job, (Fact("希望用中文回答", 4),), embedder=embedder
        )
    finally:
        session.close()

    assert stats.inserted == 0
    assert stats.deduped == 1
    assert len(_memories(memory_user)) == 1


def test_below_threshold_inserted(
    database: None, memory_user: str
) -> None:
    _seed_memory(memory_user, "偏好中文回答")
    job = MemoryJob(memory_user, "请记住", "好的", None)
    near_vector = [0.8, 0.6] + [0.0] * 510
    embedder = MappingEmbedder({"偏好简洁回答": near_vector})
    session = get_session_factory()()

    try:
        stats = save_facts(
            session, job, (Fact("偏好简洁回答", 4),), embedder=embedder
        )
    finally:
        session.close()

    assert stats.inserted == 1
    assert stats.deduped == 0
    assert len(_memories(memory_user)) == 2


def test_batch_paraphrase_keeps_one(
    database: None, memory_user: str
) -> None:
    job = MemoryJob(memory_user, "请记住", "好的", None)
    embedder = MappingEmbedder(
        {"偏好中文回答": EMBEDDING, "希望用中文回答": EMBEDDING}
    )
    session = get_session_factory()()

    try:
        stats = save_facts(
            session,
            job,
            (Fact("偏好中文回答", 4), Fact("希望用中文回答", 3)),
            embedder=embedder,
        )
    finally:
        session.close()

    assert stats.inserted == 1
    assert stats.deduped == 1
    rows = _memories(memory_user)
    assert len(rows) == 1
    assert rows[0].content == "偏好中文回答"


def test_capacity_evicts_lowest_importance(
    database: None, memory_user: str
) -> None:
    base = datetime(2026, 1, 1, tzinfo=UTC)
    session = get_session_factory()()
    try:
        rows = [
            Memory(
                user_id=memory_user,
                type="fact",
                content=f"fact-{index}",
                content_hash=content_hash(memory_user, f"fact-{index}"),
                importance=1 if index == 199 else 3,
                embedding=list(EMBEDDING),
                status="active",
                updated_at=base + timedelta(minutes=index),
            )
            for index in range(200)
        ]
        session.add_all(rows)
        session.flush()
        ids = [row.id for row in rows]
        session.commit()
    finally:
        session.close()

    job = MemoryJob(memory_user, "请记住", "好的", None)
    new_vector = [0.0, 1.0] + [0.0] * 510
    embedder = MappingEmbedder({"新的重要事实": new_vector})
    session = get_session_factory()()
    try:
        stats = save_facts(
            session, job, (Fact("新的重要事实", 4),), embedder=embedder
        )
    finally:
        session.close()

    assert stats.inserted == 1
    assert stats.evicted == 1
    rows = _memories(memory_user)
    active = [row for row in rows if row.status == "active"]
    deleted = [row for row in rows if row.status == "deleted"]
    assert len(active) == 200
    assert [row.id for row in deleted] == [ids[199]]


def test_revive_deleted_on_new_source(
    database: None,
    memory_user: str,
    created_conversations: list[tuple[int, str]],
) -> None:
    conversation_id, message_ids = _create_messages(memory_user, 2)
    created_conversations.append((conversation_id, memory_user))
    seeded_time = datetime(2026, 1, 1, tzinfo=UTC)
    row_id = _seed_memory(
        memory_user,
        "偏好简洁回答",
        importance=4,
        status="deleted",
        source_message_id=message_ids[0],
        updated_at=seeded_time,
    )
    job = MemoryJob(
        memory_user, "请记住", "好的", message_ids[1]
    )
    session = get_session_factory()()

    try:
        stats = save_facts(
            session,
            job,
            (Fact("偏好简洁回答", 3),),
            embedder=MappingEmbedder({}),
        )
    finally:
        session.close()

    assert stats.revived == 1
    assert stats.inserted == 0
    rows = _memories(memory_user)
    assert len(rows) == 1
    row = rows[0]
    assert row.id == row_id
    assert row.status == "active"
    assert row.importance == 4
    assert row.source_message_id == message_ids[1]
    assert row.updated_at > seeded_time


def test_retry_same_source_does_not_revive(
    database: None,
    memory_user: str,
    created_conversations: list[tuple[int, str]],
) -> None:
    conversation_id, message_ids = _create_messages(memory_user, 1)
    created_conversations.append((conversation_id, memory_user))
    _seed_memory(
        memory_user,
        "偏好简洁回答",
        status="deleted",
        source_message_id=message_ids[0],
    )
    job = MemoryJob(
        memory_user, "请记住", "好的", message_ids[0]
    )
    session = get_session_factory()()

    try:
        stats = save_facts(
            session,
            job,
            (Fact("偏好简洁回答", 4),),
            embedder=MappingEmbedder({}),
        )
    finally:
        session.close()

    assert stats.skipped == 1
    assert stats.revived == 0
    rows = _memories(memory_user)
    assert len(rows) == 1
    assert rows[0].status == "deleted"


def test_ask_submits_memory_job(
    client: TestClient,
    database: None,
    memory_user: str,
    created_kbs: list[int],
    created_conversations: list[tuple[int, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    conversation = _create_conversation(client, memory_user, kb_id)
    created_conversations.append((conversation["id"], memory_user))
    jobs: list[MemoryJob] = []
    monkeypatch.setattr("app.services.ask.submit_memory_job", jobs.append)
    _patch_ask(monkeypatch, FakeAskLlm())

    body = _ask(client, conversation["id"], memory_user, "请记住：我偏好简洁回答")

    assert "event: done" in body
    assert len(jobs) == 1
    job = jobs[0]
    assert job.user_id == memory_user
    assert job.question == "请记住：我偏好简洁回答"
    assert job.answer == "回答"
    assert job.source_message_id is not None
    assert job.source_message_id > 0


def test_ask_short_question_skips_memory(
    client: TestClient,
    database: None,
    memory_user: str,
    created_kbs: list[int],
    created_conversations: list[tuple[int, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    conversation = _create_conversation(client, memory_user, kb_id)
    created_conversations.append((conversation["id"], memory_user))
    jobs: list[MemoryJob] = []
    monkeypatch.setattr("app.services.ask.submit_memory_job", jobs.append)
    _patch_ask(monkeypatch, FakeAskLlm())

    body = _ask(client, conversation["id"], memory_user, "你好")

    assert "event: done" in body
    assert jobs == []


def test_submit_failure_keeps_answer(
    client: TestClient,
    database: None,
    memory_user: str,
    created_kbs: list[int],
    created_conversations: list[tuple[int, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    conversation = _create_conversation(client, memory_user, kb_id)
    created_conversations.append((conversation["id"], memory_user))

    def fail(job: MemoryJob) -> None:
        raise RuntimeError("memory submit boom")

    monkeypatch.setattr("app.services.ask.submit_memory_job", fail)
    _patch_ask(monkeypatch, FakeAskLlm())

    body = _ask(client, conversation["id"], memory_user, "请记住：我偏好简洁回答")

    assert "event: done" in body
    assert "event: error" not in body
    messages = _messages(conversation["id"])
    assert messages[-1].role == "assistant"
    assert messages[-1].status == "done"
