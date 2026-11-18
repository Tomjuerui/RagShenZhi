import hashlib
import json
import math
import threading
from collections.abc import Iterator
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import func, select

from app.config import get_settings
from app.db import get_session_factory
from app.main import app
from app.models import KB, Chunk, Document, IndexTriggerIn
from app.rag.graph_store import GraphStoreError, GraphWriteStats
from app.services.indexing import run_index_job

pytestmark = pytest.mark.integration

USER_HEADERS = {"X-User-Id": "index-test-user"}
DIM = 512


class CharCounter:
    def count(self, text: str) -> int:
        return len(text)

    def split(self, text: str, max_tokens: int) -> list[str]:
        return [text[i : i + max_tokens] for i in range(0, len(text), max_tokens)]

    def tail(self, text: str, token_count: int) -> str:
        return text[-token_count:] if token_count > 0 else ""


COUNTER = CharCounter()


class FakeEmbedder:
    dimension = DIM

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.fail:
            raise RuntimeError("embedding boom")
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode()).digest()
            raw = [((digest[i % len(digest)] - 127.5) / 127.5) for i in range(DIM)]
            norm = math.sqrt(sum(value * value for value in raw))
            vectors.append([value / norm for value in raw])
        return vectors


class BlockingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.started.set()
        assert self.release.wait(5)
        return super().embed_documents(texts)


VALID_GRAPH_JSON = json.dumps(
    {
        "entities": [
            {"name": "张伟", "type": "PERSON", "description": "负责人"}
        ],
        "relations": [],
    },
    ensure_ascii=False,
)


class FakeGraphLlm:
    def __init__(self, invalid: bool = False) -> None:
        self.invalid = invalid
        self.calls = 0

    def chat(self, messages, *, timeout=None, temperature=0.0, max_tokens=4096):
        self.calls += 1
        if self.invalid:
            return "not json"
        return VALID_GRAPH_JSON


class FakeGraphStore:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[int, int, list[int], list]] = []

    def replace_document_graph(
        self, kb_id, doc_id, old_chunk_ids, extractions
    ):
        self.calls.append((kb_id, doc_id, old_chunk_ids, extractions))
        if self.fail:
            raise GraphStoreError("neo4j boom")
        return GraphWriteStats(
            entities=sum(len(extraction.entities) for _, extraction in extractions),
            relations=sum(
                len(extraction.relations) for _, extraction in extractions
            ),
            skipped_entities=0,
            skipped_relations=0,
        )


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
        kb = KB(name=f"index-kb-{uuid4().hex[:8]}")
        session.add(kb)
        session.commit()
        session.refresh(kb)
        return kb.id
    finally:
        session.close()


def _create_document(kb_id: int, content: str) -> int:
    session = get_session_factory()()
    try:
        document = Document(kb_id=kb_id, title="doc.txt", content=content)
        session.add(document)
        session.commit()
        session.refresh(document)
        return document.id
    finally:
        session.close()


def _document(doc_id: int) -> Document:
    session = get_session_factory()()
    try:
        document = session.get(Document, doc_id)
        assert document is not None
        session.expunge(document)
        return document
    finally:
        session.close()


def _set_status(doc_id: int, status: str, retry_count: int = 0) -> None:
    session = get_session_factory()()
    try:
        document = session.get(Document, doc_id)
        assert document is not None
        document.embed_status = status
        document.retry_count = retry_count
        session.commit()
    finally:
        session.close()


def _set_graph_status(
    doc_id: int, status: str, retry_count: int | None = None
) -> None:
    session = get_session_factory()()
    try:
        document = session.get(Document, doc_id)
        assert document is not None
        document.graph_status = status
        if retry_count is not None:
            document.retry_count = retry_count
        session.commit()
    finally:
        session.close()


def _chunk_count(doc_id: int) -> int:
    session = get_session_factory()()
    try:
        return session.scalar(
            select(func.count()).select_from(Chunk).where(Chunk.doc_id == doc_id)
        ) or 0
    finally:
        session.close()


def _chunk_contents(doc_id: int) -> list[str]:
    session = get_session_factory()()
    try:
        return list(
            session.scalars(
                select(Chunk.content).where(Chunk.doc_id == doc_id).order_by(Chunk.id)
            )
        )
    finally:
        session.close()


def _post_index(client: TestClient, doc_id: int, payload: dict[str, object]):
    return client.post(
        f"/api/documents/{doc_id}/index",
        headers=USER_HEADERS,
        json=payload,
    )


def test_types_deduplicated() -> None:
    payload = IndexTriggerIn(types=["vector", "vector", "graph"])
    assert payload.types == ["vector", "graph"]


def test_types_reject_empty() -> None:
    with pytest.raises(ValidationError):
        IndexTriggerIn(types=[])


def test_types_reject_unknown() -> None:
    with pytest.raises(ValidationError):
        IndexTriggerIn(types=["foo"])


def test_index_success(created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "甲" * 1200)

    embedder = FakeEmbedder()
    run_index_job(doc_id, embedder, COUNTER)

    assert _document(doc_id).embed_status == "done"
    assert _chunk_count(doc_id) == 3
    assert len(embedder.calls) == 1
    assert len(embedder.calls[0]) == 3

    session = get_session_factory()()
    try:
        chunks = list(session.scalars(select(Chunk).where(Chunk.doc_id == doc_id)))
        assert all(chunk.token_count <= 500 for chunk in chunks)
    finally:
        session.close()


def test_reindex_five_times_keeps_row_count(created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "甲" * 1200)

    run_index_job(doc_id, FakeEmbedder(), COUNTER)
    first_count = _chunk_count(doc_id)
    assert first_count == 3

    for _ in range(4):
        run_index_job(doc_id, FakeEmbedder(), COUNTER)
        assert _chunk_count(doc_id) == first_count


def test_failure_keeps_old_chunks(created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "甲" * 1200)

    run_index_job(doc_id, FakeEmbedder(), COUNTER)
    before = _chunk_contents(doc_id)
    assert before

    run_index_job(doc_id, FakeEmbedder(fail=True), COUNTER)

    document = _document(doc_id)
    assert document.embed_status == "failed"
    assert document.error is not None and document.error.startswith("VECTOR: IDX_")
    assert document.retry_count == 1
    assert _chunk_contents(doc_id) == before


def test_retry_count_capped(created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "甲" * 1200)

    for _ in range(4):
        run_index_job(doc_id, FakeEmbedder(fail=True), COUNTER)

    assert _document(doc_id).retry_count == 3


def test_lock_is_exclusive(created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "甲" * 1200)

    blocking = BlockingEmbedder()
    thread = threading.Thread(target=run_index_job, args=(doc_id, blocking, COUNTER))
    thread.start()
    try:
        assert blocking.started.wait(5)

        second = FakeEmbedder()
        run_index_job(doc_id, second, COUNTER)
        assert second.calls == []
    finally:
        blocking.release.set()
        thread.join(10)

    assert not thread.is_alive()
    assert _document(doc_id).embed_status == "done"


def test_trigger_document_not_found(client: TestClient) -> None:
    resp = _post_index(client, 999999999, {"types": ["vector"]})
    assert resp.status_code == 404
    assert resp.json()["code"] == "DOC_NOT_FOUND"


def test_trigger_while_running_conflict(
    client: TestClient, created_kbs: list[int]
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "hello")
    _set_status(doc_id, "running")

    resp = _post_index(client, doc_id, {"types": ["vector"]})
    assert resp.status_code == 409
    assert resp.json()["code"] == "IDX_ALREADY_RUNNING"


def test_trigger_done_without_force_is_noop(
    client: TestClient, created_kbs: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "hello")
    _set_status(doc_id, "done")
    calls: list[tuple[int, tuple[str, ...]]] = []
    monkeypatch.setattr("app.api.indexing.is_index_inflight", lambda _: False)
    monkeypatch.setattr(
        "app.api.indexing.submit_index_job",
        lambda value, types: calls.append((value, types)) or True,
    )

    resp = _post_index(client, doc_id, {"types": ["vector"]})
    assert resp.status_code == 200
    assert resp.json()["scheduled"] is False
    assert calls == []


def test_trigger_force_reindex(
    client: TestClient, created_kbs: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "hello")
    _set_status(doc_id, "done")
    calls: list[tuple[int, tuple[str, ...]]] = []
    monkeypatch.setattr("app.api.indexing.is_index_inflight", lambda _: False)
    monkeypatch.setattr(
        "app.api.indexing.submit_index_job",
        lambda value, types: calls.append((value, types)) or True,
    )

    resp = _post_index(client, doc_id, {"types": ["vector"], "force": True})
    assert resp.status_code == 202
    assert resp.json()["scheduled"] is True
    assert calls == [(doc_id, ("vector",))]
    assert _document(doc_id).embed_status == "pending"


def test_trigger_retry_limit_requires_force(
    client: TestClient, created_kbs: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "hello")
    _set_status(doc_id, "failed", retry_count=3)
    calls: list[tuple[int, tuple[str, ...]]] = []
    monkeypatch.setattr("app.api.indexing.is_index_inflight", lambda _: False)
    monkeypatch.setattr(
        "app.api.indexing.submit_index_job",
        lambda value, types: calls.append((value, types)) or True,
    )

    resp = _post_index(client, doc_id, {"types": ["vector"]})
    assert resp.status_code == 409
    assert resp.json()["code"] == "IDX_RETRY_LIMIT_EXCEEDED"
    assert calls == []

    resp = _post_index(client, doc_id, {"types": ["vector"], "force": True})
    assert resp.status_code == 202
    assert calls == [(doc_id, ("vector",))]
    document = _document(doc_id)
    assert document.embed_status == "pending"
    assert document.retry_count == 0


def test_upload_auto_index_submits(
    client: TestClient, created_kbs: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    calls: list[tuple[int, tuple[str, ...]]] = []
    monkeypatch.setattr(
        "app.api.documents.submit_index_job",
        lambda value, types=("vector", "graph"): calls.append((value, types))
        or True,
    )

    resp = client.post(
        f"/api/kbs/{kb_id}/documents",
        headers=USER_HEADERS,
        files={"file": ("a.txt", b"hello", "text/plain")},
        data={"index": "true"},
    )
    assert resp.status_code == 201
    assert calls == [(resp.json()["id"], ("vector", "graph"))]


def test_upload_without_index_does_not_submit(
    client: TestClient, created_kbs: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    calls: list[tuple[int, tuple[str, ...]]] = []
    monkeypatch.setattr(
        "app.api.documents.submit_index_job",
        lambda value, types=("vector", "graph"): calls.append((value, types))
        or True,
    )

    resp = client.post(
        f"/api/kbs/{kb_id}/documents",
        headers=USER_HEADERS,
        files={"file": ("a.txt", b"hello", "text/plain")},
        data={"index": "false"},
    )
    assert resp.status_code == 201
    assert calls == []


def test_both_branches_done(created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "甲" * 1200)
    store = FakeGraphStore()
    llm = FakeGraphLlm()

    run_index_job(
        doc_id,
        FakeEmbedder(),
        COUNTER,
        types=("vector", "graph"),
        llm=llm,
        graph_store=store,
    )

    document = _document(doc_id)
    assert document.embed_status == "done"
    assert document.graph_status == "done"
    assert document.error is None
    assert document.retry_count == 0
    assert _chunk_count(doc_id) == 3
    assert len(store.calls) == 1
    assert len(store.calls[0][3]) == 3


def test_graph_failure_keeps_vector_done(created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "甲" * 1200)
    store = FakeGraphStore(fail=True)

    run_index_job(
        doc_id,
        FakeEmbedder(),
        COUNTER,
        types=("vector", "graph"),
        llm=FakeGraphLlm(),
        graph_store=store,
    )

    document = _document(doc_id)
    assert document.embed_status == "done"
    assert document.graph_status == "failed"
    assert document.error is not None and document.error.startswith("GRAPH:")
    assert document.retry_count == 1
    assert _chunk_count(doc_id) == 3


def test_vector_failure_graph_still_runs(created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "甲" * 1200)
    run_index_job(doc_id, FakeEmbedder(), COUNTER)
    before = _chunk_contents(doc_id)
    store = FakeGraphStore()

    run_index_job(
        doc_id,
        FakeEmbedder(fail=True),
        COUNTER,
        types=("vector", "graph"),
        llm=FakeGraphLlm(),
        graph_store=store,
    )

    document = _document(doc_id)
    assert document.embed_status == "failed"
    assert document.graph_status == "done"
    assert document.error is not None and document.error.startswith("VECTOR:")
    assert document.retry_count == 1
    assert _chunk_contents(doc_id) == before
    assert len(store.calls) == 1


def test_graph_only_uses_existing_chunks(created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "甲" * 1200)
    run_index_job(doc_id, FakeEmbedder(), COUNTER)
    store = FakeGraphStore()

    run_index_job(
        doc_id,
        types=("graph",),
        llm=FakeGraphLlm(),
        graph_store=store,
    )

    document = _document(doc_id)
    assert document.embed_status == "done"
    assert document.graph_status == "done"
    assert _chunk_count(doc_id) == 3
    assert len(store.calls) == 1


def test_graph_only_without_chunks_fails(created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "hello")
    store = FakeGraphStore()

    run_index_job(
        doc_id,
        types=("graph",),
        llm=FakeGraphLlm(),
        graph_store=store,
    )

    document = _document(doc_id)
    assert document.embed_status == "pending"
    assert document.graph_status == "failed"
    assert document.error is not None and "IDX_GRAPH_NO_CHUNKS" in document.error
    assert document.retry_count == 1
    assert store.calls == []


def test_all_chunks_skipped_marks_graph_done(created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "甲" * 1200)
    run_index_job(doc_id, FakeEmbedder(), COUNTER)
    store = FakeGraphStore()
    llm = FakeGraphLlm(invalid=True)

    run_index_job(
        doc_id,
        types=("graph",),
        llm=llm,
        graph_store=store,
    )

    document = _document(doc_id)
    assert document.graph_status == "done"
    assert document.error is None
    assert document.retry_count == 0
    assert store.calls == []


def test_both_branches_fail_combines_error(created_kbs: list[int]) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "甲" * 1200)
    run_index_job(doc_id, FakeEmbedder(), COUNTER)

    run_index_job(
        doc_id,
        FakeEmbedder(fail=True),
        COUNTER,
        types=("vector", "graph"),
        llm=FakeGraphLlm(),
        graph_store=FakeGraphStore(fail=True),
    )

    document = _document(doc_id)
    assert document.embed_status == "failed"
    assert document.graph_status == "failed"
    assert document.error is not None
    assert "VECTOR:" in document.error
    assert "GRAPH:" in document.error
    assert document.retry_count == 1


def test_trigger_schedules_only_pending_branch(
    client: TestClient, created_kbs: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "hello")
    _set_status(doc_id, "done")
    calls: list[tuple[int, tuple[str, ...]]] = []
    monkeypatch.setattr("app.api.indexing.is_index_inflight", lambda _: False)
    monkeypatch.setattr(
        "app.api.indexing.submit_index_job",
        lambda value, types: calls.append((value, types)) or True,
    )

    resp = _post_index(client, doc_id, {"types": ["vector", "graph"]})

    assert resp.status_code == 202
    assert calls == [(doc_id, ("graph",))]
    document = _document(doc_id)
    assert document.embed_status == "done"
    assert document.graph_status == "pending"


def test_trigger_graph_running_conflict(
    client: TestClient, created_kbs: list[int]
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "hello")
    _set_graph_status(doc_id, "running")

    resp = _post_index(client, doc_id, {"types": ["graph"]})

    assert resp.status_code == 409
    assert resp.json()["code"] == "IDX_ALREADY_RUNNING"


def test_trigger_force_both(
    client: TestClient, created_kbs: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id, "hello")
    _set_status(doc_id, "done")
    _set_graph_status(doc_id, "done")
    calls: list[tuple[int, tuple[str, ...]]] = []
    monkeypatch.setattr("app.api.indexing.is_index_inflight", lambda _: False)
    monkeypatch.setattr(
        "app.api.indexing.submit_index_job",
        lambda value, types: calls.append((value, types)) or True,
    )

    resp = _post_index(
        client, doc_id, {"types": ["vector", "graph"], "force": True}
    )

    assert resp.status_code == 202
    assert calls == [(doc_id, ("vector", "graph"))]
    document = _document(doc_id)
    assert document.embed_status == "pending"
    assert document.graph_status == "pending"
    assert document.retry_count == 0
