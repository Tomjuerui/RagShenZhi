from collections.abc import Iterator
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from neo4j import Driver, GraphDatabase
from sqlalchemy import func, select

from app.config import get_settings
from app.db import get_session_factory
from app.main import app
from app.models import KB, Chunk, Document
from app.rag.graph_extract import GraphExtraction
from app.rag.graph_store import (
    GraphStoreError,
    Neo4jGraphStore,
    close_graph_store,
    get_graph_store,
)

pytestmark = pytest.mark.integration

USER_HEADERS = {"X-User-Id": "delete-test"}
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


@pytest.fixture(scope="module")
def driver() -> Iterator[Driver]:
    settings = get_settings()
    drv = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
    )
    try:
        drv.verify_connectivity()
    except Exception as exc:
        drv.close()
        pytest.skip(f"Neo4j 不可用，先执行 docker compose up -d：{exc}")
    yield drv
    drv.close()


@pytest.fixture(scope="module")
def store() -> Iterator[Neo4jGraphStore]:
    yield get_graph_store()
    close_graph_store()


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture()
def created_kbs(driver: Driver) -> Iterator[list[int]]:
    ids: list[int] = []
    yield ids
    session = get_session_factory()()
    try:
        for kb_id in ids:
            with driver.session() as neo_session:
                neo_session.run(
                    "MATCH (n {kb_id: $kb}) DETACH DELETE n", kb=kb_id
                ).consume()
            kb = session.get(KB, kb_id)
            if kb is not None:
                session.delete(kb)
        session.commit()
    finally:
        session.close()


def _create_kb() -> int:
    session = get_session_factory()()
    try:
        kb = KB(name=f"delete-kb-{uuid4().hex[:8]}")
        session.add(kb)
        session.commit()
        session.refresh(kb)
        return kb.id
    finally:
        session.close()


def _create_document(kb_id: int, title: str = "delete.txt") -> int:
    session = get_session_factory()()
    try:
        document = Document(kb_id=kb_id, title=title, content="seed")
        session.add(document)
        session.commit()
        session.refresh(document)
        return document.id
    finally:
        session.close()


def _add_chunk(kb_id: int, doc_id: int) -> int:
    session = get_session_factory()()
    try:
        chunk = Chunk(
            doc_id=doc_id,
            kb_id=kb_id,
            content="seed",
            token_count=1,
            embedding=EMBEDDING,
        )
        session.add(chunk)
        session.commit()
        session.refresh(chunk)
        return chunk.id
    finally:
        session.close()


def _seed(
    store: Neo4jGraphStore,
    kb_id: int,
    doc_id: int,
    chunk_id: int,
    entities: list[dict],
    relations: list[dict] | None = None,
) -> None:
    extraction = GraphExtraction.model_validate(
        {"entities": entities, "relations": relations or []}
    )
    store.write_extraction(kb_id, doc_id, chunk_id, extraction)


def _graph_counts(driver: Driver, kb_id: int) -> tuple[int, int]:
    with driver.session() as session:
        nodes = session.run(
            "MATCH (e:Entity {kb_id: $kb}) RETURN count(e) AS c", kb=kb_id
        ).single()["c"]
        rels = session.run(
            "MATCH ()-[r:REL {kb_id: $kb}]->() RETURN count(r) AS c", kb=kb_id
        ).single()["c"]
    return nodes, rels


def _entity_docs(driver: Driver, kb_id: int, norm_name: str) -> list[int]:
    with driver.session() as session:
        record = session.run(
            """
            MATCH (e:Entity {kb_id: $kb, norm_name: $norm})
            RETURN e.doc_ids AS doc_ids
            """,
            kb=kb_id,
            norm=norm_name,
        ).single()
    return list(record["doc_ids"]) if record else []


def _db_counts(kb_id: int) -> tuple[int, int]:
    session = get_session_factory()()
    try:
        documents = session.scalar(
            select(func.count())
            .select_from(Document)
            .where(Document.kb_id == kb_id)
        ) or 0
        chunks = session.scalar(
            select(func.count()).select_from(Chunk).where(Chunk.kb_id == kb_id)
        ) or 0
        return documents, chunks
    finally:
        session.close()


def test_delete_document_removes_chunks_and_graph(
    store: Neo4jGraphStore,
    driver: Driver,
    client: TestClient,
    created_kbs: list[int],
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id)
    chunk_id = _add_chunk(kb_id, doc_id)
    _seed(
        store,
        kb_id,
        doc_id,
        chunk_id,
        [{"name": "张伟", "type": "PERSON", "description": ""}],
    )

    resp = client.delete(f"/api/documents/{doc_id}", headers=USER_HEADERS)

    assert resp.status_code == 204
    assert _db_counts(kb_id) == (0, 0)
    assert _graph_counts(driver, kb_id) == (0, 0)


def test_delete_document_keeps_shared_entity(
    store: Neo4jGraphStore,
    driver: Driver,
    client: TestClient,
    created_kbs: list[int],
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_one = _create_document(kb_id, "one.txt")
    doc_two = _create_document(kb_id, "two.txt")
    chunk_one = _add_chunk(kb_id, doc_one)
    chunk_two = _add_chunk(kb_id, doc_two)
    _seed(
        store,
        kb_id,
        doc_one,
        chunk_one,
        [
            {"name": "A", "type": "OTHER", "description": ""},
            {"name": "B", "type": "OTHER", "description": ""},
        ],
    )
    _seed(
        store,
        kb_id,
        doc_two,
        chunk_two,
        [
            {"name": "B", "type": "OTHER", "description": ""},
            {"name": "C", "type": "OTHER", "description": ""},
        ],
    )

    resp = client.delete(f"/api/documents/{doc_one}", headers=USER_HEADERS)

    assert resp.status_code == 204
    with driver.session() as session:
        names = set(
            session.run(
                "MATCH (e:Entity {kb_id: $kb}) RETURN collect(e.norm_name) AS names",
                kb=kb_id,
            ).single()["names"]
        )
    assert names == {"B", "C"}
    assert _entity_docs(driver, kb_id, "B") == [doc_two]


def test_delete_document_running_conflict(
    client: TestClient, created_kbs: list[int]
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id)
    session = get_session_factory()()
    try:
        document = session.get(Document, doc_id)
        assert document is not None
        document.embed_status = "running"
        session.commit()
    finally:
        session.close()

    resp = client.delete(f"/api/documents/{doc_id}", headers=USER_HEADERS)

    assert resp.status_code == 409
    assert resp.json()["code"] == "IDX_ALREADY_RUNNING"
    assert _db_counts(kb_id) == (1, 0)


def test_delete_document_graph_failure_keeps_document(
    client: TestClient,
    created_kbs: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id)
    _add_chunk(kb_id, doc_id)

    class FailingStore:
        def delete_document_graph(self, *args, **kwargs):
            raise GraphStoreError("neo4j boom")

    monkeypatch.setattr(
        "app.services.documents.get_graph_store", lambda: FailingStore()
    )

    resp = client.delete(f"/api/documents/{doc_id}", headers=USER_HEADERS)

    assert resp.status_code == 500
    assert resp.json()["code"] == "GRAPH_DELETE_FAILED"
    assert _db_counts(kb_id) == (1, 1)


def test_delete_kb_removes_graph(
    store: Neo4jGraphStore,
    driver: Driver,
    client: TestClient,
    created_kbs: list[int],
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id)
    chunk_id = _add_chunk(kb_id, doc_id)
    _seed(
        store,
        kb_id,
        doc_id,
        chunk_id,
        [{"name": "张伟", "type": "PERSON", "description": ""}],
    )

    resp = client.delete(f"/api/kbs/{kb_id}", headers=USER_HEADERS)

    assert resp.status_code == 204
    assert _db_counts(kb_id) == (0, 0)
    assert _graph_counts(driver, kb_id) == (0, 0)


def test_delete_kb_keeps_other_kb_graph(
    store: Neo4jGraphStore,
    driver: Driver,
    client: TestClient,
    created_kbs: list[int],
) -> None:
    kb_one = _create_kb()
    kb_two = _create_kb()
    created_kbs.extend([kb_one, kb_two])
    doc_one = _create_document(kb_one)
    doc_two = _create_document(kb_two)
    chunk_one = _add_chunk(kb_one, doc_one)
    chunk_two = _add_chunk(kb_two, doc_two)
    _seed(
        store,
        kb_one,
        doc_one,
        chunk_one,
        [{"name": "A", "type": "OTHER", "description": ""}],
    )
    _seed(
        store,
        kb_two,
        doc_two,
        chunk_two,
        [{"name": "B", "type": "OTHER", "description": ""}],
    )

    resp = client.delete(f"/api/kbs/{kb_one}", headers=USER_HEADERS)

    assert resp.status_code == 204
    assert _graph_counts(driver, kb_one) == (0, 0)
    assert _graph_counts(driver, kb_two) == (1, 0)


def test_delete_kb_graph_failure_keeps_kb(
    driver: Driver,
    client: TestClient,
    created_kbs: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)

    class FailingStore:
        def delete_kb_graph(self, *args, **kwargs):
            raise GraphStoreError("neo4j boom")

    monkeypatch.setattr(
        "app.services.kbs.get_graph_store", lambda: FailingStore()
    )

    resp = client.delete(f"/api/kbs/{kb_id}", headers=USER_HEADERS)

    assert resp.status_code == 500
    assert resp.json()["code"] == "GRAPH_DELETE_FAILED"
    session = get_session_factory()()
    try:
        assert session.get(KB, kb_id) is not None
    finally:
        session.close()


def test_delete_document_not_found(client: TestClient) -> None:
    resp = client.delete("/api/documents/999999999", headers=USER_HEADERS)

    assert resp.status_code == 404
    assert resp.json()["code"] == "DOC_NOT_FOUND"
