from collections.abc import Iterator
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from neo4j import Driver, GraphDatabase

from app.config import get_settings
from app.db import get_session_factory
from app.errors import AppError
from app.main import app
from app.models import KB, Document
from app.rag.graph_extract import GraphExtraction
from app.rag.graph_store import (
    GraphStoreError,
    Neo4jGraphStore,
    close_graph_store,
    get_graph_store,
)
from app.services.graph_view import get_document_graph

pytestmark = pytest.mark.integration

USER_HEADERS = {"X-User-Id": "graph-view-test"}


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
        kb = KB(name=f"graph-view-kb-{uuid4().hex[:8]}")
        session.add(kb)
        session.commit()
        session.refresh(kb)
        return kb.id
    finally:
        session.close()


def _create_document(kb_id: int, title: str = "graph.txt") -> int:
    session = get_session_factory()()
    try:
        document = Document(kb_id=kb_id, title=title, content="seed")
        session.add(document)
        session.commit()
        session.refresh(document)
        return document.id
    finally:
        session.close()


def _seed(
    store: Neo4jGraphStore,
    kb_id: int,
    doc_id: int,
    entities: list[dict],
    relations: list[dict],
) -> None:
    extraction = GraphExtraction.model_validate(
        {"entities": entities, "relations": relations}
    )
    store.write_extraction(kb_id, doc_id, 1, extraction)


def _view(doc_id: int, max_vertices: int = 200, max_edges: int = 300):
    session = get_session_factory()()
    try:
        return get_document_graph(
            session, doc_id, max_vertices=max_vertices, max_edges=max_edges
        )
    finally:
        session.close()


def _two_entities() -> list[dict]:
    return [
        {"name": "张伟", "type": "PERSON", "description": "负责人"},
        {"name": "星河项目", "type": "PRODUCT", "description": "项目"},
    ]


def _one_relation() -> list[dict]:
    return [
        {
            "source": "张伟",
            "target": "星河项目",
            "description": "负责",
            "strength": 3,
        }
    ]


def test_graph_view_empty(
    store: Neo4jGraphStore, created_kbs: list[int]
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id)

    view = _view(doc_id)

    assert view.vertices == []
    assert view.edges == []
    assert view.truncated is False
    assert view.vertex_total == 0
    assert view.edge_total == 0


def test_graph_view_fields(
    store: Neo4jGraphStore, created_kbs: list[int]
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id)
    _seed(store, kb_id, doc_id, _two_entities(), _one_relation())

    view = _view(doc_id)

    assert len(view.vertices) == 2
    assert len(view.edges) == 1
    vertex_ids = {vertex.id for vertex in view.vertices}
    assert view.edges[0].source in vertex_ids
    assert view.edges[0].target in vertex_ids
    assert view.edges[0].id
    assert view.edges[0].weight == 3
    assert view.edges[0].chunk_ids == [1]
    assert {vertex.name for vertex in view.vertices} == {"张伟", "星河项目"}
    assert view.truncated is False


def test_graph_view_filters_by_document(
    store: Neo4jGraphStore, created_kbs: list[int]
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_one = _create_document(kb_id, "one.txt")
    doc_two = _create_document(kb_id, "two.txt")
    _seed(
        store,
        kb_id,
        doc_one,
        [{"name": "张伟", "type": "PERSON", "description": ""}],
        [],
    )
    _seed(
        store,
        kb_id,
        doc_two,
        [{"name": "李娜", "type": "PERSON", "description": ""}],
        [],
    )

    view = _view(doc_one)

    assert [vertex.name for vertex in view.vertices] == ["张伟"]


def test_graph_view_truncates_vertices(
    store: Neo4jGraphStore, created_kbs: list[int]
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id)
    entities = [
        {"name": name, "type": "OTHER", "description": ""}
        for name in ("A", "B", "C", "D")
    ]
    relations = [
        {"source": "A", "target": "B", "description": "", "strength": 3},
        {"source": "B", "target": "C", "description": "", "strength": 2},
        {"source": "C", "target": "D", "description": "", "strength": 1},
    ]
    _seed(store, kb_id, doc_id, entities, relations)

    view = _view(doc_id, max_vertices=2)

    assert len(view.vertices) == 2
    assert view.vertex_total == 4
    assert view.truncated is True


def test_graph_view_truncates_edges(
    store: Neo4jGraphStore, created_kbs: list[int]
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id)
    entities = [
        {"name": name, "type": "OTHER", "description": ""}
        for name in ("A", "B", "C", "D")
    ]
    relations = [
        {"source": "A", "target": "B", "description": "", "strength": 3},
        {"source": "B", "target": "C", "description": "", "strength": 2},
        {"source": "C", "target": "D", "description": "", "strength": 1},
    ]
    _seed(store, kb_id, doc_id, entities, relations)

    view = _view(doc_id, max_edges=1)

    assert len(view.edges) == 1
    assert view.edge_total == 3
    assert view.truncated is True


def test_graph_view_document_not_found() -> None:
    session = get_session_factory()()
    try:
        with pytest.raises(AppError) as exc:
            get_document_graph(session, 999999999)
    finally:
        session.close()

    assert exc.value.code == "DOC_NOT_FOUND"
    assert exc.value.status_code == 404


def test_graph_view_api(
    store: Neo4jGraphStore,
    client: TestClient,
    created_kbs: list[int],
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id)
    _seed(store, kb_id, doc_id, _two_entities(), _one_relation())

    resp = client.get(
        f"/api/documents/{doc_id}/graph", headers=USER_HEADERS
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["doc_id"] == doc_id
    assert len(body["vertices"]) == 2
    assert len(body["edges"]) == 1
    assert body["vertex_total"] == 2
    assert body["edge_total"] == 1
    assert body["truncated"] is False


def test_graph_view_store_error(
    client: TestClient,
    created_kbs: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_id = _create_kb()
    created_kbs.append(kb_id)
    doc_id = _create_document(kb_id)

    class FailingStore:
        def fetch_document_graph(self, *args, **kwargs):
            raise GraphStoreError("neo4j boom")

    monkeypatch.setattr(
        "app.services.graph_view.get_graph_store", lambda: FailingStore()
    )

    resp = client.get(
        f"/api/documents/{doc_id}/graph", headers=USER_HEADERS
    )

    assert resp.status_code == 500
    assert resp.json()["code"] == "GRAPH_READ_FAILED"
