import json
from collections.abc import Iterator
from uuid import uuid4

import pytest
from neo4j import Driver, GraphDatabase

from app.config import get_settings
from app.rag.graph_extract import GraphExtraction
from app.rag.graph_search import GraphSearchError, graph_search
from app.rag.graph_store import (
    GraphStoreError,
    GraphStoreTimeout,
    Neo4jGraphStore,
    close_graph_store,
    get_graph_store,
)

pytestmark = pytest.mark.integration


class QueryEntityLlm:
    def __init__(self, names: list[str], invalid: bool = False) -> None:
        self.names = names
        self.invalid = invalid

    def chat(self, messages, *, timeout=None, temperature=0.0, max_tokens=4096):
        if self.invalid:
            return "not json"
        return json.dumps(
            {
                "entities": [
                    {"name": name, "type": "OTHER", "description": ""}
                    for name in self.names
                ]
            },
            ensure_ascii=False,
        )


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
def kb_id(driver: Driver) -> Iterator[int]:
    value = uuid4().int % 1_000_000_000
    _cleanup(driver, value)
    yield value
    _cleanup(driver, value)


def _cleanup(driver: Driver, kb_id: int) -> None:
    with driver.session() as session:
        session.run(
            "MATCH (n {kb_id: $kb}) DETACH DELETE n", kb=kb_id
        ).consume()


def _seed(
    store: Neo4jGraphStore,
    kb_id: int,
    entities: list[dict],
    relations: list[dict],
) -> None:
    extraction = GraphExtraction.model_validate(
        {"entities": entities, "relations": relations}
    )
    store.write_extraction(kb_id, 1, 1, extraction)


def _chain_entities() -> list[dict]:
    return [
        {"name": "张 伟", "type": "PERSON", "description": "负责人"},
        {"name": "星河项目", "type": "PRODUCT", "description": "项目"},
        {"name": "星海公司", "type": "ORGANIZATION", "description": "公司"},
        {"name": "李娜", "type": "PERSON", "description": "财务总监"},
    ]


def _chain_relations() -> list[dict]:
    return [
        {"source": "张伟", "target": "星河项目", "description": "负责", "strength": 5},
        {"source": "星海公司", "target": "星河项目", "description": "提供资金", "strength": 4},
        {"source": "李娜", "target": "星海公司", "description": "任职", "strength": 3},
    ]


def test_three_hop_path(store: Neo4jGraphStore, kb_id: int) -> None:
    _seed(store, kb_id, _chain_entities(), _chain_relations())

    result = graph_search(
        "谁为张伟负责的项目提供资金？",
        kb_id,
        max_hops=3,
        llm=QueryEntityLlm(["张伟"]),
        store=store,
    )

    names = {entity.name: entity.hop for entity in result.entities}
    assert names == {"张 伟": 0, "星河项目": 1, "星海公司": 2, "李娜": 3}
    assert len(result.relations) == 3
    assert max(path.hop for path in result.paths) == 3
    name_by_key = {entity.key: entity.name for entity in result.entities}
    longest = max(result.paths, key=lambda path: path.hop)
    assert tuple(name_by_key[key] for key in longest.entity_keys) == (
        "张 伟",
        "星河项目",
        "星海公司",
        "李娜",
    )
    assert result.timed_out is False


def test_incoming_direction(store: Neo4jGraphStore, kb_id: int) -> None:
    _seed(store, kb_id, _chain_entities(), _chain_relations())

    result = graph_search(
        "谁负责星河项目？",
        kb_id,
        max_hops=1,
        llm=QueryEntityLlm(["星河项目"]),
        store=store,
    )

    hop_one = {entity.name for entity in result.entities if entity.hop == 1}
    assert "张 伟" in hop_one
    assert "星海公司" in hop_one


def test_per_hop_limit_truncates(store: Neo4jGraphStore, kb_id: int) -> None:
    entities = [{"name": "张伟", "type": "PERSON", "description": ""}]
    relations = []
    for index in range(5):
        name = f"项目{index}"
        entities.append({"name": name, "type": "PRODUCT", "description": ""})
        relations.append(
            {
                "source": "张伟",
                "target": name,
                "description": "负责",
                "strength": 1,
            }
        )
    _seed(store, kb_id, entities, relations)

    result = graph_search(
        "张伟负责哪些项目？",
        kb_id,
        per_hop_limit=2,
        llm=QueryEntityLlm(["张伟"]),
        store=store,
    )

    expanded = [entity for entity in result.entities if entity.hop > 0]
    assert len(expanded) <= 2
    assert result.truncated is True


def test_visited_prevents_cycle(store: Neo4jGraphStore, kb_id: int) -> None:
    entities = [
        {"name": "张伟", "type": "PERSON", "description": ""},
        {"name": "星河项目", "type": "PRODUCT", "description": ""},
        {"name": "星海公司", "type": "ORGANIZATION", "description": ""},
    ]
    relations = [
        {"source": "张伟", "target": "星河项目", "description": "负责", "strength": 5},
        {"source": "星河项目", "target": "张伟", "description": "回指", "strength": 1},
        {"source": "星河项目", "target": "星海公司", "description": "关联", "strength": 2},
    ]
    _seed(store, kb_id, entities, relations)

    result = graph_search(
        "张伟",
        kb_id,
        max_hops=3,
        llm=QueryEntityLlm(["张伟"]),
        store=store,
    )

    keys = [entity.key for entity in result.entities]
    assert len(keys) == len(set(keys))
    assert {entity.name for entity in result.entities} == {"张伟", "星河项目", "星海公司"}


def test_max_hops_limits_depth(store: Neo4jGraphStore, kb_id: int) -> None:
    _seed(store, kb_id, _chain_entities(), _chain_relations())

    result = graph_search(
        "张伟",
        kb_id,
        max_hops=2,
        llm=QueryEntityLlm(["张伟"]),
        store=store,
    )

    assert len(result.entities) == 3
    assert max(path.hop for path in result.paths) == 2


def test_no_entity_match(store: Neo4jGraphStore, kb_id: int) -> None:
    _seed(store, kb_id, _chain_entities(), _chain_relations())

    result = graph_search(
        "火星探测器什么时候发射？",
        kb_id,
        llm=QueryEntityLlm(["火星探测器"]),
        store=store,
    )

    assert result.entities == ()
    assert result.relations == ()
    assert result.timed_out is False


def test_invalid_llm_output_returns_empty(kb_id: int) -> None:
    class ErrorStore:
        def find_entities_by_names(self, *args, **kwargs):
            raise GraphStoreError("should not be called")

        def expand_entities(self, *args, **kwargs):
            raise GraphStoreError("should not be called")

    result = graph_search(
        "张伟",
        kb_id,
        llm=QueryEntityLlm([], invalid=True),
        store=ErrorStore(),
    )

    assert result.entities == ()
    assert result.timed_out is False


def test_timeout_returns_partial(kb_id: int) -> None:
    start_row = {
        "key": "kA",
        "id": "1",
        "name": "张伟",
        "norm_name": "张伟",
        "type": "PERSON",
        "description": "",
        "chunk_ids": [],
    }
    first_row = {
        "frontier_key": "kA",
        "neighbor_key": "kB",
        "neighbor_id": "2",
        "neighbor_name": "星河项目",
        "neighbor_type": "PRODUCT",
        "neighbor_description": "",
        "neighbor_chunk_ids": [],
        "source_key": "kA",
        "target_key": "kB",
        "rel_key": "r1",
        "rel_description": "负责",
        "weight": 5,
        "rel_chunk_ids": [],
    }

    class TimeoutStore:
        def __init__(self) -> None:
            self.calls = 0

        def find_entities_by_names(self, kb_id, names, limit, timeout):
            return [start_row]

        def expand_entities(self, kb_id, source_keys, visited, limit, timeout):
            self.calls += 1
            if self.calls == 1:
                return [first_row], False
            raise GraphStoreTimeout("timeout")

    result = graph_search(
        "张伟",
        kb_id,
        max_hops=3,
        llm=QueryEntityLlm(["张伟"]),
        store=TimeoutStore(),
    )

    assert len(result.entities) == 2
    assert len(result.relations) == 1
    assert result.timed_out is True


def test_graph_store_error_raises(kb_id: int) -> None:
    class ErrorStore:
        def find_entities_by_names(self, *args, **kwargs):
            raise GraphStoreError("neo4j boom")

        def expand_entities(self, *args, **kwargs):
            raise GraphStoreError("neo4j boom")

    with pytest.raises(GraphSearchError):
        graph_search(
            "张伟",
            kb_id,
            llm=QueryEntityLlm(["张伟"]),
            store=ErrorStore(),
        )
