from collections.abc import Iterator
from uuid import uuid4

import pytest
from neo4j import Driver, GraphDatabase

from app.config import get_settings
from app.rag.graph_extract import EntityType, GraphExtraction
from app.rag.graph_store import (
    Neo4jGraphStore,
    close_graph_store,
    entity_key,
    get_graph_store,
    relation_key,
)

pytestmark = pytest.mark.integration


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


def _extraction(entities: list[dict], relations: list[dict]) -> GraphExtraction:
    return GraphExtraction.model_validate(
        {"entities": entities, "relations": relations}
    )


def _entities(driver: Driver, kb_id: int) -> list[dict]:
    with driver.session() as session:
        records = session.run(
            """
            MATCH (e:Entity {kb_id: $kb})
            RETURN e.key AS key, e.name AS name, e.norm_name AS norm_name,
                   e.type AS type, e.description AS description,
                   e.doc_ids AS doc_ids, e.chunk_ids AS chunk_ids,
                   e.importance AS importance
            ORDER BY e.key
            """,
            kb=kb_id,
        )
        return [dict(record) for record in records]


def _relations(driver: Driver, kb_id: int) -> list[dict]:
    with driver.session() as session:
        records = session.run(
            """
            MATCH (s:Entity)-[r:REL {kb_id: $kb}]->(t:Entity)
            RETURN s.key AS source, t.key AS target, r.key AS key,
                   r.description AS description, r.weight AS weight,
                   r.doc_ids AS doc_ids, r.chunk_ids AS chunk_ids
            ORDER BY r.key
            """,
            kb=kb_id,
        )
        return [dict(record) for record in records]


def _two_entities() -> list[dict]:
    return [
        {"name": "张伟", "type": "PERSON", "description": "负责人"},
        {"name": "星河项目", "type": "PRODUCT", "description": "项目"},
    ]


def _one_relation(description: str = "负责", strength: int = 2) -> list[dict]:
    return [
        {
            "source": "张伟",
            "target": "星河项目",
            "description": description,
            "strength": strength,
        }
    ]


def test_write_creates_entities_and_relation(
    store: Neo4jGraphStore, driver: Driver, kb_id: int
) -> None:
    stats = store.write_extraction(
        kb_id, 1, 10, _extraction(_two_entities(), _one_relation())
    )

    assert stats.entities == 2
    assert stats.relations == 1
    assert stats.skipped_entities == 0
    assert stats.skipped_relations == 0

    entities = {item["norm_name"]: item for item in _entities(driver, kb_id)}
    assert set(entities) == {"张伟", "星河项目"}
    assert entities["张伟"]["key"] == entity_key(
        kb_id, EntityType.PERSON, "张伟"
    )
    assert entities["张伟"]["type"] == "PERSON"
    assert entities["张伟"]["doc_ids"] == [1]
    assert entities["张伟"]["chunk_ids"] == [10]
    assert entities["张伟"]["importance"] == 3

    relations = _relations(driver, kb_id)
    assert len(relations) == 1
    assert relations[0]["source"] == entity_key(kb_id, EntityType.PERSON, "张伟")
    assert relations[0]["target"] == entity_key(
        kb_id, EntityType.PRODUCT, "星河项目"
    )
    assert relations[0]["key"] == relation_key(
        kb_id,
        entity_key(kb_id, EntityType.PERSON, "张伟"),
        entity_key(kb_id, EntityType.PRODUCT, "星河项目"),
    )
    assert relations[0]["weight"] == 2
    assert relations[0]["doc_ids"] == [1]
    assert relations[0]["chunk_ids"] == [10]


def test_repeated_write_keeps_counts_and_accumulates_weight(
    store: Neo4jGraphStore, driver: Driver, kb_id: int
) -> None:
    extraction = _extraction(_two_entities(), _one_relation())

    store.write_extraction(kb_id, 1, 10, extraction)
    store.write_extraction(kb_id, 1, 10, extraction)

    assert len(_entities(driver, kb_id)) == 2
    relations = _relations(driver, kb_id)
    assert len(relations) == 1
    assert relations[0]["weight"] == 4
    assert relations[0]["doc_ids"] == [1]
    assert relations[0]["chunk_ids"] == [10]


def test_merges_doc_and_chunk_sources(
    store: Neo4jGraphStore, driver: Driver, kb_id: int
) -> None:
    extraction = _extraction(_two_entities(), _one_relation())

    store.write_extraction(kb_id, 1, 10, extraction)
    store.write_extraction(kb_id, 2, 20, extraction)

    relations = _relations(driver, kb_id)
    assert relations[0]["weight"] == 4
    assert relations[0]["doc_ids"] == [1, 2]
    assert relations[0]["chunk_ids"] == [10, 20]
    entities = {item["norm_name"]: item for item in _entities(driver, kb_id)}
    assert entities["张伟"]["doc_ids"] == [1, 2]
    assert entities["张伟"]["chunk_ids"] == [10, 20]


def test_merges_descriptions(
    store: Neo4jGraphStore, driver: Driver, kb_id: int
) -> None:
    first = _extraction(_two_entities(), _one_relation("负责"))
    second = _extraction(_two_entities(), _one_relation("是负责人"))

    store.write_extraction(kb_id, 1, 10, first)
    store.write_extraction(kb_id, 2, 20, second)

    relations = _relations(driver, kb_id)
    assert len(relations) == 1
    assert relations[0]["description"] == "负责；是负责人"
    entities = {item["norm_name"]: item for item in _entities(driver, kb_id)}
    assert entities["张伟"]["description"] == "负责人"


def test_normalizes_entity_names(
    store: Neo4jGraphStore, driver: Driver, kb_id: int
) -> None:
    store.write_extraction(
        kb_id,
        1,
        10,
        _extraction([{"name": "张 伟", "type": "PERSON", "description": ""}], []),
    )
    store.write_extraction(
        kb_id,
        1,
        20,
        _extraction([{"name": "张伟", "type": "PERSON", "description": ""}], []),
    )
    store.write_extraction(
        kb_id,
        1,
        30,
        _extraction([{"name": "ＡＢＣ", "type": "OTHER", "description": ""}], []),
    )
    store.write_extraction(
        kb_id,
        1,
        40,
        _extraction([{"name": "abc", "type": "OTHER", "description": ""}], []),
    )

    entities = {item["norm_name"]: item for item in _entities(driver, kb_id)}
    assert set(entities) == {"张伟", "ABC"}
    assert entities["张伟"]["chunk_ids"] == [10, 20]
    assert entities["ABC"]["chunk_ids"] == [30, 40]


def test_type_separates_entities(
    store: Neo4jGraphStore, driver: Driver, kb_id: int
) -> None:
    extraction = _extraction(
        [
            {"name": "张伟", "type": "PERSON", "description": ""},
            {"name": "张伟", "type": "ORGANIZATION", "description": ""},
        ],
        [],
    )

    store.write_extraction(kb_id, 1, 10, extraction)

    entities = _entities(driver, kb_id)
    assert len(entities) == 2
    assert {item["type"] for item in entities} == {"PERSON", "ORGANIZATION"}


def test_direction_separates_relations(
    store: Neo4jGraphStore, driver: Driver, kb_id: int
) -> None:
    extraction = _extraction(
        [
            {"name": "A", "type": "OTHER", "description": ""},
            {"name": "B", "type": "OTHER", "description": ""},
        ],
        [
            {"source": "A", "target": "B", "description": "去", "strength": 1},
            {"source": "B", "target": "A", "description": "回", "strength": 1},
        ],
    )

    stats = store.write_extraction(kb_id, 1, 10, extraction)

    assert stats.relations == 2
    relations = _relations(driver, kb_id)
    assert len(relations) == 2
    assert {item["source"] for item in relations} == {
        entity_key(kb_id, EntityType.OTHER, "A"),
        entity_key(kb_id, EntityType.OTHER, "B"),
    }


def test_missing_endpoint_is_skipped(
    store: Neo4jGraphStore, driver: Driver, kb_id: int
) -> None:
    extraction = _extraction(
        [{"name": "A", "type": "OTHER", "description": ""}],
        [{"source": "A", "target": "C", "description": "去", "strength": 1}],
    )

    stats = store.write_extraction(kb_id, 1, 10, extraction)

    assert stats.relations == 0
    assert stats.skipped_relations == 1
    assert _relations(driver, kb_id) == []


def test_empty_extraction_is_noop(
    store: Neo4jGraphStore, driver: Driver, kb_id: int
) -> None:
    stats = store.write_extraction(kb_id, 1, 10, GraphExtraction())

    assert stats.entities == 0
    assert stats.relations == 0
    assert stats.skipped_entities == 0
    assert stats.skipped_relations == 0
    assert _entities(driver, kb_id) == []
    assert _relations(driver, kb_id) == []


def test_schema_constraints_and_indexes(
    store: Neo4jGraphStore, driver: Driver
) -> None:
    store.ensure_schema()

    with driver.session() as session:
        constraints = set(
            session.run(
                "SHOW CONSTRAINTS YIELD name RETURN collect(name) AS names"
            ).single()["names"]
        )
        indexes = set(
            session.run(
                "SHOW INDEXES YIELD name RETURN collect(name) AS names"
            ).single()["names"]
        )

    assert {"entity_key", "rel_key"} <= constraints
    assert {"entity_kb_norm", "relation_kb"} <= indexes


def test_replace_resets_weight_and_chunk_ids(
    store: Neo4jGraphStore, driver: Driver, kb_id: int
) -> None:
    extraction = _extraction(_two_entities(), _one_relation(strength=2))
    store.write_extraction(kb_id, 1, 10, extraction)
    store.write_extraction(kb_id, 1, 10, extraction)
    assert _relations(driver, kb_id)[0]["weight"] == 4

    stats = store.replace_document_graph(
        kb_id, 1, [10], [(20, extraction)]
    )

    assert stats.relations == 1
    relation = _relations(driver, kb_id)[0]
    assert relation["weight"] == 2
    assert relation["chunk_ids"] == [20]
    entities = {item["norm_name"]: item for item in _entities(driver, kb_id)}
    assert entities["张伟"]["chunk_ids"] == [20]


def test_replace_removes_old_entities(
    store: Neo4jGraphStore, driver: Driver, kb_id: int
) -> None:
    old = _extraction(
        [
            {"name": "A", "type": "OTHER", "description": ""},
            {"name": "B", "type": "OTHER", "description": ""},
        ],
        [{"source": "A", "target": "B", "description": "旧", "strength": 1}],
    )
    store.write_extraction(kb_id, 1, 10, old)

    new = _extraction(
        [{"name": "A", "type": "OTHER", "description": ""}],
        [],
    )
    store.replace_document_graph(kb_id, 1, [10], [(20, new)])

    assert {item["norm_name"] for item in _entities(driver, kb_id)} == {"A"}
    assert _relations(driver, kb_id) == []


def test_delete_document_graph_cleans_shared_entities(
    store: Neo4jGraphStore, driver: Driver, kb_id: int
) -> None:
    doc_one = _extraction(
        [
            {"name": "A", "type": "OTHER", "description": ""},
            {"name": "B", "type": "OTHER", "description": ""},
        ],
        [],
    )
    doc_two = _extraction(
        [
            {"name": "B", "type": "OTHER", "description": ""},
            {"name": "C", "type": "OTHER", "description": ""},
        ],
        [],
    )
    store.write_extraction(kb_id, 1, 10, doc_one)
    store.write_extraction(kb_id, 2, 20, doc_two)

    store.delete_document_graph(1, [10])

    entities = {item["norm_name"]: item for item in _entities(driver, kb_id)}
    assert set(entities) == {"B", "C"}
    assert entities["B"]["doc_ids"] == [2]
    assert entities["C"]["doc_ids"] == [2]
