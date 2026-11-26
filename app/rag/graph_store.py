import logging
import re
import threading
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from time import monotonic
from uuid import uuid4

from neo4j import Driver, GraphDatabase
from neo4j.exceptions import DriverError, Neo4jError

from app.config import get_settings
from app.rag.graph_extract import EntityType, GraphExtraction

logger = logging.getLogger("app.graph_store")

ENTITY_IMPORTANCE = 3
DESCRIPTION_SEPARATOR = "；"

SCHEMA_STATEMENTS = (
    "CREATE CONSTRAINT entity_key IF NOT EXISTS "
    "FOR (e:Entity) REQUIRE e.key IS UNIQUE",
    "CREATE CONSTRAINT rel_key IF NOT EXISTS "
    "FOR ()-[r:REL]-() REQUIRE r.key IS UNIQUE",
    "CREATE INDEX entity_kb_norm IF NOT EXISTS "
    "FOR (e:Entity) ON (e.kb_id, e.norm_name)",
    "CREATE INDEX relation_kb IF NOT EXISTS "
    "FOR ()-[r:REL]-() ON (r.kb_id)",
)

ENTITY_UPSERT = """
MERGE (e:Entity {key: $key})
ON CREATE SET
  e.id = $id,
  e.kb_id = $kb_id,
  e.name = $name,
  e.norm_name = $norm_name,
  e.type = $type,
  e.description = $description,
  e.doc_ids = [$doc_id],
  e.chunk_ids = [$chunk_id],
  e.importance = $importance
ON MATCH SET
  e.doc_ids = CASE
    WHEN $doc_id IN coalesce(e.doc_ids, []) THEN coalesce(e.doc_ids, [])
    ELSE coalesce(e.doc_ids, []) + $doc_id
  END,
  e.chunk_ids = CASE
    WHEN $chunk_id IN coalesce(e.chunk_ids, []) THEN coalesce(e.chunk_ids, [])
    ELSE coalesce(e.chunk_ids, []) + $chunk_id
  END,
  e.description = CASE
    WHEN $description = '' THEN coalesce(e.description, '')
    WHEN coalesce(e.description, '') = '' THEN $description
    WHEN e.description CONTAINS $description THEN e.description
    ELSE e.description + $separator + $description
  END
"""

RELATION_UPSERT = """
MATCH (s:Entity {key: $source_key})
MATCH (t:Entity {key: $target_key})
MERGE (s)-[r:REL {key: $key}]->(t)
ON CREATE SET
  r.id = $id,
  r.kb_id = $kb_id,
  r.description = $description,
  r.weight = $strength,
  r.doc_ids = [$doc_id],
  r.chunk_ids = [$chunk_id]
ON MATCH SET
  r.weight = coalesce(r.weight, 0) + $strength,
  r.doc_ids = CASE
    WHEN $doc_id IN coalesce(r.doc_ids, []) THEN coalesce(r.doc_ids, [])
    ELSE coalesce(r.doc_ids, []) + $doc_id
  END,
  r.chunk_ids = CASE
    WHEN $chunk_id IN coalesce(r.chunk_ids, []) THEN coalesce(r.chunk_ids, [])
    ELSE coalesce(r.chunk_ids, []) + $chunk_id
  END,
  r.description = CASE
    WHEN $description = '' THEN coalesce(r.description, '')
    WHEN coalesce(r.description, '') = '' THEN $description
    WHEN r.description CONTAINS $description THEN r.description
    ELSE r.description + $separator + $description
  END
RETURN r.key AS key
"""

FIND_ENTITIES_BY_NAMES = """
MATCH (e:Entity {kb_id: $kb_id})
WHERE e.norm_name IN $names
RETURN e.key AS key, e.id AS id, e.name AS name, e.norm_name AS norm_name,
       e.type AS type, e.description AS description, e.chunk_ids AS chunk_ids
ORDER BY e.key
LIMIT $limit
"""

EXPAND_OUTGOING = """
UNWIND $source_keys AS node_key
MATCH (s:Entity {key: node_key})-[r:REL]->(t:Entity {kb_id: $kb_id})
WHERE NOT t.key IN $visited
RETURN s.key AS frontier_key,
       t.key AS neighbor_key, t.id AS neighbor_id, t.name AS neighbor_name,
       t.type AS neighbor_type, t.description AS neighbor_description,
       t.chunk_ids AS neighbor_chunk_ids,
       startNode(r).key AS source_key,
       endNode(r).key AS target_key,
       r.key AS rel_key, r.description AS rel_description,
       r.weight AS weight, r.chunk_ids AS rel_chunk_ids
ORDER BY weight DESC, neighbor_key ASC
LIMIT $limit
"""

EXPAND_INCOMING = """
UNWIND $source_keys AS node_key
MATCH (s:Entity {key: node_key})<-[r:REL]-(t:Entity {kb_id: $kb_id})
WHERE NOT t.key IN $visited
RETURN s.key AS frontier_key,
       t.key AS neighbor_key, t.id AS neighbor_id, t.name AS neighbor_name,
       t.type AS neighbor_type, t.description AS neighbor_description,
       t.chunk_ids AS neighbor_chunk_ids,
       startNode(r).key AS source_key,
       endNode(r).key AS target_key,
       r.key AS rel_key, r.description AS rel_description,
       r.weight AS weight, r.chunk_ids AS rel_chunk_ids
ORDER BY weight DESC, neighbor_key ASC
LIMIT $limit
"""

FETCH_VERTICES = """
MATCH (e:Entity)
WHERE $doc_id IN e.doc_ids
RETURN e.id AS id, e.name AS name, e.type AS type,
       e.description AS description, e.chunk_ids AS chunk_ids,
       e.importance AS importance
ORDER BY e.importance DESC, e.name ASC
LIMIT $limit
"""

COUNT_VERTICES = """
MATCH (e:Entity)
WHERE $doc_id IN e.doc_ids
RETURN count(e) AS total
"""

FETCH_EDGES = """
MATCH (s:Entity)-[r:REL]->(t:Entity)
WHERE $doc_id IN r.doc_ids
  AND s.id IN $vertex_ids
  AND t.id IN $vertex_ids
RETURN r.key AS id, s.id AS source, t.id AS target,
       r.description AS description, r.weight AS weight,
       r.chunk_ids AS chunk_ids
ORDER BY r.weight DESC, r.key ASC
LIMIT $limit
"""

COUNT_EDGES = """
MATCH (s:Entity)-[r:REL]->(t:Entity)
WHERE $doc_id IN r.doc_ids
RETURN count(r) AS total
"""

DELETE_RELATIONS_BY_DOC = """
MATCH (s:Entity)-[r:REL]->(t:Entity)
WHERE $doc_id IN coalesce(r.doc_ids, [])
DELETE r
"""

REMOVE_DOC_FROM_ENTITIES = """
MATCH (e:Entity)
WHERE $doc_id IN coalesce(e.doc_ids, [])
SET e.doc_ids = [x IN coalesce(e.doc_ids, []) WHERE x <> $doc_id],
    e.chunk_ids = [x IN coalesce(e.chunk_ids, []) WHERE NOT x IN $old_chunk_ids]
WITH e
WHERE size(e.doc_ids) = 0 AND NOT (e)--()
DELETE e
"""

DELETE_KB_GRAPH = """
MATCH (n {kb_id: $kb_id})
DETACH DELETE n
"""


class GraphStoreError(Exception):
    pass


class GraphStoreTimeout(GraphStoreError):
    pass


@dataclass(frozen=True)
class GraphWriteStats:
    entities: int
    relations: int
    skipped_entities: int
    skipped_relations: int


def normalize_name(name: str) -> str:
    normalized = unicodedata.normalize("NFKC", name)
    return re.sub(r"[\s\W_]+", "", normalized).upper()


def entity_key(kb_id: int, entity_type: EntityType, norm_name: str) -> str:
    return f"{kb_id}|{entity_type.value}|{norm_name}"


def relation_key(kb_id: int, source_key: str, target_key: str) -> str:
    return f"{kb_id}|{source_key}|{target_key}"


class Neo4jGraphStore:
    def __init__(self, uri: str, user: str, password: str) -> None:
        self._driver: Driver = GraphDatabase.driver(uri, auth=(user, password))
        self._schema_ready = False
        self._schema_lock = threading.Lock()

    def close(self) -> None:
        self._driver.close()

    def ensure_schema(self) -> None:
        if self._schema_ready:
            return
        with self._schema_lock:
            if self._schema_ready:
                return
            with self._driver.session() as session:
                for statement in SCHEMA_STATEMENTS:
                    session.run(statement).consume()
            self._schema_ready = True

    @staticmethod
    def _build_payload(
        kb_id: int,
        doc_id: int,
        chunk_id: int,
        extraction: GraphExtraction,
    ) -> tuple[list[dict], list[dict], int, int]:
        entities: list[dict] = []
        name_to_key: dict[str, str] = {}
        skipped_entities = 0
        for entity in extraction.entities:
            norm_name = normalize_name(entity.name)
            if not norm_name:
                skipped_entities += 1
                continue
            key = entity_key(kb_id, entity.type, norm_name)
            if norm_name in name_to_key and name_to_key[norm_name] != key:
                logger.warning(
                    "graph_entity_ambiguous",
                    extra={"kb_id": kb_id, "norm_name": norm_name},
                )
            name_to_key.setdefault(norm_name, key)
            entities.append(
                {
                    "id": str(uuid4()),
                    "key": key,
                    "kb_id": kb_id,
                    "name": entity.name,
                    "norm_name": norm_name,
                    "type": entity.type.value,
                    "description": entity.description,
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "importance": ENTITY_IMPORTANCE,
                    "separator": DESCRIPTION_SEPARATOR,
                }
            )

        relations: list[dict] = []
        skipped_relations = 0
        for relation in extraction.relations:
            source_key = name_to_key.get(normalize_name(relation.source))
            target_key = name_to_key.get(normalize_name(relation.target))
            if source_key is None or target_key is None:
                skipped_relations += 1
                continue
            relations.append(
                {
                    "id": str(uuid4()),
                    "key": relation_key(kb_id, source_key, target_key),
                    "kb_id": kb_id,
                    "source_key": source_key,
                    "target_key": target_key,
                    "description": relation.description,
                    "strength": relation.strength,
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "separator": DESCRIPTION_SEPARATOR,
                }
            )
        return entities, relations, skipped_entities, skipped_relations

    def write_extraction(
        self,
        kb_id: int,
        doc_id: int,
        chunk_id: int,
        extraction: GraphExtraction,
    ) -> GraphWriteStats:
        entities, relations, skipped_entities, skipped_relations = (
            self._build_payload(kb_id, doc_id, chunk_id, extraction)
        )
        try:
            self.ensure_schema()
            with self._driver.session() as session:
                written_relations = session.execute_write(
                    self._write_tx,
                    entities,
                    relations,
                )
        except (Neo4jError, DriverError) as exc:
            raise GraphStoreError("neo4j write failed") from exc

        return GraphWriteStats(
            entities=len(entities),
            relations=written_relations,
            skipped_entities=skipped_entities,
            skipped_relations=skipped_relations,
        )

    def replace_document_graph(
        self,
        kb_id: int,
        doc_id: int,
        old_chunk_ids: list[int],
        extractions: list[tuple[int, GraphExtraction]],
    ) -> GraphWriteStats:
        entities: list[dict] = []
        relations: list[dict] = []
        skipped_entities = 0
        skipped_relations = 0
        for chunk_id, extraction in extractions:
            (
                chunk_entities,
                chunk_relations,
                skipped_e,
                skipped_r,
            ) = self._build_payload(kb_id, doc_id, chunk_id, extraction)
            entities.extend(chunk_entities)
            relations.extend(chunk_relations)
            skipped_entities += skipped_e
            skipped_relations += skipped_r

        try:
            self.ensure_schema()
            with self._driver.session() as session:
                written_relations = session.execute_write(
                    self._replace_tx,
                    doc_id,
                    old_chunk_ids,
                    entities,
                    relations,
                )
        except (Neo4jError, DriverError) as exc:
            raise GraphStoreError("neo4j replace failed") from exc

        return GraphWriteStats(
            entities=len(entities),
            relations=written_relations,
            skipped_entities=skipped_entities,
            skipped_relations=skipped_relations,
        )

    @staticmethod
    def _replace_tx(
        tx,
        doc_id: int,
        old_chunk_ids: list[int],
        entities: list[dict],
        relations: list[dict],
    ) -> int:
        tx.run(DELETE_RELATIONS_BY_DOC, doc_id=doc_id).consume()
        tx.run(
            REMOVE_DOC_FROM_ENTITIES,
            doc_id=doc_id,
            old_chunk_ids=old_chunk_ids,
        ).consume()
        for entity in entities:
            tx.run(ENTITY_UPSERT, **entity).consume()
        written = 0
        for relation in relations:
            if tx.run(RELATION_UPSERT, **relation).single() is not None:
                written += 1
        return written

    def delete_document_graph(
        self, doc_id: int, old_chunk_ids: list[int]
    ) -> None:
        try:
            self.ensure_schema()
            with self._driver.session() as session:
                session.execute_write(
                    self._delete_document_tx, doc_id, old_chunk_ids
                )
        except (Neo4jError, DriverError) as exc:
            raise GraphStoreError("neo4j delete failed") from exc

    @staticmethod
    def _delete_document_tx(
        tx, doc_id: int, old_chunk_ids: list[int]
    ) -> None:
        tx.run(DELETE_RELATIONS_BY_DOC, doc_id=doc_id).consume()
        tx.run(
            REMOVE_DOC_FROM_ENTITIES,
            doc_id=doc_id,
            old_chunk_ids=old_chunk_ids,
        ).consume()

    def delete_kb_graph(self, kb_id: int) -> None:
        try:
            self.ensure_schema()
            with self._driver.session() as session:
                session.execute_write(
                    lambda tx: tx.run(
                        DELETE_KB_GRAPH, kb_id=kb_id
                    ).consume()
                )
        except (Neo4jError, DriverError) as exc:
            raise GraphStoreError("neo4j delete failed") from exc

    def find_entities_by_names(
        self,
        kb_id: int,
        norm_names: list[str],
        limit: int,
        timeout: float,
    ) -> list[dict]:
        if not norm_names:
            return []
        self.ensure_schema()
        return self._read(
            FIND_ENTITIES_BY_NAMES,
            {"kb_id": kb_id, "names": norm_names, "limit": limit},
            timeout,
        )

    def expand_entities(
        self,
        kb_id: int,
        source_keys: list[str],
        visited: list[str],
        limit: int,
        timeout: float,
    ) -> tuple[list[dict], bool]:
        if not source_keys:
            return [], False
        deadline = monotonic() + timeout
        outgoing, out_more = self._expand_direction(
            EXPAND_OUTGOING, kb_id, source_keys, visited, limit, deadline
        )
        incoming, in_more = self._expand_direction(
            EXPAND_INCOMING, kb_id, source_keys, visited, limit, deadline
        )
        merged: dict[str, dict] = {}
        for row in outgoing + incoming:
            neighbor = row["neighbor_key"]
            if neighbor not in merged or row["weight"] > merged[neighbor]["weight"]:
                merged[neighbor] = row
        rows = sorted(
            merged.values(), key=lambda row: (-row["weight"], row["neighbor_key"])
        )
        return rows, out_more or in_more

    def _expand_direction(
        self,
        query: str,
        kb_id: int,
        source_keys: list[str],
        visited: list[str],
        limit: int,
        deadline: float,
    ) -> tuple[list[dict], bool]:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise GraphStoreTimeout("neo4j query timeout")
        rows = self._read(
            query,
            {
                "kb_id": kb_id,
                "source_keys": source_keys,
                "visited": visited,
                "limit": limit + 1,
            },
            remaining,
        )
        has_more = len(rows) > limit
        return rows[:limit], has_more

    def fetch_document_graph(
        self,
        doc_id: int,
        max_vertices: int = 200,
        max_edges: int = 300,
        timeout: float = 5.0,
    ) -> dict:
        self.ensure_schema()
        deadline = monotonic() + timeout

        vertices = self._read(
            FETCH_VERTICES,
            {"doc_id": doc_id, "limit": max_vertices + 1},
            deadline - monotonic(),
        )
        vertex_more = len(vertices) > max_vertices
        vertices = vertices[:max_vertices]
        vertex_total = self._read(
            COUNT_VERTICES,
            {"doc_id": doc_id},
            deadline - monotonic(),
        )[0]["total"]

        vertex_ids = [vertex["id"] for vertex in vertices]
        if vertex_ids:
            edges = self._read(
                FETCH_EDGES,
                {
                    "doc_id": doc_id,
                    "vertex_ids": vertex_ids,
                    "limit": max_edges + 1,
                },
                deadline - monotonic(),
            )
        else:
            edges = []
        edge_more = len(edges) > max_edges
        edges = edges[:max_edges]
        edge_total = self._read(
            COUNT_EDGES,
            {"doc_id": doc_id},
            deadline - monotonic(),
        )[0]["total"]

        return {
            "vertices": [
                {
                    "id": row["id"],
                    "name": row["name"],
                    "type": row["type"],
                    "description": row["description"] or "",
                    "chunk_ids": row["chunk_ids"] or [],
                }
                for row in vertices
            ],
            "edges": [
                {
                    "id": row["id"],
                    "source": row["source"],
                    "target": row["target"],
                    "description": row["description"] or "",
                    "weight": row["weight"] or 0,
                    "chunk_ids": row["chunk_ids"] or [],
                }
                for row in edges
            ],
            "truncated": vertex_more or edge_more,
            "vertex_total": vertex_total,
            "edge_total": edge_total,
        }

    def _read(self, query: str, parameters: dict, timeout: float) -> list[dict]:
        if timeout <= 0:
            raise GraphStoreTimeout("neo4j query timeout")
        try:
            with self._driver.session() as session:
                with session.begin_transaction(timeout=timeout) as tx:
                    return [dict(record) for record in tx.run(query, parameters)]
        except Neo4jError as exc:
            if "TransactionTimedOut" in getattr(exc, "code", ""):
                raise GraphStoreTimeout("neo4j query timeout") from exc
            raise GraphStoreError("neo4j read failed") from exc
        except DriverError as exc:
            raise GraphStoreError("neo4j read failed") from exc

    @staticmethod
    def _write_tx(tx, entities: list[dict], relations: list[dict]) -> int:
        for entity in entities:
            tx.run(ENTITY_UPSERT, **entity).consume()
        written = 0
        for relation in relations:
            if tx.run(RELATION_UPSERT, **relation).single() is not None:
                written += 1
        return written


@lru_cache(maxsize=1)
def get_graph_store() -> Neo4jGraphStore:
    settings = get_settings()
    return Neo4jGraphStore(
        settings.neo4j_uri,
        settings.neo4j_user,
        settings.neo4j_password.get_secret_value(),
    )


def close_graph_store() -> None:
    store = get_graph_store()
    store.close()
    get_graph_store.cache_clear()
