import logging
import time
from dataclasses import dataclass
from time import monotonic

from app.rag.graph_extract import extract_graph
from app.rag.graph_store import (
    GraphStoreError,
    GraphStoreTimeout,
    Neo4jGraphStore,
    get_graph_store,
    normalize_name,
)
from app.rag.llm import LlmClient, LlmError

logger = logging.getLogger("app.graph_search")

GRAPH_MAX_HOPS = 3
GRAPH_PER_HOP_LIMIT = 10
GRAPH_TIMEOUT = 15.0
MAX_VERTICES = 200
MAX_EDGES = 300


class GraphSearchError(Exception):
    pass


@dataclass(frozen=True)
class GraphEntityHit:
    key: str
    id: str
    name: str
    type: str
    description: str
    hop: int
    chunk_ids: tuple[int, ...]


@dataclass(frozen=True)
class GraphRelationHit:
    key: str
    source_key: str
    target_key: str
    description: str
    weight: int
    hop: int
    chunk_ids: tuple[int, ...]


@dataclass(frozen=True)
class GraphPath:
    entity_keys: tuple[str, ...]
    relation_keys: tuple[str, ...]
    hop: int


@dataclass(frozen=True)
class GraphSearchResult:
    entities: tuple[GraphEntityHit, ...]
    relations: tuple[GraphRelationHit, ...]
    paths: tuple[GraphPath, ...]
    max_hops: int
    truncated: bool
    timed_out: bool


def _remaining(deadline: float) -> float:
    return max(0.0, deadline - monotonic())


def _empty_result(max_hops: int, *, timed_out: bool = False) -> GraphSearchResult:
    return GraphSearchResult((), (), (), max_hops, False, timed_out)


def graph_search(
    question: str,
    kb_id: int,
    *,
    max_hops: int = GRAPH_MAX_HOPS,
    per_hop_limit: int = GRAPH_PER_HOP_LIMIT,
    timeout: float = GRAPH_TIMEOUT,
    llm: LlmClient | None = None,
    store: Neo4jGraphStore | None = None,
) -> GraphSearchResult:
    started = time.perf_counter()
    max_hops = max(1, min(max_hops, GRAPH_MAX_HOPS))
    per_hop_limit = max(1, min(per_hop_limit, 50))
    if not question or not question.strip():
        return _empty_result(max_hops)

    deadline = monotonic() + timeout
    store = store or get_graph_store()

    if _remaining(deadline) <= 0:
        return _empty_result(max_hops, timed_out=True)

    try:
        extraction = extract_graph(
            question, llm=llm, timeout=_remaining(deadline)
        )
    except LlmError as exc:
        raise GraphSearchError("graph entity extraction failed") from exc

    if extraction is None:
        return _empty_result(
            max_hops, timed_out=_remaining(deadline) <= 0
        )

    names: list[str] = []
    seen_names: set[str] = set()
    for entity in extraction.entities:
        norm_name = normalize_name(entity.name)
        if norm_name and norm_name not in seen_names:
            seen_names.add(norm_name)
            names.append(norm_name)
        if len(names) >= per_hop_limit:
            break
    if not names:
        return _empty_result(max_hops)

    try:
        start_rows = store.find_entities_by_names(
            kb_id, names, per_hop_limit, _remaining(deadline)
        )
    except GraphStoreTimeout:
        return _empty_result(max_hops, timed_out=True)
    except GraphStoreError as exc:
        raise GraphSearchError("graph search failed") from exc

    if not start_rows:
        return _empty_result(max_hops)

    entities: list[GraphEntityHit] = []
    relations: list[GraphRelationHit] = []
    paths: dict[str, GraphPath] = {}
    visited: set[str] = set()
    frontier: list[str] = []

    for row in start_rows:
        key = row["key"]
        if key in visited:
            continue
        visited.add(key)
        frontier.append(key)
        entities.append(
            GraphEntityHit(
                key=key,
                id=row["id"],
                name=row["name"],
                type=row["type"],
                description=row["description"] or "",
                hop=0,
                chunk_ids=tuple(row["chunk_ids"] or []),
            )
        )
        paths[key] = GraphPath((key,), (), 0)

    timed_out = False
    truncated = False

    for hop in range(1, max_hops + 1):
        if not frontier:
            break
        if _remaining(deadline) <= 0:
            timed_out = True
            break
        if len(entities) >= MAX_VERTICES or len(relations) >= MAX_EDGES:
            truncated = True
            break

        try:
            rows, has_more = store.expand_entities(
                kb_id,
                frontier,
                list(visited),
                per_hop_limit,
                _remaining(deadline),
            )
        except GraphStoreTimeout:
            timed_out = True
            break
        except GraphStoreError as exc:
            raise GraphSearchError("graph search failed") from exc

        if has_more:
            truncated = True

        next_frontier: list[str] = []
        for row in rows:
            neighbor = row["neighbor_key"]
            if neighbor in visited:
                continue
            if len(entities) >= MAX_VERTICES or len(relations) >= MAX_EDGES:
                truncated = True
                break
            parent = paths[row["frontier_key"]]
            visited.add(neighbor)
            next_frontier.append(neighbor)
            entities.append(
                GraphEntityHit(
                    key=neighbor,
                    id=row["neighbor_id"],
                    name=row["neighbor_name"],
                    type=row["neighbor_type"],
                    description=row["neighbor_description"] or "",
                    hop=hop,
                    chunk_ids=tuple(row["neighbor_chunk_ids"] or []),
                )
            )
            relations.append(
                GraphRelationHit(
                    key=row["rel_key"],
                    source_key=row["source_key"],
                    target_key=row["target_key"],
                    description=row["rel_description"] or "",
                    weight=row["weight"] or 0,
                    hop=hop,
                    chunk_ids=tuple(row["rel_chunk_ids"] or []),
                )
            )
            paths[neighbor] = GraphPath(
                parent.entity_keys + (neighbor,),
                parent.relation_keys + (row["rel_key"],),
                hop,
            )

        if not next_frontier:
            break
        frontier = next_frontier

    result_paths = tuple(
        path for path in paths.values() if path.hop > 0
    )
    logger.info(
        "graph_search_done",
        extra={
            "kb_id": kb_id,
            "entities": len(entities),
            "relations": len(relations),
            "hops": max((path.hop for path in result_paths), default=0),
            "truncated": truncated,
            "timed_out": timed_out,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        },
    )
    return GraphSearchResult(
        entities=tuple(entities),
        relations=tuple(relations),
        paths=result_paths,
        max_hops=max_hops,
        truncated=truncated,
        timed_out=timed_out,
    )
