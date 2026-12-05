import logging
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.models import Memory
from app.rag.vector_store import HNSW_EF_SEARCH, HNSW_ITERATIVE_SCAN

logger = logging.getLogger("app.memory_recall")

MEMORY_TOP_K = 3
MEMORY_MIN_SCORE = 0.6
MEMORY_TIE_WINDOW = 0.02


@dataclass(frozen=True)
class MemoryHit:
    id: int
    content: str
    importance: int
    updated_at: datetime
    score: float


def rank_memory_hits(
    hits: list[MemoryHit],
    *,
    top_k: int = MEMORY_TOP_K,
    tie_window: float = MEMORY_TIE_WINDOW,
) -> list[MemoryHit]:
    if not hits:
        return []
    ordered = sorted(
        hits,
        key=lambda hit: (
            -hit.score,
            -hit.importance,
            -hit.updated_at.timestamp(),
        ),
    )
    groups: list[list[MemoryHit]] = [[ordered[0]]]
    for hit in ordered[1:]:
        if groups[-1][0].score - hit.score <= tie_window:
            groups[-1].append(hit)
        else:
            groups.append([hit])

    ranked: list[MemoryHit] = []
    for group in groups:
        ranked.extend(
            sorted(
                group,
                key=lambda hit: (
                    -hit.importance,
                    -hit.updated_at.timestamp(),
                    -hit.score,
                ),
            )
        )
    return ranked[:top_k]


def search_memories(
    session: Session,
    user_id: str,
    query_vector: list[float],
    *,
    top_k: int = MEMORY_TOP_K,
    min_score: float = MEMORY_MIN_SCORE,
) -> list[MemoryHit]:
    session.execute(
        text(
            "SELECT set_config('hnsw.ef_search', :ef, true), "
            "set_config('hnsw.iterative_scan', :scan, true)"
        ),
        {"ef": str(HNSW_EF_SEARCH), "scan": HNSW_ITERATIVE_SCAN},
    )
    distance = Memory.embedding.cosine_distance(query_vector)
    rows = session.execute(
        select(
            Memory.id,
            Memory.content,
            Memory.importance,
            Memory.updated_at,
            (1 - distance).label("score"),
        )
        .where(
            Memory.user_id == user_id,
            Memory.status == "active",
            Memory.type == "fact",
        )
        .order_by(distance)
        .limit(top_k)
    ).all()

    hits: list[MemoryHit] = []
    for row in rows:
        score = max(0.0, min(1.0, float(row.score)))
        if score < min_score:
            continue
        hits.append(
            MemoryHit(
                id=row.id,
                content=row.content,
                importance=row.importance,
                updated_at=row.updated_at,
                score=score,
            )
        )
    ranked = rank_memory_hits(hits, top_k=top_k)
    logger.info(
        "memory_recall_done",
        extra={
            "user_id": user_id,
            "hits": len(ranked),
            "top_score": ranked[0].score if ranked else None,
        },
    )
    return ranked
