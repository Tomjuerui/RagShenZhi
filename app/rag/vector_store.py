from dataclasses import dataclass, field

from sqlalchemy import or_, select, text
from sqlalchemy.orm import Session

from app.models import Chunk, Document

HNSW_EF_SEARCH = 100
HNSW_ITERATIVE_SCAN = "strict_order"


@dataclass(frozen=True)
class ChunkHit:
    chunk_id: int
    doc_id: int
    title: str
    content: str
    token_count: int
    score: float
    meta: dict = field(default_factory=dict)


def search_chunks(
    session: Session,
    kb_id: int,
    query_vector: list[float],
    top_k: int,
    min_score: float,
) -> list[ChunkHit]:
    session.execute(
        text(
            "SELECT set_config('hnsw.ef_search', :ef, true), "
            "set_config('hnsw.iterative_scan', :scan, true)"
        ),
        {"ef": str(HNSW_EF_SEARCH), "scan": HNSW_ITERATIVE_SCAN},
    )

    distance = Chunk.embedding.cosine_distance(query_vector)
    statement = (
        select(
            Chunk.id.label("chunk_id"),
            Chunk.doc_id,
            Document.title,
            Chunk.content,
            Chunk.token_count,
            Chunk.meta,
            (1 - distance).label("score"),
        )
        .join(Document, Document.id == Chunk.doc_id)
        .where(
            Chunk.kb_id == kb_id,
            or_(
                Document.active_index_version == 0,
                Chunk.index_version == Document.active_index_version,
            ),
        )
        .order_by(distance)
        .limit(top_k)
    )

    hits: list[ChunkHit] = []
    for row in session.execute(statement).all():
        score = max(0.0, min(1.0, float(row.score)))  # 截断到 [0,1]
        if score < min_score:
            continue
        hits.append(
            ChunkHit(
                chunk_id=row.chunk_id,
                doc_id=row.doc_id,
                title=row.title,
                content=row.content,
                token_count=row.token_count,
                score=round(score, 6),
                meta=row.meta or {},
            )
        )
    return hits
