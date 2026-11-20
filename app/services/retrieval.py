import logging
import time

from sqlalchemy.orm import Session

from app.errors import AppError
from app.models import KB, SearchHitOut, SearchIn, SearchOut
from app.rag.embedder import EmbeddingService, get_embedding_service
from app.rag.vector_store import search_chunks
from app.services.kbs import KB_NOT_FOUND

logger = logging.getLogger("app.retrieval")

EVIDENCE_MIN_SCORE = 0.5
STRICT_REFUSAL = "当前知识库没有找到相关内容"
RET_EMBED_FAILED = "RET_EMBED_FAILED"


def search_kb(
    session: Session,
    kb_id: int,
    payload: SearchIn,
    embedder: EmbeddingService | None = None,
) -> SearchOut:
    kb = session.get(KB, kb_id)
    if kb is None:
        raise AppError(
            KB_NOT_FOUND,
            "知识库不存在",
            status_code=404,
            details={"kb_id": kb_id},
        )

    top_k = payload.top_k if payload.top_k is not None else kb.top_k
    min_score = payload.min_score if payload.min_score is not None else kb.min_score
    strict = payload.strict if payload.strict is not None else kb.strict

    started = time.perf_counter()
    try:
        query_vector = (embedder or get_embedding_service()).embed_query(payload.query)
    except Exception as exc:
        logger.exception("retrieval_embed_failed", extra={"kb_id": kb_id})
        raise AppError(
            RET_EMBED_FAILED,
            "查询向量生成失败",
            status_code=500,
        ) from exc

    hits = search_chunks(session, kb_id, query_vector, top_k, min_score)
    max_score = max((hit.score for hit in hits), default=None)
    has_evidence = max_score is not None and max_score >= EVIDENCE_MIN_SCORE
    refusal = STRICT_REFUSAL if strict and not has_evidence else None

    logger.info(
        "retrieval_done",
        extra={
            "kb_id": kb_id,
            "top_k": top_k,
            "hits": len(hits),
            "max_score": max_score,
            "strict": strict,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        },
    )
    return SearchOut(
        query=payload.query,
        kb_id=kb_id,
        top_k=top_k,
        min_score=min_score,
        strict=strict,
        has_evidence=has_evidence,
        max_score=max_score,
        refusal=refusal,
        hits=[
            SearchHitOut(
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                title=hit.title,
                content=hit.content,
                token_count=hit.token_count,
                score=hit.score,
            )
            for hit in hits
        ],
    )
