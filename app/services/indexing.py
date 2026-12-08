import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime

import psycopg
from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_session_factory
from app.errors import AppError
from app.models import KB, Chunk, Document, IndexTriggerIn, IndexTriggerOut
from app.rag.embedder import EmbeddingService, get_embedding_service
from app.rag.graph_extract import GraphExtraction, extract_graph
from app.rag.graph_store import (
    GraphStoreError,
    Neo4jGraphStore,
    get_graph_store,
)
from app.rag.llm import LlmClient, LlmNotConfigured
from app.rag.splitter import SplitPiece, TokenCounter, split_text

logger = logging.getLogger("app.indexing")

MAX_RETRY = 3
MAX_ERROR_LEN = 1000
DOC_NOT_FOUND = "DOC_NOT_FOUND"
IDX_ALREADY_RUNNING = "IDX_ALREADY_RUNNING"
IDX_RETRY_LIMIT_EXCEEDED = "IDX_RETRY_LIMIT_EXCEEDED"
IDX_EMBED_FAILED = "IDX_EMBED_FAILED"
IDX_STORE_FAILED = "IDX_STORE_FAILED"
IDX_GRAPH_FAILED = "IDX_GRAPH_FAILED"
IDX_GRAPH_NO_CHUNKS = "IDX_GRAPH_NO_CHUNKS"
IDX_GRAPH_STORE_FAILED = "IDX_GRAPH_STORE_FAILED"


@dataclass(frozen=True)
class PreparedIndex:
    result: IndexTriggerOut
    types: tuple[str, ...]


def prepare_index(
    session: Session, doc_id: int, payload: IndexTriggerIn
) -> PreparedIndex:
    document = session.execute(
        select(Document).where(Document.id == doc_id).with_for_update()
    ).scalar_one_or_none()
    if document is None:
        raise AppError(
            DOC_NOT_FOUND,
            "文档不存在",
            status_code=404,
            details={"doc_id": doc_id},
        )

    status_map = {"vector": document.embed_status, "graph": document.graph_status}
    requested = tuple(payload.types)

    if not payload.force and any(
        status_map[item] == "running" for item in requested
    ):
        raise AppError(
            IDX_ALREADY_RUNNING,
            "该文档正在索引",
            status_code=409,
            details={"doc_id": doc_id},
        )

    to_run = (
        requested
        if payload.force
        else tuple(item for item in requested if status_map[item] != "done")
    )
    if not to_run:
        return PreparedIndex(
            _trigger_out(document, scheduled=False, message="already done"),
            (),
        )

    if (
        not payload.force
        and document.retry_count >= MAX_RETRY
        and any(status_map[item] == "failed" for item in to_run)
    ):
        raise AppError(
            IDX_RETRY_LIMIT_EXCEEDED,
            "重试次数已达上限，需 force=true 重试",
            status_code=409,
            details={"doc_id": doc_id, "retry_count": document.retry_count},
        )

    for item in to_run:
        if item == "vector":
            document.embed_status = "pending"
        else:
            document.graph_status = "pending"
    document.pipeline_status = "CHUNKING"
    document.pipeline_stage = "chunk"
    if payload.force:
        document.retry_count = 0
    document.updated_at = datetime.now(UTC)
    try:
        session.commit()
    except Exception:
        session.rollback()
        raise
    return PreparedIndex(_trigger_out(document, scheduled=True), to_run)


def _trigger_out(
    document: Document, *, scheduled: bool, message: str | None = None
) -> IndexTriggerOut:
    return IndexTriggerOut(
        doc_id=document.id,
        scheduled=scheduled,
        embed_status=document.embed_status,
        graph_status=document.graph_status,
        message=message,
    )


def run_index_job(
    doc_id: int,
    embedder: EmbeddingService | None = None,
    counter: TokenCounter | None = None,
    types: tuple[str, ...] = ("vector",),
    llm: LlmClient | None = None,
    graph_store: Neo4jGraphStore | None = None,
) -> None:
    database_url = get_settings().database_url.get_secret_value()
    with psycopg.connect(database_url, autocommit=True, connect_timeout=5) as lock_conn:
        acquired = lock_conn.execute(
            "SELECT pg_try_advisory_lock(hashtext(%s::text))", (str(doc_id),)
        ).fetchone()[0]
        if not acquired:
            logger.info("index_lock_busy", extra={"doc_id": doc_id})
            return
        try:
            _run_locked(
                doc_id,
                embedder,
                counter,
                tuple(types),
                llm,
                graph_store,
            )
        finally:
            lock_conn.execute(
                "SELECT pg_advisory_unlock(hashtext(%s::text))", (str(doc_id),)
            )


def _run_locked(
    doc_id: int,
    embedder: EmbeddingService | None,
    counter: TokenCounter | None,
    types: tuple[str, ...],
    llm: LlmClient | None,
    graph_store: Neo4jGraphStore | None,
) -> None:
    session = get_session_factory()()
    started = time.perf_counter()
    try:
        document = session.get(Document, doc_id)
        if document is None:
            logger.warning("index_document_missing", extra={"doc_id": doc_id})
            return
        kb = session.get(KB, document.kb_id)
        if kb is None:
            logger.warning("index_kb_missing", extra={"doc_id": doc_id})
            return
        if not types:
            return

        previous_error = document.error
        old_chunk_ids: list[int] = []
        if "graph" in types:
            old_chunk_ids = list(
                session.scalars(
                    select(Chunk.id).where(Chunk.doc_id == document.id)
                )
            )
        if "vector" in types:
            document.embed_status = "running"
        if "graph" in types:
            document.graph_status = "running"
        document.updated_at = datetime.now(UTC)
        session.commit()

        vector_error: str | None = None
        graph_error: str | None = None

        if "vector" in types:
            vector_error = _run_vector_branch(
                session, document, kb, embedder, counter
            )
            document.embed_status = "failed" if vector_error else "done"
            if not vector_error and document.active_index_version == 0:
                # 兼容旧 run_index_job 调用；新文档首次索引后对外可见
                document.active_index_version = 1
            document.updated_at = datetime.now(UTC)
            session.commit()

        if "graph" in types:
            graph_error = _run_graph_branch(
                session, document, llm, graph_store, old_chunk_ids
            )
            document.graph_status = "failed" if graph_error else "done"
            document.updated_at = datetime.now(UTC)
            session.commit()

        _finalize(
            session,
            document,
            previous_error,
            types,
            vector_error,
            graph_error,
        )
        logger.info(
            "index_job_done",
            extra={
                "doc_id": doc_id,
                "types": ",".join(types),
                "vector_failed": bool(vector_error),
                "graph_failed": bool(graph_error),
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            },
        )
    finally:
        session.close()


def _run_vector_branch(
    session: Session,
    document: Document,
    kb: KB,
    embedder: EmbeddingService | None,
    counter: TokenCounter | None,
) -> str | None:
    try:
        pieces = split_text(
            document.content, kb.chunk_size, kb.chunk_overlap, counter
        )
        service = embedder or get_embedding_service()
        vectors = (
            service.embed_documents([piece.content for piece in pieces])
            if pieces
            else []
        )
        if len(vectors) != len(pieces):
            raise ValueError("embedding count mismatch")
        _replace_chunks(session, document, kb, pieces, vectors)
        return None
    except Exception as exc:
        session.rollback()  # 撤销可能已执行的 DELETE/INSERT，旧切片保留
        logger.error(
            "vector_branch_failed",
            extra={"doc_id": document.id, "error_code": _vector_error_code(exc)},
            exc_info=True,
        )
        return f"{_vector_error_code(exc)}: {exc}"[:MAX_ERROR_LEN]


def _replace_chunks(
    session: Session,
    document: Document,
    kb: KB,
    pieces: list[SplitPiece],
    vectors: list[list[float]],
) -> None:
    session.execute(delete(Chunk).where(Chunk.doc_id == document.id))
    session.add_all(
        Chunk(
            doc_id=document.id,
            kb_id=kb.id,
            content=piece.content,
            token_count=piece.token_count,
            embedding=vector,
        )
        for piece, vector in zip(pieces, vectors, strict=True)
    )
    session.commit()


def _run_graph_branch(
    session: Session,
    document: Document,
    llm: LlmClient | None,
    graph_store: Neo4jGraphStore | None,
    old_chunk_ids: list[int],
) -> str | None:
    chunks = list(
        session.scalars(
            select(Chunk).where(Chunk.doc_id == document.id).order_by(Chunk.id)
        )
    )
    if not chunks:
        return f"{IDX_GRAPH_NO_CHUNKS}: 没有可用切片"

    store = graph_store or get_graph_store()
    extractions: list[tuple[int, GraphExtraction]] = []
    skipped = 0
    for chunk in chunks:
        try:
            extraction = extract_graph(chunk.content, llm=llm)
        except LlmNotConfigured as exc:
            return f"{IDX_GRAPH_FAILED}: {exc}"[:MAX_ERROR_LEN]
        except Exception as exc:
            logger.exception(
                "graph_extract_unexpected", extra={"doc_id": document.id}
            )
            return f"{IDX_GRAPH_FAILED}: {exc}"[:MAX_ERROR_LEN]

        if extraction is None:
            skipped += 1
            continue
        extractions.append((chunk.id, extraction))

    if not extractions:
        logger.warning(
            "graph_branch_all_skipped",
            extra={"doc_id": document.id, "chunks": len(chunks)},
        )
        return None

    try:
        stats = store.replace_document_graph(
            document.kb_id,
            document.id,
            old_chunk_ids,
            extractions,
        )
    except GraphStoreError as exc:
        return f"{IDX_GRAPH_STORE_FAILED}: {exc}"[:MAX_ERROR_LEN]
    except Exception as exc:
        logger.exception(
            "graph_replace_unexpected", extra={"doc_id": document.id}
        )
        return f"{IDX_GRAPH_FAILED}: {exc}"[:MAX_ERROR_LEN]

    logger.info(
        "graph_branch_done",
        extra={
            "doc_id": document.id,
            "chunks": len(chunks),
            "skipped": skipped,
            "relations": stats.relations,
        },
    )
    return None


def _finalize(
    session: Session,
    document: Document,
    previous_error: str | None,
    types: tuple[str, ...],
    vector_error: str | None,
    graph_error: str | None,
) -> None:
    failures: list[str] = []
    if "vector" in types and document.embed_status == "failed":
        failures.append(f"VECTOR: {vector_error or 'unknown'}")
    if "graph" in types and document.graph_status == "failed":
        failures.append(f"GRAPH: {graph_error or 'unknown'}")

    if failures:
        document.error = "; ".join(failures)[:MAX_ERROR_LEN]
        document.retry_count = min(document.retry_count + 1, MAX_RETRY)
    elif document.embed_status == "done" and document.graph_status == "done":
        document.error = None
        document.retry_count = 0
    elif document.embed_status != "failed" and document.graph_status != "failed":
        document.error = None
    else:
        document.error = previous_error

    document.updated_at = datetime.now(UTC)
    session.commit()


def _vector_error_code(exc: Exception) -> str:
    return IDX_STORE_FAILED if isinstance(exc, SQLAlchemyError) else IDX_EMBED_FAILED
