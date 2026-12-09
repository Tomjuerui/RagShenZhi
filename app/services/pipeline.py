import hashlib
import logging
import re
import time
from collections import Counter
from datetime import UTC, datetime

import psycopg
from sqlalchemy import delete, select

from app.config import get_settings
from app.db import get_session_factory
from app.models import KB, Chunk, Document, DocumentAsset
from app.rag.embedder import EmbeddingService, get_embedding_service
from app.rag.graph_extract import extract_graph
from app.rag.graph_store import GraphStoreError, Neo4jGraphStore, get_graph_store
from app.rag.llm import LlmClient, LlmNotConfigured
from app.rag.splitter import TokenCounter, get_default_token_counter, split_text
from app.services.enrichment import render_figure_card

logger = logging.getLogger("app.pipeline")

UPLOADED = "UPLOADED"
PARSING = "PARSING"
ENRICHING = "ENRICHING"
CHUNKING = "CHUNKING"
EMBEDDING = "EMBEDDING"
INDEXING = "INDEXING"
COMPLETED = "COMPLETED"
COMPLETED_WITH_WARNINGS = "COMPLETED_WITH_WARNINGS"
FAILED = "FAILED"
CANCELLED = "CANCELLED"

MAX_ERROR_LEN = 1000

_TABLE_ROW_RE = re.compile(r"(表[0-9A-Za-z]+)#(\d+)")
_FIGURE_RE = re.compile(r"(图[0-9A-Za-z]+)(?:｜|\s)")
_TABLE_TOTAL_RE = re.compile(r"总行数=(\d+)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")


class ChunkMetaBuilder:
    def __init__(self, document_key: str) -> None:
        self._document_key = document_key
        self._headings: list[str] = []

    def build(self, text: str, ordinal: int) -> dict:
        for line in text.splitlines():
            match = _HEADING_RE.match(line.strip())
            if match:
                level = len(match.group(1))
                self._headings = self._headings[: level - 1] + [match.group(2).strip()]

        table_matches = _TABLE_ROW_RE.findall(text)
        figure_matches = _FIGURE_RE.findall(text)
        if table_matches:
            kind = "table"
            table_nos = [table_no for table_no, _ in table_matches]
            counts = Counter(table_nos)
            table_no = max(
                counts, key=lambda name: (counts[name], -table_nos.index(name))
            )
            rows = [
                int(row) for match_no, row in table_matches if match_no == table_no
            ]
            total_match = _TABLE_TOTAL_RE.search(text)
            if total_match:
                row_start, row_end = 1, int(total_match.group(1))
            else:
                row_start, row_end = min(rows), max(rows)
            figure_no = None
        elif figure_matches or "[图片]" in text:
            kind = "figure"
            table_no = None
            row_start = row_end = None
            figure_no = figure_matches[0] if figure_matches else None
        else:
            kind = "text"
            table_no = None
            row_start = row_end = None
            figure_no = None

        content_hash = hashlib.sha1(text.encode("utf-8")).hexdigest()
        uid = "c_" + hashlib.sha1(
            (
                f"{self._document_key}|{kind}|{table_no or figure_no or ''}|"
                f"{row_start}|{content_hash}"
            ).encode()
        ).hexdigest()[:16]
        return {
            "uid": uid,
            "kind": kind,
            "ordinal": ordinal,
            "section_path": list(self._headings),
            "table_no": table_no,
            "row_start": row_start,
            "row_end": row_end,
            "figure_no": figure_no,
        }


def run_document_pipeline(
    doc_id: int,
    *,
    index_version: int | None = None,
    embedder: EmbeddingService | None = None,
    counter: TokenCounter | None = None,
    types: tuple[str, ...] = ("vector", "graph"),
    llm: LlmClient | None = None,
    graph_store: Neo4jGraphStore | None = None,
) -> None:
    database_url = get_settings().database_url.get_secret_value()
    with psycopg.connect(
        database_url, autocommit=True, connect_timeout=5
    ) as lock_conn:
        acquired = lock_conn.execute(
            "SELECT pg_try_advisory_lock(hashtext(%s::text))", (str(doc_id),)
        ).fetchone()[0]
        if not acquired:
            logger.info("pipeline_lock_busy", extra={"doc_id": doc_id})
            return
        try:
            _run_locked(
                doc_id,
                index_version,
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
    index_version: int | None,
    embedder: EmbeddingService | None,
    counter: TokenCounter | None,
    types: tuple[str, ...],
    llm: LlmClient | None,
    graph_store: Neo4jGraphStore | None,
) -> None:
    started = time.perf_counter()
    session = get_session_factory()()
    building_version = index_version
    try:
        document = session.get(Document, doc_id)
        if document is None:
            logger.warning("pipeline_document_missing", extra={"doc_id": doc_id})
            return
        kb = session.get(KB, document.kb_id)
        if kb is None:
            logger.warning("pipeline_kb_missing", extra={"doc_id": doc_id})
            return

        building_version = building_version or (document.active_index_version or 0) + 1
        document.pipeline_status = CHUNKING
        document.pipeline_stage = "chunk"
        document.embed_status = "running"
        document.graph_status = "running"
        document.stage_progress = {"chunk": 0, "embed": 0, "index": 0}
        document.stage_errors = []
        document.updated_at = datetime.now(UTC)
        session.commit()

        pieces = split_text(
            document.content, kb.chunk_size, kb.chunk_overlap, counter
        )
        if not pieces:
            raise ValueError("没有可用切片")

        doc_key = document.original_sha256 or f"doc:{document.id}"
        builder = ChunkMetaBuilder(doc_key)
        asset_rows = list(
            session.scalars(
                select(DocumentAsset).where(
                    DocumentAsset.doc_id == document.id,
                    DocumentAsset.parse_version == document.parse_version,
                )
            )
        )
        asset_ids = {
            asset.figure_no: asset.id
            for asset in asset_rows
            if asset.figure_no
        }
        asset_cards = {
            asset.figure_no: asset.final_card
            for asset in asset_rows
            if asset.figure_no and asset.final_card
        }
        actual_counter = counter or get_default_token_counter()
        texts: list[str] = []
        metas: list[dict] = []
        for ordinal, piece in enumerate(pieces):
            meta = builder.build(piece.content, ordinal)
            meta["index_version"] = building_version
            if meta.get("figure_no") in asset_ids:
                meta["asset_id"] = asset_ids[meta["figure_no"]]
            text = piece.content
            card_text = render_figure_card(
                asset_cards.get(meta.get("figure_no")), meta.get("figure_no")
            )
            if card_text and card_text not in text:
                text = f"{text}\n{card_text}"
            texts.append(text)
            metas.append(meta)

        service = embedder or get_embedding_service()
        vectors = service.embed_documents(texts)
        if len(vectors) != len(texts):
            raise ValueError("embedding count mismatch")

        session.execute(
            delete(Chunk).where(
                Chunk.doc_id == document.id,
                Chunk.index_version == building_version,
            )
        )
        chunks: list[Chunk] = []
        for text, vector, meta in zip(texts, vectors, metas, strict=True):
            chunks.append(
                Chunk(
                    doc_id=document.id,
                    kb_id=kb.id,
                    content=text,
                    token_count=actual_counter.count(text),
                    embedding=vector,
                    uid=meta["uid"],
                    index_version=building_version,
                    meta=meta,
                )
            )
        session.add_all(chunks)
        document.pipeline_status = EMBEDDING
        document.pipeline_stage = "embed"
        document.stage_progress = {"chunk": 100, "embed": 100, "index": 0}
        document.updated_at = datetime.now(UTC)
        session.commit()

        graph_error = None
        if "graph" in types:
            document.pipeline_status = INDEXING
            document.pipeline_stage = "index"
            session.commit()
            graph_error = _run_graph(
                session, document, chunks, llm, graph_store
            )

        document.active_index_version = building_version
        document.embed_status = "done"
        document.graph_status = "failed" if graph_error else "done"
        document.pipeline_status = (
            COMPLETED_WITH_WARNINGS if graph_error else COMPLETED
        )
        document.pipeline_stage = "done"
        document.stage_progress = {"chunk": 100, "embed": 100, "index": 100}
        if graph_error:
            document.stage_errors = [
                {"stage": "graph", "message": graph_error[:MAX_ERROR_LEN]}
            ]
        document.error = graph_error
        document.updated_at = datetime.now(UTC)
        session.commit()

        if not graph_error:
            session.execute(
                delete(Chunk).where(
                    Chunk.doc_id == document.id,
                    Chunk.index_version != building_version,
                )
            )
            session.commit()
        logger.info(
            "pipeline_done",
            extra={
                "doc_id": doc_id,
                "index_version": building_version,
                "chunks": len(chunks),
                "graph_failed": bool(graph_error),
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            },
        )
    except Exception as exc:
        session.rollback()
        logger.exception("pipeline_failed", extra={"doc_id": doc_id})
        try:
            document = session.get(Document, doc_id)
            if document is not None:
                failed_stage = document.pipeline_stage or "unknown"
                document.pipeline_status = FAILED
                document.pipeline_stage = "failed"
                document.embed_status = "failed"
                document.graph_status = "failed"
                document.error = str(exc)[:MAX_ERROR_LEN]
                document.stage_errors = [
                    {"stage": failed_stage, "message": str(exc)[:MAX_ERROR_LEN]}
                ]
                document.updated_at = datetime.now(UTC)
                if building_version:
                    session.execute(
                        delete(Chunk).where(
                            Chunk.doc_id == doc_id,
                            Chunk.index_version == building_version,
                        )
                    )
                session.commit()
        except Exception:
            session.rollback()
            logger.exception("pipeline_failure_mark_failed", extra={"doc_id": doc_id})
    finally:
        session.close()


def _run_graph(
    session,
    document: Document,
    chunks: list[Chunk],
    llm: LlmClient | None,
    graph_store: Neo4jGraphStore | None,
) -> str | None:
    current_version = chunks[0].index_version if chunks else -1
    old_chunk_ids = list(
        session.scalars(
            select(Chunk.id).where(
                Chunk.doc_id == document.id,
                Chunk.index_version != current_version,
            )
        )
    )
    store = graph_store or get_graph_store()
    extractions = []
    for chunk in chunks:
        try:
            extraction = extract_graph(chunk.content, llm=llm)
        except LlmNotConfigured as exc:
            return f"GRAPH_NOT_CONFIGURED: {exc}"
        except Exception as exc:
            return f"GRAPH_FAILED: {exc}"
        if extraction is not None:
            extractions.append((chunk.id, extraction))
    if not extractions:
        return None
    try:
        store.replace_document_graph(
            document.kb_id, document.id, old_chunk_ids, extractions
        )
    except GraphStoreError as exc:
        return f"GRAPH_STORE_FAILED: {exc}"
    except Exception as exc:
        return f"GRAPH_FAILED: {exc}"
    return None
