import hashlib
import logging
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.errors import AppError
from app.models import KB, Chunk, Document
from app.parsers import DocumentParseError, parse_document_with_assets, serialize
from app.rag.graph_store import GraphStoreError, get_graph_store
from app.services import assets as asset_service
from app.services import table_assets as table_asset_service
from app.services.kbs import KB_NOT_FOUND
from app.storage import get_asset_storage

logger = logging.getLogger("app.documents")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_SUFFIXES = frozenset({".pdf", ".docx", ".xlsx", ".txt", ".md"})
PARSER_VERSION = "1"
DOC_NOT_FOUND = "DOC_NOT_FOUND"
DEFAULT_CHUNK_PAGE_SIZE = 20
GRAPH_DELETE_FAILED = "GRAPH_DELETE_FAILED"
DOC_STORAGE_FAILED = "DOC_STORAGE_FAILED"


def _ensure_kb(session: Session, kb_id: int) -> None:
    if session.get(KB, kb_id) is None:
        raise AppError(
            KB_NOT_FOUND,
            "知识库不存在",
            status_code=404,
            details={"kb_id": kb_id},
        )


def _safe_filename(filename: str) -> str:
    return Path(filename.replace("\\", "/")).name


def create_document(
    session: Session,
    kb_id: int,
    filename: str,
    data: bytes,
    index_requested: bool,
) -> Document:
    safe_name = _safe_filename(filename)
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise AppError(
            "DOC_UNSUPPORTED_TYPE",
            "不支持的文件类型",
            status_code=415,
            details={"filename": safe_name, "allowed": sorted(ALLOWED_SUFFIXES)},
        )
    if len(data) > MAX_UPLOAD_BYTES:
        raise AppError(
            "DOC_TOO_LARGE",
            "文件超过 20 MB",
            status_code=413,
            details={"max_bytes": MAX_UPLOAD_BYTES},
        )
    _ensure_kb(session, kb_id)
    try:
        parsed = parse_document_with_assets(safe_name, data)
        parsed, prepared_tables = table_asset_service.prepare_large_table_assets(
            parsed
        )
    except DocumentParseError as exc:
        raise AppError(
            "DOC_PARSE_FAILED",
            "文档解析失败",
            status_code=422,
            details={"filename": safe_name, "reason": str(exc)},
        ) from exc
    content = serialize(parsed)

    file_sha = hashlib.sha256(data).hexdigest()
    storage_key = f"originals/{file_sha[:2]}/{file_sha}{suffix}"
    try:
        get_asset_storage().put(
            storage_key, data, "application/octet-stream"
        )
    except Exception as exc:
        raise AppError(
            DOC_STORAGE_FAILED,
            "原始文件保存失败",
            status_code=500,
        ) from exc

    document = Document(
        kb_id=kb_id,
        title=safe_name,
        content=content,
        source_format=suffix.lstrip("."),
        original_sha256=file_sha,
        original_size=len(data),
        storage_key=storage_key,
        parser_name=suffix.lstrip("."),
        parser_version=PARSER_VERSION,
        parse_version=1,
        active_index_version=0,
        pipeline_status="UPLOADED",
    )
    session.add(document)
    try:
        session.commit()
    except Exception:
        session.rollback()
        raise
    session.refresh(document)
    try:
        asset_service.save_parsed_assets(session, document, parsed)
        table_asset_service.save_prepared_table_assets(
            session, document, prepared_tables
        )
        session.commit()
    except Exception:
        session.rollback()
        logger.exception(
            "document_asset_persist_failed", extra={"doc_id": document.id}
        )
    logger.info(
        "document_created",
        extra={
            "kb_id": kb_id,
            "doc_id": document.id,
            "index_requested": index_requested,
            "source_format": suffix.lstrip("."),
            "figures": len(parsed.assets),
        },
    )
    return document


def list_documents(session: Session, kb_id: int) -> list[Document]:
    _ensure_kb(session, kb_id)
    statement = (
        select(Document)
        .where(Document.kb_id == kb_id)
        .order_by(Document.id)
    )
    return list(session.scalars(statement))


def list_chunks(
    session: Session, doc_id: int, page: int, size: int
) -> tuple[list[Chunk], int]:
    if session.get(Document, doc_id) is None:
        raise AppError(
            DOC_NOT_FOUND,
            "文档不存在",
            status_code=404,
            details={"doc_id": doc_id},
        )
    total = session.scalar(
        select(func.count()).select_from(Chunk).where(Chunk.doc_id == doc_id)
    ) or 0
    statement = (
        select(Chunk)
        .where(Chunk.doc_id == doc_id)
        .order_by(Chunk.id)
        .offset((page - 1) * size)
        .limit(size)
    )
    return list(session.scalars(statement)), total


def get_document_progress(session: Session, doc_id: int) -> dict:
    document = session.get(Document, doc_id)
    if document is None:
        raise AppError(
            DOC_NOT_FOUND,
            "文档不存在",
            status_code=404,
            details={"doc_id": doc_id},
        )
    chunks = list(
        session.scalars(
            select(Chunk).where(
                Chunk.doc_id == doc_id,
                Chunk.index_version == document.active_index_version,
            )
        )
    )
    tables = sum(
        1 for chunk in chunks if (chunk.meta or {}).get("kind") == "table"
    )
    figures = sum(
        1 for chunk in chunks if (chunk.meta or {}).get("kind") == "figure"
    )
    return {
        "doc_id": document.id,
        "pipeline_status": document.pipeline_status,
        "pipeline_stage": document.pipeline_stage,
        "active_index_version": document.active_index_version,
        "progress": document.stage_progress or {},
        "counts": {
            "chunks": len(chunks),
            "tables": tables,
            "figures": figures,
            "embedded": len(chunks),
        },
        "warnings": document.warnings or [],
        "error": document.error,
    }


def delete_document(session: Session, doc_id: int) -> None:
    document = session.get(Document, doc_id)
    if document is None:
        raise AppError(
            DOC_NOT_FOUND,
            "文档不存在",
            status_code=404,
            details={"doc_id": doc_id},
        )
    if document.embed_status == "running" or document.graph_status == "running":
        raise AppError(
            "IDX_ALREADY_RUNNING",
            "该文档正在索引",
            status_code=409,
            details={"doc_id": doc_id},
        )
    if document.pipeline_status in {
        "PARSING",
        "ENRICHING",
        "CHUNKING",
        "EMBEDDING",
        "INDEXING",
    }:
        raise AppError(
            "IDX_ALREADY_RUNNING",
            "该文档正在索引",
            status_code=409,
            details={"doc_id": doc_id},
        )
    chunk_ids = list(
        session.scalars(select(Chunk.id).where(Chunk.doc_id == doc_id))
    )
    try:
        get_graph_store().delete_document_graph(doc_id, chunk_ids)
    except GraphStoreError as exc:
        raise AppError(
            GRAPH_DELETE_FAILED,
            "图谱清理失败",
            status_code=500,
        ) from exc
    storage_key = document.storage_key
    asset_service.delete_document_assets(session, doc_id)
    session.delete(document)
    try:
        session.commit()
    except Exception:
        session.rollback()
        raise
    if storage_key:
        try:
            get_asset_storage().delete(storage_key)
        except Exception:
            logger.warning(
                "document_original_delete_failed",
                extra={"doc_id": doc_id, "storage_key": storage_key},
            )
