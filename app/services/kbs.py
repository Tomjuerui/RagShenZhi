from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.errors import AppError
from app.models import KB, Document, KBCreate
from app.rag.graph_store import GraphStoreError, get_graph_store

KB_NOT_FOUND = "KB_NOT_FOUND"
GRAPH_DELETE_FAILED = "GRAPH_DELETE_FAILED"
ACTIVE_STATUSES = ("pending", "running")
PIPELINE_ACTIVE_STATUSES = (
    "PARSING",
    "ENRICHING",
    "CHUNKING",
    "EMBEDDING",
    "INDEXING",
)

_ACTIVE_DOC = or_(
    Document.embed_status.in_(ACTIVE_STATUSES),
    Document.graph_status.in_(ACTIVE_STATUSES),
    Document.pipeline_status.in_(PIPELINE_ACTIVE_STATUSES),
)
_FAILED_DOC = or_(
    Document.embed_status == "failed",
    Document.graph_status == "failed",
    Document.pipeline_status == "FAILED",
)


def _commit(session: Session) -> None:
    try:
        session.commit()
    except Exception:
        session.rollback()
        raise


def create_kb(session: Session, payload: KBCreate) -> KB:
    kb = KB(**payload.model_dump())
    session.add(kb)
    _commit(session)
    session.refresh(kb)
    return kb


def list_kbs(session: Session) -> list[KB]:
    statement = (
        select(
            KB,
            func.count(Document.id).label("document_count"),
            func.count(Document.id).filter(_ACTIVE_DOC).label("active_count"),
            func.count(Document.id).filter(_FAILED_DOC).label("failed_count"),
        )
        .outerjoin(Document, Document.kb_id == KB.id)
        .group_by(KB.id)
        .order_by(KB.id)
    )
    kbs: list[KB] = []
    for kb, document_count, active_count, failed_count in session.execute(statement):
        kb.document_count = document_count  # KBOut 按属性读取，不落库
        kb.active_count = active_count
        kb.failed_count = failed_count
        kbs.append(kb)
    return kbs


def delete_kb(session: Session, kb_id: int) -> None:
    kb = session.get(KB, kb_id)
    if kb is None:
        raise AppError(
            KB_NOT_FOUND,
            "知识库不存在",
            status_code=404,
            details={"kb_id": kb_id},
        )
    running = session.scalar(
        select(func.count())
        .select_from(Document)
        .where(
            Document.kb_id == kb_id,
            or_(
                Document.embed_status == "running",
                Document.graph_status == "running",
                Document.pipeline_status.in_(
                    ("PARSING", "ENRICHING", "CHUNKING", "EMBEDDING", "INDEXING")
                ),
            ),
        )
    ) or 0
    if running:
        raise AppError(
            "IDX_ALREADY_RUNNING",
            "知识库有索引任务进行中",
            status_code=409,
            details={"kb_id": kb_id, "running_documents": running},
        )
    try:
        get_graph_store().delete_kb_graph(kb_id)
    except GraphStoreError as exc:
        raise AppError(
            GRAPH_DELETE_FAILED,
            "图谱清理失败",
            status_code=500,
        ) from exc
    session.delete(kb)
    _commit(session)
