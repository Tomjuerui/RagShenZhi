import logging

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.errors import AppError
from app.models import Memory, MemoryClearOut, MemoryOut, MemoryPageOut

logger = logging.getLogger("app.memories")

MEM_NOT_FOUND = "MEM_NOT_FOUND"
MEM_CONFIRM_MISMATCH = "MEM_CONFIRM_MISMATCH"
CLEAR_CONFIRM = "清空"


def _filters(user_id: str, memory_type: str, status: str):
    conditions = [Memory.user_id == user_id]
    if memory_type in {"fact", "event"}:
        conditions.append(Memory.type == memory_type)
    if status in {"active", "deleted"}:
        conditions.append(Memory.status == status)
    return conditions


def list_memories(
    session: Session,
    user_id: str,
    memory_type: str,
    status: str,
    page: int,
    size: int,
) -> MemoryPageOut:
    conditions = _filters(user_id, memory_type, status)
    total = session.scalar(
        select(func.count()).select_from(Memory).where(*conditions)
    ) or 0
    rows = list(
        session.scalars(
            select(Memory)
            .where(*conditions)
            .order_by(Memory.updated_at.desc(), Memory.id.desc())
            .offset((page - 1) * size)
            .limit(size)
        )
    )
    return MemoryPageOut(
        items=[MemoryOut.model_validate(row) for row in rows],
        total=total,
        page=page,
        size=size,
    )


def delete_memory(session: Session, user_id: str, memory_id: int) -> None:
    row = session.get(Memory, memory_id)
    if row is None or row.user_id != user_id:
        raise AppError(
            MEM_NOT_FOUND,
            "记忆不存在",
            status_code=404,
            details={"memory_id": memory_id},
        )
    if row.status == "deleted":
        return
    row.status = "deleted"
    session.commit()
    logger.info("memory_deleted", extra={"memory_id": memory_id})


def clear_memories(
    session: Session, user_id: str, confirm: str
) -> MemoryClearOut:
    if confirm != CLEAR_CONFIRM:
        raise AppError(
            MEM_CONFIRM_MISMATCH,
            "请输入“清空”确认",
            status_code=400,
        )
    result = session.execute(
        update(Memory)
        .where(Memory.user_id == user_id, Memory.status == "active")
        .values(status="deleted")
    )
    session.commit()
    deleted = result.rowcount or 0
    logger.info("memories_cleared", extra={"deleted": deleted})
    return MemoryClearOut(deleted=deleted)
