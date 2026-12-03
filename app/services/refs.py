import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.errors import AppError
from app.models import (
    Message,
    RetrievalRef,
    RetrievalRefOut,
    RetrievalRefsOut,
)
from app.services.conversations import get_owned_conversation

logger = logging.getLogger("app.refs")

REF_SOURCE_TYPES = {"vector", "graph", "memory"}
MESSAGE_NOT_FOUND = "CONV_MESSAGE_NOT_FOUND"


def dedupe_refs(
    refs: list[dict[str, object]],
) -> list[dict[str, object]]:
    seen: set[tuple[object, object]] = set()
    unique: list[dict[str, object]] = []
    for ref in refs:
        source_type = ref.get("source_type")
        ref_id = ref.get("ref_id")
        if source_type not in REF_SOURCE_TYPES or ref_id is None:
            logger.warning(
                "ref_dropped",
                extra={"source_type": source_type, "ref_id": ref_id},
            )
            continue
        key = (source_type, ref_id)
        if key in seen:
            continue
        seen.add(key)
        unique.append(ref)
    return unique


def list_message_refs(
    session: Session,
    conversation_id: int,
    message_id: int,
    user_id: str,
) -> RetrievalRefsOut:
    get_owned_conversation(session, conversation_id, user_id)
    message = session.get(Message, message_id)
    if message is None or message.conversation_id != conversation_id:
        raise AppError(
            MESSAGE_NOT_FOUND,
            "消息不存在",
            status_code=404,
            details={"message_id": message_id},
        )
    rows = list(
        session.scalars(
            select(RetrievalRef)
            .where(RetrievalRef.message_id == message_id)
            .order_by(RetrievalRef.id)
        )
    )
    return RetrievalRefsOut(
        message_id=message_id,
        total=len(rows),
        items=[RetrievalRefOut.model_validate(row) for row in rows],
    )
