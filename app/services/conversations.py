from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.errors import AppError
from app.models import (
    KB,
    Conversation,
    ConversationCreate,
    Message,
    MessageOut,
    MessagePageOut,
    RetrievalRef,
)
from app.services.kbs import KB_NOT_FOUND

CONV_NOT_FOUND = "CONV_NOT_FOUND"


def get_owned_conversation(
    session: Session, conversation_id: int, user_id: str
) -> Conversation:
    conversation = session.get(Conversation, conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise AppError(
            CONV_NOT_FOUND,
            "会话不存在",
            status_code=404,
            details={"conversation_id": conversation_id},
        )
    return conversation


def _commit(session: Session) -> None:
    try:
        session.commit()
    except Exception:
        session.rollback()
        raise


def create_conversation(
    session: Session, user_id: str, payload: ConversationCreate
) -> Conversation:
    if payload.kb_id is not None and session.get(KB, payload.kb_id) is None:
        raise AppError(
            KB_NOT_FOUND,
            "知识库不存在",
            status_code=404,
            details={"kb_id": payload.kb_id},
        )
    conversation = Conversation(
        user_id=user_id,
        kb_id=payload.kb_id,
        title=payload.title,
    )
    session.add(conversation)
    _commit(session)
    session.refresh(conversation)
    return conversation


def list_conversations(
    session: Session, user_id: str
) -> list[Conversation]:
    statement = (
        select(Conversation)
        .where(Conversation.user_id == user_id)
        .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
    )
    return list(session.scalars(statement))


def delete_conversation(
    session: Session, conversation_id: int, user_id: str
) -> None:
    conversation = get_owned_conversation(session, conversation_id, user_id)
    session.delete(conversation)
    _commit(session)


def list_messages(
    session: Session,
    conversation_id: int,
    user_id: str,
    before: int | None,
    limit: int,
) -> MessagePageOut:
    get_owned_conversation(session, conversation_id, user_id)
    statement = select(Message).where(
        Message.conversation_id == conversation_id
    )
    if before is not None:
        statement = statement.where(Message.id < before)
    rows = list(
        session.scalars(
            statement.order_by(Message.id.desc()).limit(limit + 1)
        )
    )
    has_more = len(rows) > limit
    rows = rows[:limit]
    rows.reverse()
    next_before = rows[0].id if has_more and rows else None
    return MessagePageOut(
        items=[MessageOut.model_validate(row) for row in rows],
        limit=limit,
        has_more=has_more,
        next_before=next_before,
    )


def append_message(
    session: Session,
    conversation_id: int,
    user_id: str,
    role: str,
    content: str,
    token_count: int = 0,
    status: str = "done",
    title_if_empty: str | None = None,
    refs: Sequence[dict[str, object]] | None = None,
) -> Message:
    conversation = get_owned_conversation(session, conversation_id, user_id)
    if role not in {"user", "assistant"}:
        raise ValueError("invalid role")
    if status not in {"done", "partial"}:
        raise ValueError("invalid status")
    if not content.strip():
        raise ValueError("content must not be blank")
    if title_if_empty and conversation.title is None:
        conversation.title = title_if_empty
    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
        token_count=token_count,
        status=status,
    )
    session.add(message)
    if refs:
        session.flush()  # 先取得 message.id，引用与消息同一事务提交
        session.add_all(
            RetrievalRef(
                message_id=message.id,
                source_type=str(ref["source_type"]),
                ref_id=str(ref["ref_id"]),
                score=None if ref.get("score") is None else float(ref["score"]),
                meta=dict(ref.get("meta") or {}),
            )
            for ref in refs
        )
    conversation.updated_at = datetime.now(UTC)
    _commit(session)
    session.refresh(message)
    return message
