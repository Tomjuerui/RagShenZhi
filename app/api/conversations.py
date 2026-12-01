import threading
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, status
from fastapi.responses import StreamingResponse

from app.api.deps import SessionDep, require_user_id
from app.api.sse import iter_sse
from app.models import (
    AskIn,
    Conversation,
    ConversationCreate,
    ConversationOut,
    MessagePageOut,
    RetrievalRefsOut,
)
from app.services import ask as ask_service
from app.services import conversations as conv_service
from app.services import refs as refs_service

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}

router = APIRouter(
    prefix="/api",
    tags=["conversations"],
    dependencies=[Depends(require_user_id)],
)


@router.post(
    "/conversations",
    response_model=ConversationOut,
    status_code=status.HTTP_201_CREATED,
)
def create_conversation(
    payload: ConversationCreate,
    session: SessionDep,
    user_id: Annotated[str, Depends(require_user_id)],
) -> Conversation:
    return conv_service.create_conversation(session, user_id, payload)


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(
    session: SessionDep,
    user_id: Annotated[str, Depends(require_user_id)],
) -> list[Conversation]:
    return conv_service.list_conversations(session, user_id)


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_conversation(
    conversation_id: int,
    session: SessionDep,
    user_id: Annotated[str, Depends(require_user_id)],
) -> None:
    conv_service.delete_conversation(session, conversation_id, user_id)


@router.get(
    "/conversations/{conversation_id}/messages",
    response_model=MessagePageOut,
)
def list_messages(
    conversation_id: int,
    session: SessionDep,
    user_id: Annotated[str, Depends(require_user_id)],
    before: Annotated[int | None, Query(ge=1)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> MessagePageOut:
    return conv_service.list_messages(
        session, conversation_id, user_id, before, limit
    )


@router.get(
    "/conversations/{conversation_id}/messages/{message_id}/refs",
    response_model=RetrievalRefsOut,
)
def list_message_refs(
    conversation_id: int,
    message_id: int,
    session: SessionDep,
    user_id: Annotated[str, Depends(require_user_id)],
) -> RetrievalRefsOut:
    return refs_service.list_message_refs(
        session, conversation_id, message_id, user_id
    )


@router.post("/conversations/{conversation_id}/ask")
def ask_conversation(
    conversation_id: int,
    payload: AskIn,
    request: Request,
    session: SessionDep,
    user_id: Annotated[str, Depends(require_user_id)],
) -> StreamingResponse:
    context = ask_service.prepare_ask(
        session, conversation_id, user_id, payload.question
    )
    cancel_event = threading.Event()
    events = ask_service.stream_ask_events(context, cancel_event=cancel_event)
    return StreamingResponse(
        iter_sse(request, events, cancel_event),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
