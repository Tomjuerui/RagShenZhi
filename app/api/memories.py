from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, status

from app.api.deps import SessionDep, require_user_id
from app.models import MemoryClearIn, MemoryClearOut, MemoryPageOut
from app.services import memories as memory_service

router = APIRouter(
    prefix="/api",
    tags=["memories"],
    dependencies=[Depends(require_user_id)],
)


@router.get("/memories", response_model=MemoryPageOut)
def list_memories(
    session: SessionDep,
    user_id: Annotated[str, Depends(require_user_id)],
    memory_type: Annotated[
        Literal["all", "fact", "event"], Query(alias="type")
    ] = "all",
    memory_status: Annotated[
        Literal["active", "deleted", "all"], Query(alias="status")
    ] = "active",
    page: Annotated[int, Query(ge=1)] = 1,
    size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> MemoryPageOut:
    return memory_service.list_memories(
        session, user_id, memory_type, memory_status, page, size
    )


@router.delete("/memories/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_memory(
    memory_id: int,
    session: SessionDep,
    user_id: Annotated[str, Depends(require_user_id)],
) -> None:
    memory_service.delete_memory(session, user_id, memory_id)


@router.delete("/memories", response_model=MemoryClearOut)
def clear_memories(
    payload: MemoryClearIn,
    session: SessionDep,
    user_id: Annotated[str, Depends(require_user_id)],
) -> MemoryClearOut:
    return memory_service.clear_memories(session, user_id, payload.confirm)
