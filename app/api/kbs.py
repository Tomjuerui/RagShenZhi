from fastapi import APIRouter, Depends, status

from app.api.deps import SessionDep, require_user_id
from app.models import KB, KBCreate, KBOut
from app.services import kbs as kb_service

router = APIRouter(
    prefix="/api",
    tags=["kbs"],
    dependencies=[Depends(require_user_id)],
)


@router.post("/kbs", response_model=KBOut, status_code=status.HTTP_201_CREATED)
def create_kb(payload: KBCreate, session: SessionDep) -> KB:
    return kb_service.create_kb(session, payload)


@router.get("/kbs", response_model=list[KBOut])
def list_kbs(session: SessionDep) -> list[KB]:
    return kb_service.list_kbs(session)


@router.delete("/kbs/{kb_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_kb(kb_id: int, session: SessionDep) -> None:
    kb_service.delete_kb(session, kb_id)
