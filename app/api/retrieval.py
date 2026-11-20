from fastapi import APIRouter, Depends

from app.api.deps import SessionDep, require_user_id
from app.models import SearchIn, SearchOut
from app.services import retrieval as retrieval_service

router = APIRouter(
    prefix="/api",
    tags=["retrieval"],
    dependencies=[Depends(require_user_id)],
)


@router.post("/kbs/{kb_id}/search", response_model=SearchOut)
def search_kb(kb_id: int, payload: SearchIn, session: SessionDep) -> SearchOut:
    return retrieval_service.search_kb(session, kb_id, payload)
