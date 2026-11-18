from fastapi import APIRouter, Depends, Response, status

from app.api.deps import SessionDep, require_user_id
from app.errors import AppError
from app.models import IndexTriggerIn, IndexTriggerOut
from app.services import indexing as indexing_service
from app.workers import is_index_inflight, submit_index_job

router = APIRouter(
    prefix="/api",
    tags=["indexing"],
    dependencies=[Depends(require_user_id)],
)


@router.post(
    "/documents/{doc_id}/index",
    response_model=IndexTriggerOut,
    status_code=status.HTTP_202_ACCEPTED,
)
def trigger_index(
    doc_id: int,
    payload: IndexTriggerIn,
    session: SessionDep,
    response: Response,
) -> IndexTriggerOut:
    if is_index_inflight(doc_id):
        raise AppError(
            indexing_service.IDX_ALREADY_RUNNING,
            "该文档正在索引",
            status_code=409,
            details={"doc_id": doc_id},
        )
    prepared = indexing_service.prepare_index(session, doc_id, payload)
    if not prepared.result.scheduled:
        response.status_code = status.HTTP_200_OK
        return prepared.result
    if not submit_index_job(doc_id, prepared.types):
        raise AppError(
            indexing_service.IDX_ALREADY_RUNNING,
            "该文档正在索引",
            status_code=409,
            details={"doc_id": doc_id},
        )
    return prepared.result
