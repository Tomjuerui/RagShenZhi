from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status

from app.api.deps import SessionDep, require_user_id
from app.errors import AppError
from app.models import (
    ChunkOut,
    ChunkPageOut,
    Document,
    DocumentOut,
    DocumentProgressOut,
    GraphViewOut,
)
from app.services import documents as doc_service
from app.services import graph_view as graph_view_service
from app.services.documents import MAX_UPLOAD_BYTES
from app.workers import is_index_inflight, submit_index_job

router = APIRouter(
    prefix="/api",
    tags=["documents"],
    dependencies=[Depends(require_user_id)],
)


@router.post(
    "/kbs/{kb_id}/documents",
    response_model=DocumentOut,
    status_code=status.HTTP_201_CREATED,
)
def upload_document(
    kb_id: int,
    session: SessionDep,
    file: Annotated[UploadFile, File()],
    index: Annotated[bool, Form()] = True,
) -> Document:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    document = doc_service.create_document(
        session,
        kb_id,
        file.filename or "",
        data,
        index_requested=index,
    )
    if index:
        submit_index_job(document.id)  # 上传成功后自动排队；False 表示本进程已在跑
    return document


@router.get("/kbs/{kb_id}/documents", response_model=list[DocumentOut])
def list_documents(kb_id: int, session: SessionDep) -> list[Document]:
    return doc_service.list_documents(session, kb_id)


@router.get("/documents/{doc_id}/chunks", response_model=ChunkPageOut)
def list_chunks(
    doc_id: int,
    session: SessionDep,
    page: Annotated[int, Query(ge=1)] = 1,
    size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> ChunkPageOut:
    chunks, total = doc_service.list_chunks(session, doc_id, page, size)
    return ChunkPageOut(
        items=[
            ChunkOut(
                chunk_id=chunk.id,
                content=chunk.content,
                token_count=chunk.token_count,
                hit_count=chunk.hit_count,
                kind=(chunk.meta or {}).get("kind", "text"),
                section_path=(chunk.meta or {}).get("section_path", []),
                table_no=(chunk.meta or {}).get("table_no"),
                figure_no=(chunk.meta or {}).get("figure_no"),
                asset_id=(chunk.meta or {}).get("asset_id"),
                asset_url=(
                    f"/api/assets/{(chunk.meta or {}).get('asset_id')}/image"
                    if (chunk.meta or {}).get("asset_id")
                    else None
                ),
                meta=chunk.meta or {},
            )
            for chunk in chunks
        ],
        total=total,
        page=page,
        size=size,
    )


@router.get("/documents/{doc_id}/progress", response_model=DocumentProgressOut)
def get_document_progress(doc_id: int, session: SessionDep) -> DocumentProgressOut:
    return DocumentProgressOut(**doc_service.get_document_progress(session, doc_id))


@router.get("/documents/{doc_id}/graph", response_model=GraphViewOut)
def get_document_graph(doc_id: int, session: SessionDep) -> GraphViewOut:
    return graph_view_service.get_document_graph(session, doc_id)


@router.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(doc_id: int, session: SessionDep) -> None:
    if is_index_inflight(doc_id):
        raise AppError(
            "IDX_ALREADY_RUNNING",
            "该文档正在索引",
            status_code=409,
            details={"doc_id": doc_id},
        )
    doc_service.delete_document(session, doc_id)
