from fastapi import APIRouter, Depends, Response

from app.api.deps import SessionDep, require_user_id
from app.db import get_session_factory
from app.models import AssetReviewIn, DocumentAssetOut
from app.services import assets as asset_service
from app.services.enrichment import (
    enrich_document_figures,
    get_vlm_client_from_settings,
)
from app.storage import get_asset_storage

router = APIRouter(
    prefix="/api",
    tags=["assets"],
    dependencies=[Depends(require_user_id)],
)


def _asset_out(asset) -> DocumentAssetOut:
    return DocumentAssetOut(
        id=asset.id,
        doc_id=asset.doc_id,
        kind=asset.kind,
        figure_no=asset.figure_no,
        table_no=asset.table_no,
        caption=asset.caption,
        content_type=asset.content_type,
        sha256=asset.sha256,
        status=asset.status,
        review_status=asset.review_status,
        final_card=asset.final_card,
        asset_url=asset_service.asset_url(asset),
    )


@router.get("/documents/{doc_id}/assets", response_model=list[DocumentAssetOut])
def list_document_assets(doc_id: int, session: SessionDep) -> list[DocumentAssetOut]:
    return [
        _asset_out(asset)
        for asset in asset_service.list_document_assets(session, doc_id)
    ]


@router.get("/assets/{asset_id}/image")
def get_asset_image(asset_id: int, session: SessionDep) -> Response:
    asset = asset_service.get_asset(session, asset_id)
    data = get_asset_storage().get(asset.storage_key)
    return Response(content=data, media_type=asset.content_type)


@router.get("/assets/{asset_id}/table")
def get_asset_table(asset_id: int, session: SessionDep) -> Response:
    asset = asset_service.get_asset(session, asset_id)
    data = get_asset_storage().get(asset.storage_key)
    return Response(content=data, media_type=asset.content_type)


@router.post("/documents/{doc_id}/enrich")
def enrich_document(doc_id: int) -> dict:
    session = get_session_factory()()
    try:
        vlm = get_vlm_client_from_settings()
        counts = enrich_document_figures(session, doc_id, vlm=vlm)
        return {"doc_id": doc_id, **counts, "vlm_configured": vlm is not None}
    finally:
        session.close()


@router.patch("/assets/{asset_id}/review", response_model=DocumentAssetOut)
def review_asset(
    asset_id: int, payload: AssetReviewIn, session: SessionDep
) -> DocumentAssetOut:
    asset = asset_service.get_asset(session, asset_id)
    asset.review_status = payload.review_status
    asset.review_note = payload.review_note
    session.commit()
    session.refresh(asset)
    return _asset_out(asset)
