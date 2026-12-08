import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.errors import AppError
from app.models import Document, DocumentAsset
from app.parsers import ParsedDocument
from app.storage import AssetStorage, get_asset_storage

logger = logging.getLogger("app.assets")

ASSET_NOT_FOUND = "ASSET_NOT_FOUND"


def asset_url(asset: DocumentAsset) -> str:
    if asset.kind == "table":
        return f"/api/assets/{asset.id}/table"
    return f"/api/assets/{asset.id}/image"


def save_parsed_assets(
    session: Session,
    document: Document,
    parsed: ParsedDocument,
    storage: AssetStorage | None = None,
) -> dict[str, DocumentAsset]:
    store = storage or get_asset_storage()
    saved: dict[str, DocumentAsset] = {}
    for item in parsed.assets:
        existing = session.scalar(
            select(DocumentAsset).where(
                DocumentAsset.doc_id == document.id,
                DocumentAsset.sha256 == item.sha256,
                DocumentAsset.parse_version == document.parse_version,
            )
        )
        if existing is not None:
            saved[item.figure_no] = existing
            continue
        store.put(item.relative_path, item.data, item.content_type)
        asset = DocumentAsset(
            doc_id=document.id,
            parse_version=document.parse_version,
            kind="image",
            figure_no=item.figure_no,
            caption=item.caption,
            sha256=item.sha256,
            content_type=item.content_type,
            storage_key=item.relative_path,
            size_bytes=len(item.data),
            status="stored",
            review_status="auto",
        )
        session.add(asset)
        saved[item.figure_no] = asset
    return saved


def list_document_assets(session: Session, doc_id: int) -> list[DocumentAsset]:
    return list(
        session.scalars(
            select(DocumentAsset)
            .where(DocumentAsset.doc_id == doc_id)
            .order_by(DocumentAsset.id)
        )
    )


def get_asset(session: Session, asset_id: int) -> DocumentAsset:
    asset = session.get(DocumentAsset, asset_id)
    if asset is None:
        raise AppError(
            ASSET_NOT_FOUND,
            "资产不存在",
            status_code=404,
            details={"asset_id": asset_id},
        )
    return asset


def delete_document_assets(session: Session, doc_id: int) -> None:
    assets = list_document_assets(session, doc_id)
    storage = get_asset_storage()
    for asset in assets:
        try:
            storage.delete(asset.storage_key)
        except Exception:
            logger.warning(
                "asset_file_delete_failed",
                extra={"doc_id": doc_id, "asset_id": asset.id},
            )
        session.delete(asset)


def resolve_asset_for_figure(
    session: Session, doc_id: int, figure_no: str | None
) -> DocumentAsset | None:
    if not figure_no:
        return None
    return session.scalar(
        select(DocumentAsset)
        .where(
            DocumentAsset.doc_id == doc_id,
            DocumentAsset.figure_no == figure_no,
        )
        .order_by(DocumentAsset.id.desc())
    )
