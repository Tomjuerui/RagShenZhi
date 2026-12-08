import csv
import hashlib
import io
from dataclasses import dataclass, replace

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Document, DocumentAsset
from app.parsers.base import ParsedDocument, TableBlock
from app.storage import AssetStorage, get_asset_storage


@dataclass(frozen=True)
class PreparedTableAsset:
    sha256: str
    storage_key: str
    caption: str
    table_no: str | None
    row_count: int
    column_count: int
    size_bytes: int
    summary: dict


def _csv_bytes(block: TableBlock) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(block.headers)
    for row in block.rows:
        writer.writerow([cell.value for cell in row])
    return buffer.getvalue().encode("utf-8")


def prepare_large_table_assets(
    parsed: ParsedDocument,
    storage: AssetStorage | None = None,
) -> tuple[ParsedDocument, list[PreparedTableAsset]]:
    settings = get_settings()
    store = storage or get_asset_storage()
    prepared: list[PreparedTableAsset] = []
    blocks: list = []
    for block in parsed.blocks:
        if not isinstance(block, TableBlock):
            blocks.append(block)
            continue
        row_count = len(block.rows)
        char_count = sum(len(cell.value) for row in block.rows for cell in row)
        if (
            row_count <= settings.large_table_rows
            and char_count <= settings.large_table_chars
        ):
            blocks.append(block)
            continue
        data = _csv_bytes(block)
        sha = hashlib.sha256(data).hexdigest()
        key = f"tables/{sha[:12]}.csv"
        store.put(key, data, "text/csv")
        summary = {
            "caption": block.caption,
            "table_no": block.table_no,
            "columns": block.headers,
            "row_count": row_count,
            "column_count": len(block.headers),
            "sample_rows": [
                [cell.value for cell in row]
                for row in block.rows[: settings.large_table_sample_rows]
            ],
        }
        prepared.append(
            PreparedTableAsset(
                sha256=sha,
                storage_key=key,
                caption=block.caption,
                table_no=block.table_no,
                row_count=row_count,
                column_count=len(block.headers),
                size_bytes=len(data),
                summary=summary,
            )
        )
        blocks.append(
            replace(
                block,
                meta={
                    **block.meta,
                    "large_table": True,
                    "table_asset_key": key,
                    "row_count": row_count,
                    "column_count": len(block.headers),
                    "sample_rows": settings.large_table_sample_rows,
                },
            )
        )
    return replace(parsed, blocks=blocks), prepared


def save_prepared_table_assets(
    session: Session,
    document: Document,
    prepared: list[PreparedTableAsset],
) -> list[DocumentAsset]:
    assets: list[DocumentAsset] = []
    for item in prepared:
        existing = session.scalar(
            select(DocumentAsset).where(
                DocumentAsset.doc_id == document.id,
                DocumentAsset.sha256 == item.sha256,
                DocumentAsset.parse_version == document.parse_version,
            )
        )
        if existing is not None:
            assets.append(existing)
            continue
        asset = DocumentAsset(
            doc_id=document.id,
            parse_version=document.parse_version,
            kind="table",
            table_no=item.table_no,
            caption=item.caption,
            sha256=item.sha256,
            content_type="text/csv",
            storage_key=item.storage_key,
            size_bytes=item.size_bytes,
            status="stored",
            review_status="auto",
            final_card=item.summary,
            confidence=1.0,
        )
        session.add(asset)
        assets.append(asset)
    return assets
