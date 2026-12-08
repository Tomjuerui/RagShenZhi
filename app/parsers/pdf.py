import hashlib
import re
from dataclasses import dataclass, field, replace
from io import BytesIO

import pdfplumber
from pypdf import PdfReader

from app.parsers.base import (
    Cell,
    DocumentParseError,
    FigureBlock,
    ParagraphBlock,
    ParseContext,
    ParsedAsset,
    ParsedDocument,
    SourceLocator,
    TableBlock,
    clean_text,
    make_block_id,
)

_TABLE_CAPTION_RE = re.compile(r"^表\s*[0-9A-Za-z]+")
_FIGURE_CAPTION_RE = re.compile(r"^图\s*[0-9A-Za-z]+")


def _fallback_text(data: bytes) -> str:
    if not data.startswith(b"%PDF-"):
        raise DocumentParseError("不是有效的 PDF 文件")
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise DocumentParseError("PDF 已加密，无法解析")
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except DocumentParseError:
        raise
    except Exception as exc:
        raise DocumentParseError("PDF 解析失败") from exc
    return clean_text(text)


def _normalize_header(row: list[str]) -> tuple[str, ...]:
    return tuple("".join(cell.split()).casefold() for cell in row)


def _header_similarity(left: list[str], right: list[str]) -> float:
    a = _normalize_header(left)
    b = _normalize_header(right)
    if not a or not b or len(a) != len(b):
        return 0.0
    same = sum(1 for x, y in zip(a, b, strict=True) if x == y)
    return same / len(a)


@dataclass
class RawTable:
    page_no: int
    top: float
    bottom: float
    page_height: float
    caption: str
    grid: list[list[str]]
    bbox: tuple[float, float, float, float] | None = None


@dataclass
class TableRun:
    page_start: int
    page_end: int
    caption: str
    grid: list[list[str]]
    bbox: tuple[float, float, float, float] | None
    metadata: dict = field(default_factory=dict)


def _can_merge(run: TableRun, table: RawTable) -> bool:
    if table.page_no != run.page_end + 1:
        return False
    if table.top > table.page_height * 0.30:
        return False
    if not run.grid or not table.grid:
        return False
    if len(run.grid[0]) != len(table.grid[0]):
        return False
    return _header_similarity(run.grid[0], table.grid[0]) >= 0.9


def merge_raw_tables(tables: list[RawTable]) -> list[TableRun]:
    runs: list[TableRun] = []
    for table in tables:
        if runs and _can_merge(runs[-1], table):
            run = runs[-1]
            rows = table.grid[1:]
            if _normalize_header(table.grid[0]) == _normalize_header(run.grid[0]):
                run.metadata["removed_repeated_headers"] = (
                    run.metadata.get("removed_repeated_headers", 0) + 1
                )
            run.grid.extend(rows)
            run.page_end = table.page_no
            run.metadata["cross_page"] = True
            continue
        runs.append(
            TableRun(
                page_start=table.page_no,
                page_end=table.page_no,
                caption=table.caption,
                grid=table.grid,
                bbox=table.bbox,
                metadata={"cross_page": False},
            )
        )
    return runs


def _page_lines(page) -> list[dict]:
    try:
        return page.extract_text_lines()
    except Exception:
        return []


def _find_caption(
    lines: list[dict],
    bbox: tuple[float, float, float, float],
    pattern: re.Pattern,
    prefer_above: bool,
) -> str:
    _, top, _, bottom = bbox
    candidates: list[tuple[float, str]] = []
    for line in lines:
        text = (line.get("text") or "").strip()
        if not pattern.match(text):
            continue
        line_bottom = float(line.get("bottom", 0))
        line_top = float(line.get("top", 0))
        if prefer_above and line_bottom <= top + 5:
            distance = top - line_bottom
        elif not prefer_above and line_top >= bottom - 5:
            distance = line_top - bottom
        else:
            continue
        if distance <= 80:
            candidates.append((distance, text))
    return min(candidates, default=(0, ""))[1]


def _table_number(caption: str) -> str | None:
    match = _TABLE_CAPTION_RE.match(caption)
    return match.group(0).replace(" ", "") if match else None


def _cell(value: object) -> str:
    return "" if value is None else str(value).replace("\n", " ").strip()


def _pdf_table_block(
    run: TableRun,
    document_key: str,
    ordinal: int,
) -> TableBlock | None:
    if not run.grid or len(run.grid) < 2:
        return None
    headers = [_cell(cell) for cell in run.grid[0]]
    width = max(len(headers), max((len(row) for row in run.grid[1:]), default=0))
    headers = (headers + [""] * width)[:width]
    headers = [header or f"列{index + 1}" for index, header in enumerate(headers)]
    rows = [
        [Cell(value=_cell(value)) for value in (row + [""] * width)[:width]]
        for row in run.grid[1:]
        if any(_cell(value) for value in row)
    ]
    source = SourceLocator(format="pdf", page=run.page_start, bbox=run.bbox)
    content = "\n".join(
        ["\t".join([run.caption, *headers])]
        + ["\t".join(cell.value for cell in row) for row in rows]
    )
    return TableBlock(
        block_id=make_block_id(document_key, source, "table", content),
        ordinal=ordinal,
        parent_id=None,
        section_path=(),
        source=source,
        caption=run.caption,
        headers=headers,
        rows=rows,
        table_no=_table_number(run.caption),
        meta={
            "cross_page": run.metadata.get("cross_page", False),
            "page_start": run.page_start,
            "page_end": run.page_end,
            "removed_repeated_headers": run.metadata.get(
                "removed_repeated_headers", 0
            ),
            "row_count": len(rows),
            "column_count": len(headers),
        },
    )


def _image_png(page, bbox: tuple[float, float, float, float]) -> bytes | None:
    try:
        image = page.crop(bbox, strict=False).to_image(resolution=150)
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()
    except Exception:
        return None


class PdfParser:
    suffixes = frozenset({".pdf"})
    capabilities = frozenset({"text", "tables", "images"})

    def sniff(self, data: bytes) -> bool:
        return data.startswith(b"%PDF-")

    def parse(self, data: bytes, ctx: ParseContext) -> ParsedDocument:
        if not data.startswith(b"%PDF-"):
            raise DocumentParseError("不是有效的 PDF 文件")
        try:
            with pdfplumber.open(BytesIO(data)) as pdf:
                return self._parse_layout(pdf, data)
        except DocumentParseError:
            raise
        except Exception:
            text = _fallback_text(data)
            source = SourceLocator(format="pdf")
            return ParsedDocument(
                blocks=[
                    ParagraphBlock(
                        block_id=make_block_id("", source, "paragraph", text),
                        ordinal=0,
                        parent_id=None,
                        section_path=(),
                        source=source,
                        text=text,
                    )
                ]
            )

    def _parse_layout(self, pdf, data: bytes) -> ParsedDocument:
        document_key = hashlib.sha256(data).hexdigest()
        blocks: list = []
        assets: list[ParsedAsset] = []
        warnings: list[str] = []
        raw_tables: list[RawTable] = []
        figure_index = 0
        ordinal = 0
        page_count = len(pdf.pages)

        for page_index, page in enumerate(pdf.pages, start=1):
            lines = _page_lines(page)
            text = page.extract_text() or ""
            if text.strip():
                source = SourceLocator(format="pdf", page=page_index)
                blocks.append(
                    ParagraphBlock(
                        block_id=make_block_id(
                            document_key, source, "paragraph", text
                        ),
                        ordinal=ordinal,
                        parent_id=None,
                        section_path=(),
                        source=source,
                        text=text,
                    )
                )
                ordinal += 1

            for found in page.find_tables():
                grid = [[_cell(cell) for cell in row] for row in found.extract()]
                if not grid or not any(any(cell for cell in row) for row in grid):
                    continue
                bbox = tuple(float(value) for value in found.bbox)
                caption = _find_caption(
                    lines, bbox, _TABLE_CAPTION_RE, prefer_above=True
                )
                raw_tables.append(
                    RawTable(
                        page_no=page_index,
                        top=float(bbox[1]),
                        bottom=float(bbox[3]),
                        page_height=float(page.height),
                        caption=caption,
                        grid=grid,
                        bbox=bbox,
                    )
                )

            for image in page.images:
                figure_index += 1
                bbox = (
                    float(image["x0"]),
                    float(image["top"]),
                    float(image["x1"]),
                    float(image["bottom"]),
                )
                caption = _find_caption(
                    lines, bbox, _FIGURE_CAPTION_RE, prefer_above=False
                )
                figure_no = (
                    _FIGURE_CAPTION_RE.match(caption).group(0).replace(" ", "")
                    if caption
                    else f"图{figure_index}"
                )
                png = _image_png(page, bbox)
                if png is None:
                    warnings.append(f"PDF 第 {page_index} 页图片提取失败")
                    continue
                sha = hashlib.sha256(png).hexdigest()
                assets.append(
                    ParsedAsset(
                        figure_no=figure_no,
                        caption=caption,
                        relative_path=f"figures/pdf-{page_index}-{sha[:12]}.png",
                        content_type="image/png",
                        sha256=sha,
                        data=png,
                    )
                )
                source = SourceLocator(format="pdf", page=page_index, bbox=bbox)
                blocks.append(
                    FigureBlock(
                        block_id=make_block_id(
                            document_key, source, "figure", f"{caption}|{sha}"
                        ),
                        ordinal=ordinal,
                        parent_id=None,
                        section_path=(),
                        source=source,
                        caption=caption,
                        figure_no=figure_no,
                        meta={"sha256": sha, "content_type": "image/png"},
                    )
                )
                ordinal += 1

        for run in merge_raw_tables(raw_tables):
            block = _pdf_table_block(run, document_key, ordinal)
            if block is not None:
                blocks.append(block)
                ordinal += 1

        blocks.sort(
            key=lambda block: (
                block.source.page or 0,
                block.source.bbox[1] if block.source.bbox else 0,
                block.ordinal,
            )
        )
        blocks = [replace(block, ordinal=index) for index, block in enumerate(blocks)]

        if not blocks:
            text = _fallback_text(data)
            source = SourceLocator(format="pdf")
            blocks.append(
                ParagraphBlock(
                    block_id=make_block_id(document_key, source, "paragraph", text),
                    ordinal=0,
                    parent_id=None,
                    section_path=(),
                    source=source,
                    text=text,
                )
            )
        return ParsedDocument(
            blocks=blocks,
            assets=assets,
            warnings=warnings,
            metadata={"page_count": page_count},
        )
