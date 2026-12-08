import hashlib
import re
from io import BytesIO
from pathlib import Path

from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.parsers.base import (
    Cell,
    DocumentParseError,
    FigureBlock,
    HeadingBlock,
    ListBlock,
    ParagraphBlock,
    ParseContext,
    ParsedAsset,
    ParsedDocument,
    SourceLocator,
    TableBlock,
    make_block_id,
)
from docx import Document as DocxDocument

_TABLE_CAPTION_RE = re.compile(r"^表\s*[0-9A-Za-z]+")
_FIGURE_CAPTION_RE = re.compile(r"^图\s*[0-9A-Za-z]+")
_HEADING_RE = re.compile(r"^(?:Heading|标题)\s*([1-6])$", re.IGNORECASE)


def _iter_body_items(document):
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, document)
        elif child.tag == qn("w:tbl"):
            yield Table(child, document)


def _cell_text(cell) -> str:
    return cell.text.replace("\r", " ").replace("\n", " ").strip()


def _table_grid(table: Table) -> list[list[str]]:
    grid: list[list[str]] = []
    for row in table.rows:
        cells: list[str] = []
        previous_tc = None
        for cell in row.cells:
            if cell._tc is previous_tc:
                continue
            previous_tc = cell._tc
            cells.append(_cell_text(cell))
        grid.append(cells)
    return grid


def _is_key_value_grid(grid: list[list[str]]) -> bool:
    if len(grid) < 2:
        return False
    if any(len(row) != 2 or not row[0].strip() or not row[1].strip() for row in grid):
        return False
    first_value = grid[0][1].strip()
    # 两列表的第一行第二格像“值”（编码/日期/数字），不像列名
    return bool(re.search(r"[0-9]", first_value)) and bool(
        re.search(r"[\d\-/:]", first_value)
    )


def _extract_table(
    table: Table,
    caption: str,
    document_key: str,
    ordinal: int,
    block_index: int,
    section_path: tuple[str, ...],
    parent_id: str | None,
    caption_block_id: str | None,
) -> TableBlock:
    grid = _table_grid(table)
    key_value = _is_key_value_grid(grid)
    if key_value:
        headers: list[str] = []
        rows: list[list[Cell]] = [
            [Cell(value=value) for value in row] for row in grid
        ]
        header_index = None
    else:
        header_index = next(
            (index for index, row in enumerate(grid) if any(cell.strip() for cell in row)),
            None,
        )
        if header_index is None:
            headers: list[str] = []
            rows: list[list[Cell]] = []
        else:
            headers = [cell.strip() for cell in grid[header_index]]
            width = max(
                len(headers),
                max((len(row) for row in grid[header_index + 1 :]), default=0),
            )
            headers = (headers + [""] * width)[:width]
            headers = [
                header or f"列{index + 1}" for index, header in enumerate(headers)
            ]
            rows = [
                [Cell(value=value) for value in (row + [""] * width)[:width]]
                for row in grid[header_index + 1 :]
                if any(cell.strip() for cell in row)
            ]

    table_no = None
    if caption:
        match = _TABLE_CAPTION_RE.match(caption)
        if match:
            table_no = match.group(0).replace(" ", "")

    source = SourceLocator(format="docx", block_index=block_index)
    content = "\n".join(
        ["\t".join([caption, *headers])]
        + ["\t".join(cell.value for cell in row) for row in rows]
    )
    block_id = make_block_id(document_key, source, "table", content)
    return TableBlock(
        block_id=block_id,
        ordinal=ordinal,
        parent_id=parent_id,
        section_path=section_path,
        source=source,
        caption=caption,
        headers=headers,
        rows=rows,
        table_no=table_no,
        meta={
            "caption_block_id": caption_block_id,
            "row_count": len(rows),
            "column_count": len(headers),
            "layout": "key_value" if key_value else "table",
        },
    )


def _iter_blips(paragraph: Paragraph):
    for blip in paragraph._p.iter(qn("a:blip")):
        rid = blip.get(qn("r:embed")) or blip.get(qn("r:link"))
        if rid:
            yield rid


def _figure_assets(
    paragraph: Paragraph,
    document,
    figure_no: str,
    caption: str,
) -> tuple[list[ParsedAsset], list[str]]:
    assets: list[ParsedAsset] = []
    warnings: list[str] = []
    for rid in _iter_blips(paragraph):
        part = document.part.related_parts.get(rid)
        if part is None or not hasattr(part, "blob"):
            warnings.append(f"图片关系无法解析：{rid}")
            continue
        blob = part.blob
        sha = hashlib.sha256(blob).hexdigest()
        suffix = Path(str(part.partname)).suffix.lower() or ".bin"
        assets.append(
            ParsedAsset(
                figure_no=figure_no,
                caption=caption,
                relative_path=f"figures/{sha[:12]}{suffix}",
                content_type=part.content_type,
                sha256=sha,
                data=blob,
            )
        )
    return assets, warnings


def _style_name(paragraph: Paragraph) -> str:
    return paragraph.style.name if paragraph.style is not None else ""


def _heading_level(paragraph: Paragraph) -> int | None:
    match = _HEADING_RE.match(_style_name(paragraph).strip())
    return int(match.group(1)) if match else None


def _is_toc(paragraph: Paragraph) -> bool:
    style = _style_name(paragraph).strip().lower()
    return style.startswith("toc") or style.startswith("目录")


def _is_list_item(paragraph: Paragraph) -> bool:
    ppr = paragraph._p.pPr
    return ppr is not None and ppr.numPr is not None


def _is_table_caption(text: str) -> bool:
    return len(text) <= 120 and bool(_TABLE_CAPTION_RE.match(text))


def _is_figure_caption(text: str) -> bool:
    return len(text) <= 120 and bool(_FIGURE_CAPTION_RE.match(text))


class DocxParser:
    suffixes = frozenset({".docx"})
    capabilities = frozenset({"text", "tables", "images"})

    def sniff(self, data: bytes) -> bool:
        return data.startswith(b"PK\x03\x04")

    def parse(self, data: bytes, ctx: ParseContext) -> ParsedDocument:
        if not data.startswith(b"PK\x03\x04"):
            raise DocumentParseError("不是有效的 DOCX 文件")
        try:
            document = DocxDocument(BytesIO(data))
        except Exception as exc:
            raise DocumentParseError("DOCX 解析失败") from exc

        document_key = hashlib.sha256(data).hexdigest()
        items = list(_iter_body_items(document))
        blocks: list = []
        assets: list[ParsedAsset] = []
        warnings: list[str] = []
        consumed: set[int] = set()
        heading_stack: list[tuple[int, str, str]] = []
        pending_list: list[tuple[int, str]] = []
        pending_ordered = False
        ordinal = 0
        figure_index = 0

        def current_section() -> tuple[str, ...]:
            return tuple(text for _, _, text in heading_stack)

        def current_parent() -> str | None:
            return heading_stack[-1][1] if heading_stack else None

        def flush_list() -> None:
            nonlocal pending_list, pending_ordered, ordinal
            if not pending_list:
                return
            source = SourceLocator(format="docx", block_index=pending_list[0][0])
            items_text = [text for _, text in pending_list]
            blocks.append(
                ListBlock(
                    block_id=make_block_id(
                        document_key, source, "list", "\n".join(items_text)
                    ),
                    ordinal=ordinal,
                    parent_id=current_parent(),
                    section_path=current_section(),
                    source=source,
                    items=items_text,
                    ordered=pending_ordered,
                    meta={},
                )
            )
            ordinal += 1
            pending_list = []
            pending_ordered = False

        for index, item in enumerate(items):
            if index in consumed:
                continue

            if isinstance(item, Paragraph):
                text = item.text.strip()
                if _is_list_item(item):
                    if text:
                        if not pending_list:
                            pending_ordered = "number" in _style_name(item).lower()
                        pending_list.append((index, text))
                    continue

                flush_list()

                blips = list(_iter_blips(item))
                if blips:
                    figure_index += 1
                    caption = ""
                    if (
                        index + 1 < len(items)
                        and isinstance(items[index + 1], Paragraph)
                    ):
                        next_text = items[index + 1].text.strip()
                        if _is_figure_caption(next_text):
                            caption = next_text
                            consumed.add(index + 1)
                    figure_no = (
                        _FIGURE_CAPTION_RE.match(caption).group(0).replace(" ", "")
                        if caption
                        else f"图{figure_index}"
                    )
                    figure_assets, figure_warnings = _figure_assets(
                        item, document, figure_no, caption
                    )
                    warnings.extend(figure_warnings)
                    assets.extend(figure_assets)
                    if not figure_assets:
                        continue
                    asset = figure_assets[0]
                    source = SourceLocator(format="docx", block_index=index)
                    blocks.append(
                        FigureBlock(
                            block_id=make_block_id(
                                document_key,
                                source,
                                "figure",
                                f"{caption}|{asset.sha256}",
                            ),
                            ordinal=ordinal,
                            parent_id=current_parent(),
                            section_path=current_section(),
                            source=source,
                            caption=caption,
                            figure_no=figure_no,
                            meta={
                                "sha256": asset.sha256,
                                "content_type": asset.content_type,
                            },
                        )
                    )
                    ordinal += 1
                    continue

                if _is_toc(item):
                    if text:
                        source = SourceLocator(format="docx", block_index=index)
                        blocks.append(
                            ParagraphBlock(
                                block_id=make_block_id(
                                    document_key, source, "paragraph", text
                                ),
                                ordinal=ordinal,
                                parent_id=current_parent(),
                                section_path=current_section(),
                                source=source,
                                text=text,
                                meta={"is_toc": True},
                            )
                        )
                        ordinal += 1
                    continue

                level = _heading_level(item)
                if level is not None and text:
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    parent = current_parent()
                    source = SourceLocator(format="docx", block_index=index)
                    block_id = make_block_id(
                        document_key, source, "heading", text
                    )
                    heading_stack.append((level, block_id, text))
                    blocks.append(
                        HeadingBlock(
                            block_id=block_id,
                            ordinal=ordinal,
                            parent_id=parent,
                            section_path=current_section(),
                            source=source,
                            text=text,
                            level=level,
                        )
                    )
                    ordinal += 1
                    continue

                if text:
                    source = SourceLocator(format="docx", block_index=index)
                    blocks.append(
                        ParagraphBlock(
                            block_id=make_block_id(
                                document_key, source, "paragraph", text
                            ),
                            ordinal=ordinal,
                            parent_id=current_parent(),
                            section_path=current_section(),
                            source=source,
                            text=text,
                        )
                    )
                    ordinal += 1
                continue

            # Table
            flush_list()
            caption = ""
            caption_block_id = None
            if (
                blocks
                and isinstance(blocks[-1], ParagraphBlock)
                and _is_table_caption(blocks[-1].text)
            ):
                caption_block = blocks.pop()
                caption = caption_block.text
                caption_block_id = caption_block.block_id

            blocks.append(
                _extract_table(
                    item,
                    caption,
                    document_key,
                    ordinal,
                    index,
                    current_section(),
                    current_parent(),
                    caption_block_id,
                )
            )
            ordinal += 1

        flush_list()

        if not blocks:
            raise DocumentParseError("未提取到文本")
        return ParsedDocument(
            blocks=blocks,
            assets=assets,
            warnings=warnings,
            metadata={"format": "docx"},
        )
