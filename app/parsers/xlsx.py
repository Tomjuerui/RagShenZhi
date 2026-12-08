import hashlib
import re
import zipfile
from io import BytesIO

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from app.parsers.base import (
    Cell,
    DocumentParseError,
    FigureBlock,
    HeadingBlock,
    ParseContext,
    ParsedAsset,
    ParsedDocument,
    SourceLocator,
    TableBlock,
    make_block_id,
)

_REF_RE = re.compile(
    r"^(?:'([^']+)'|([^!]+))!\$?([A-Z]+)\$?(\d+):\$?([A-Z]+)\$?(\d+)$"
)


def _cell_value(cell) -> str:
    value = cell.value
    if value is None:
        return ""
    return str(value).replace("\r", " ").replace("\n", " ").strip()


def _merged_values(worksheet) -> dict[tuple[int, int], str]:
    merged: dict[tuple[int, int], str] = {}
    for cell_range in worksheet.merged_cells.ranges:
        value = _cell_value(worksheet.cell(cell_range.min_row, cell_range.min_col))
        for row in range(cell_range.min_row, cell_range.max_row + 1):
            for col in range(cell_range.min_col, cell_range.max_col + 1):
                merged[(row, col)] = value
    return merged


def _build_grid(formula_ws, value_ws, max_row: int, max_col: int) -> list[list[Cell]]:
    merged = _merged_values(value_ws)
    grid: list[list[Cell]] = []
    for row in range(1, max_row + 1):
        cells: list[Cell] = []
        for col in range(1, max_col + 1):
            raw = formula_ws.cell(row, col).value
            cached = value_ws.cell(row, col).value
            if isinstance(raw, str) and raw.startswith("="):
                cells.append(
                    Cell(
                        value="" if cached is None else str(cached),
                        raw=raw,
                        formula=True,
                    )
                )
            else:
                value = merged.get((row, col), _cell_value(formula_ws.cell(row, col)))
                cells.append(Cell(value=value))
        grid.append(cells)
    return grid


def _split_regions(grid: list[list[Cell]]) -> list[tuple[int, int, int, int]]:
    if not grid:
        return []
    nonempty_rows = [
        index
        for index, row in enumerate(grid)
        if any(cell.value.strip() or cell.formula for cell in row)
    ]
    if not nonempty_rows:
        return []
    regions: list[tuple[int, int, int, int]] = []
    row_start = nonempty_rows[0]
    previous = row_start
    for row_index in nonempty_rows[1:] + [None]:
        if row_index is not None and row_index == previous + 1:
            previous = row_index
            continue
        row_end = previous
        width = len(grid[0])
        nonempty_cols = [
            col
            for col in range(width)
            if any(
                grid[row][col].value.strip() or grid[row][col].formula
                for row in range(row_start, row_end + 1)
            )
        ]
        col_start = nonempty_cols[0]
        col_previous = col_start
        for col_index in nonempty_cols[1:] + [None]:
            if col_index is not None and col_index == col_previous + 1:
                col_previous = col_index
                continue
            regions.append((row_start, col_start, row_end, col_previous))
            if col_index is not None:
                col_start = col_index
                col_previous = col_index
        if row_index is not None:
            row_start = row_index
            previous = row_index
    return regions


def _range_text(row_start: int, col_start: int, row_end: int, col_end: int) -> str:
    return (
        f"{get_column_letter(col_start + 1)}{row_start + 1}:"
        f"{get_column_letter(col_end + 1)}{row_end + 1}"
    )


def _region_table(
    grid: list[list[Cell]],
    region: tuple[int, int, int, int],
    sheet_title: str,
    sheet_index: int,
    ordinal: int,
    parent_id: str,
    document_key: str,
    merged_ranges: list[str],
) -> TableBlock:
    row_start, col_start, row_end, col_end = region
    rows = [
        grid[row][col_start : col_end + 1]
        for row in range(row_start, row_end + 1)
    ]
    headers = [cell.value for cell in rows[0]]
    data_rows = rows[1:]
    range_text = _range_text(row_start, col_start, row_end, col_end)
    source = SourceLocator(
        format="xlsx", sheet=sheet_title, cell_range=range_text
    )
    content = "\n".join(
        ["\t".join(headers)]
        + ["\t".join(cell.value for cell in row) for row in data_rows]
    )
    formula_cells = sum(
        1 for row in rows for cell in row if cell.formula
    )
    return TableBlock(
        block_id=make_block_id(document_key, source, "table", content),
        ordinal=ordinal,
        parent_id=parent_id,
        section_path=(sheet_title,),
        source=source,
        caption=f"{sheet_title}·表{sheet_index}",
        headers=headers,
        rows=data_rows,
        table_no=None,
        meta={
            "sheet_name": sheet_title,
            "cell_range": range_text,
            "row_count": len(data_rows),
            "column_count": len(headers),
            "formula_cells": formula_cells,
            "merged_ranges": merged_ranges,
        },
    )


def _text(value) -> str:
    if value is None:
        return ""
    return str(value).replace("\n", " ").strip()


def _resolve_chart_ref(value_ws, ref: str) -> list[str]:
    match = _REF_RE.match(ref)
    if not match:
        return []
    sheet_name = match.group(1) or match.group(2)
    if sheet_name != value_ws.title:
        return []
    start_col = ord(match.group(3)[0]) - ord("A") + 1
    start_row = int(match.group(4))
    end_col = ord(match.group(5)[0]) - ord("A") + 1
    end_row = int(match.group(6))
    values: list[str] = []
    for row in range(start_row, min(end_row, start_row + 200) + 1):
        for col in range(start_col, min(end_col, start_col + 20) + 1):
            values.append(_cell_value(value_ws.cell(row, col)))
    return values


def _chart_card(chart, value_ws, sheet_title: str) -> dict:
    title = _text(chart.title) or f"{sheet_title}·图表"
    rows: list[str] = []
    for index, series in enumerate(getattr(chart, "series", []), start=1):
        series_title = _text(getattr(series, "tx", None)) or f"系列{index}"
        categories: list[str] = []
        values: list[str] = []
        cat = getattr(series, "cat", None)
        val = getattr(series, "val", None)
        if cat is not None:
            ref = getattr(getattr(cat, "strRef", None), "f", None) or getattr(
                getattr(cat, "numRef", None), "f", None
            )
            if ref:
                categories = _resolve_chart_ref(value_ws, ref)
        if val is not None:
            ref = getattr(getattr(val, "numRef", None), "f", None) or getattr(
                getattr(val, "strRef", None), "f", None
            )
            if ref:
                values = _resolve_chart_ref(value_ws, ref)
        for pos, value in enumerate(values):
            category = categories[pos] if pos < len(categories) else str(pos + 1)
            rows.append(f"{series_title}｜{category}：{value}")
    return {
        "figure_type": "chart",
        "title": title,
        "data_rows": rows,
        "relation_rows": [],
        "uncertain": [],
    }


class XlsxParser:
    suffixes = frozenset({".xlsx"})
    capabilities = frozenset({"text", "tables", "images", "charts"})

    def sniff(self, data: bytes) -> bool:
        if not data.startswith(b"PK\x03\x04"):
            return False
        try:
            with zipfile.ZipFile(BytesIO(data)) as archive:
                return "xl/workbook.xml" in archive.namelist()
        except zipfile.BadZipFile:
            return False

    def parse(self, data: bytes, ctx: ParseContext) -> ParsedDocument:
        if not data.startswith(b"PK\x03\x04"):
            raise DocumentParseError("不是有效的 XLSX 文件")
        try:
            formula_wb = load_workbook(BytesIO(data), data_only=False)
            value_wb = load_workbook(BytesIO(data), data_only=True)
        except Exception as exc:
            raise DocumentParseError("XLSX 解析失败") from exc

        document_key = hashlib.sha256(data).hexdigest()
        blocks: list = []
        assets: list[ParsedAsset] = []
        warnings: list[str] = []
        ordinal = 0

        for sheet_index, worksheet in enumerate(formula_wb.worksheets, start=1):
            value_ws = value_wb[worksheet.title]
            source = SourceLocator(format="xlsx", sheet=worksheet.title)
            sheet_block_id = make_block_id(
                document_key, source, "sheet", worksheet.title
            )
            blocks.append(
                HeadingBlock(
                    block_id=sheet_block_id,
                    ordinal=ordinal,
                    parent_id=None,
                    section_path=(worksheet.title,),
                    source=source,
                    text=worksheet.title,
                    level=1,
                    role="sheet",
                    meta={
                        "sheet_index": sheet_index,
                        "hidden": worksheet.sheet_state != "visible",
                    },
                )
            )
            ordinal += 1

            max_row = min(worksheet.max_row or 0, 5000)
            max_col = min(worksheet.max_column or 0, 100)
            if worksheet.max_row and worksheet.max_row > max_row:
                warnings.append(f"{worksheet.title}: 行数截断到 {max_row}")
            if worksheet.max_column and worksheet.max_column > max_col:
                warnings.append(f"{worksheet.title}: 列数截断到 {max_col}")

            grid = _build_grid(worksheet, value_ws, max_row, max_col)
            merged_ranges = [str(item) for item in worksheet.merged_cells.ranges]
            regions = _split_regions(grid)
            for table_index, region in enumerate(regions, start=1):
                blocks.append(
                    _region_table(
                        grid,
                        region,
                        worksheet.title,
                        table_index,
                        ordinal,
                        sheet_block_id,
                        document_key,
                        merged_ranges,
                    )
                )
                ordinal += 1

            for image_index, image in enumerate(getattr(worksheet, "_images", []), start=1):
                try:
                    content = image._data()
                except Exception:
                    warnings.append(f"{worksheet.title}: 图片 {image_index} 提取失败")
                    continue
                sha = hashlib.sha256(content).hexdigest()
                fmt = (getattr(image, "format", None) or "png").lower()
                content_type = f"image/{'jpeg' if fmt in {'jpg', 'jpeg'} else fmt}"
                relative = f"figures/xlsx-{sheet_index}-{sha[:12]}.{fmt}"
                assets.append(
                    ParsedAsset(
                        figure_no=f"{worksheet.title}-图{image_index}",
                        caption=f"{worksheet.title}·图片{image_index}",
                        relative_path=relative,
                        content_type=content_type,
                        sha256=sha,
                        data=content,
                    )
                )
                blocks.append(
                    FigureBlock(
                        block_id=make_block_id(
                            document_key,
                            SourceLocator(format="xlsx", sheet=worksheet.title),
                            "figure",
                            sha,
                        ),
                        ordinal=ordinal,
                        parent_id=sheet_block_id,
                        section_path=(worksheet.title,),
                        source=SourceLocator(format="xlsx", sheet=worksheet.title),
                        caption=f"{worksheet.title}·图片{image_index}",
                        figure_no=f"{worksheet.title}-图{image_index}",
                        meta={"sha256": sha, "content_type": content_type},
                    )
                )
                ordinal += 1

            for chart_index, chart in enumerate(
                getattr(worksheet, "_charts", []), start=1
            ):
                card = _chart_card(chart, value_ws, worksheet.title)
                blocks.append(
                    FigureBlock(
                        block_id=make_block_id(
                            document_key,
                            SourceLocator(format="xlsx", sheet=worksheet.title),
                            "chart",
                            f"{card['title']}|{chart_index}",
                        ),
                        ordinal=ordinal,
                        parent_id=sheet_block_id,
                        section_path=(worksheet.title,),
                        source=SourceLocator(format="xlsx", sheet=worksheet.title),
                        caption=card["title"],
                        figure_no=f"{worksheet.title}-图表{chart_index}",
                        figure_type="chart",
                        card=card,
                        meta={"chart_index": chart_index},
                    )
                )
                ordinal += 1

        if not blocks:
            raise DocumentParseError("未提取到文本")
        return ParsedDocument(
            blocks=blocks,
            assets=assets,
            warnings=warnings,
            metadata={"sheet_count": len(formula_wb.worksheets)},
        )
