from app.parsers.base import (
    FigureBlock,
    HeadingBlock,
    ListBlock,
    ParagraphBlock,
    ParsedDocument,
    TableBlock,
)


def _escape(value: str) -> str:
    return (
        value.replace("\u3000", "")
        .replace("=", "：")
        .replace("；", "，")
        .strip()
    )


def _cell_text(cell) -> str:
    value = _escape(cell.value)
    if cell.formula and cell.raw:
        formula = _escape(cell.raw.lstrip("="))
        return f"{value}（公式：{formula}）" if value else f"公式：{formula}"
    return value


def _row_lines(block: TableBlock, headers: list[str], rows, start: int = 1) -> list[str]:
    lines: list[str] = []
    for offset, row in enumerate(rows):
        row_index = start + offset
        pairs = []
        for header, cell in zip(headers, row, strict=False):
            text = _cell_text(cell)
            if text:
                pairs.append(f"{header}={text}")
        if not pairs:
            continue
        prefix = f"{block.table_no}#{row_index}" if block.table_no else f"第{row_index}行"
        lines.append(prefix + "｜" + "；".join(pairs))
    return lines


def table_to_row_cards(block: TableBlock) -> str:
    lines: list[str] = []
    if block.caption:
        lines.append(block.caption)

    if block.meta.get("layout") == "key_value":
        for row in block.rows:
            if len(row) >= 2 and row[0].value.strip() and row[1].value.strip():
                lines.append(f"{_escape(row[0].value)}={_cell_text(row[1])}")
        return "\n".join(lines)

    headers = [header.strip() for header in block.headers]
    width = max(len(headers), max((len(row) for row in block.rows), default=0))
    if width:
        headers = (headers + [""] * width)[:width]
        headers = [header or f"列{index + 1}" for index, header in enumerate(headers)]
        lines.append("列：" + "、".join(headers))

    if block.meta.get("large_table"):
        sample = max(1, int(block.meta.get("sample_rows", 5)))
        lines.append(
            f"总行数={len(block.rows)}；列数={len(headers)}；"
            "完整表已保存为表资产"
        )
        lines.extend(_row_lines(block, headers, block.rows[:sample], start=1))
        tail_start = max(sample + 1, len(block.rows) - sample + 1)
        if tail_start <= len(block.rows):
            lines.extend(
                _row_lines(
                    block,
                    headers,
                    block.rows[tail_start - 1 :],
                    start=tail_start,
                )
            )
        return "\n".join(lines)

    lines.extend(_row_lines(block, headers, block.rows, start=1))
    return "\n".join(lines)


def figure_to_block(block: FigureBlock) -> str:
    lines = [block.caption or block.figure_no or "图片", "[图片]"]
    if block.card:
        for row in block.card.get("data_rows", []):
            lines.append(f"{block.figure_no}｜{row}")
        for row in block.card.get("relation_rows", []):
            lines.append(f"{block.figure_no}｜{row}")
    return "\n".join(lines)


def serialize(parsed: ParsedDocument) -> str:
    parts: list[str] = []
    for block in parsed.blocks:
        if block.meta.get("is_toc"):
            continue
        if isinstance(block, HeadingBlock):
            parts.append(f"{'#' * max(1, block.level)} {block.text}".strip())
        elif isinstance(block, ParagraphBlock):
            parts.append(block.text)
        elif isinstance(block, ListBlock):
            items = [
                f"{index + 1}. {item}" if block.ordered else f"- {item}"
                for index, item in enumerate(block.items)
            ]
            parts.append("\n".join(items))
        elif isinstance(block, TableBlock):
            parts.append(table_to_row_cards(block))
        elif isinstance(block, FigureBlock):
            parts.append(figure_to_block(block))
    return "\n\n".join(part.strip() for part in parts if part.strip())
