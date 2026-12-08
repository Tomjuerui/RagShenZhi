from io import BytesIO

from openpyxl import Workbook

from app.parsers import (
    FigureBlock,
    HeadingBlock,
    TableBlock,
    parse_document_with_assets,
    serialize,
)


def _workbook_bytes() -> bytes:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "产能"
    sheet.append(["产线", "设计产能", "有效产能"])
    sheet.append(["L1", 6.0, 4.7])
    sheet.append([])
    sheet.append(["客户", "占比"])
    sheet.append(["江岭汽车", "38.2%"])

    formula = workbook.create_sheet("公式")
    formula.append(["数值"])
    formula.append([2])
    formula.append([3])
    formula.append(["=SUM(A2:A3)"])

    buffer = BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def test_xlsx_parser_multiple_sheets_and_tables() -> None:
    parsed = parse_document_with_assets("a.xlsx", _workbook_bytes())

    headings = [block for block in parsed.blocks if isinstance(block, HeadingBlock)]
    tables = [block for block in parsed.blocks if isinstance(block, TableBlock)]

    assert [heading.text for heading in headings] == ["产能", "公式"]
    assert headings[0].role == "sheet"
    assert len(tables) == 3
    assert tables[0].headers == ["产线", "设计产能", "有效产能"]
    assert tables[0].rows[0][0].value == "L1"
    assert tables[1].headers == ["客户", "占比"]

    text = serialize(parsed)
    assert "# 产能" in text
    assert "L1" in text
    assert "江岭汽车" in text


def test_xlsx_formula_keeps_raw_expression() -> None:
    parsed = parse_document_with_assets("a.xlsx", _workbook_bytes())

    text = serialize(parsed)
    assert "公式：SUM(A2:A3)" in text
    formula_table = next(
        table
        for table in parsed.blocks
        if isinstance(table, TableBlock) and table.caption == "公式·表1"
    )
    assert formula_table.meta["formula_cells"] == 1


def test_xlsx_parser_does_not_return_figures_without_images() -> None:
    parsed = parse_document_with_assets("a.xlsx", _workbook_bytes())
    assert not [block for block in parsed.blocks if isinstance(block, FigureBlock)]


def test_xlsx_merged_cells_are_filled() -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "合并"
    sheet.merge_cells("A1:B1")
    sheet["A1"] = "合并表头"
    sheet["A2"] = "左"
    sheet["B2"] = "右"
    buffer = BytesIO()
    workbook.save(buffer)

    parsed = parse_document_with_assets("merged.xlsx", buffer.getvalue())
    table = next(
        block for block in parsed.blocks if isinstance(block, TableBlock)
    )

    assert table.headers == ["合并表头", "合并表头"]
    assert table.rows[0][0].value == "左"
    assert table.rows[0][1].value == "右"
    assert table.meta["merged_ranges"] == ["A1:B1"]
