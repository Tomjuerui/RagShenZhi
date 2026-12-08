import base64
from io import BytesIO

from app.parsers import (
    FigureBlock,
    HeadingBlock,
    ParagraphBlock,
    TableBlock,
    parse_document_with_assets,
    serialize,
)
from docx import Document as DocxDocument

_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
    "/x8AAusB9Y9Zl1sAAAAASUVORK5CYII="
)


def _docx_with_blocks() -> bytes:
    document = DocxDocument()
    document.add_heading("测试章节", level=1)
    document.add_paragraph("正文段落")
    document.add_paragraph("表1　测试表")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "列A"
    table.cell(0, 1).text = "列B"
    table.cell(1, 0).text = "值1"
    table.cell(1, 1).text = "值2"

    paragraph = document.add_paragraph()
    paragraph.add_run().add_picture(BytesIO(_PNG_1X1))
    document.add_paragraph("图1　测试图")
    document.add_paragraph("图后段落")

    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_docx_blocks_order_table_and_figure() -> None:
    parsed = parse_document_with_assets("a.docx", _docx_with_blocks())

    assert len(parsed.assets) == 1
    asset = parsed.assets[0]
    assert asset.figure_no == "图1"
    assert asset.caption == "图1　测试图"
    assert asset.content_type == "image/png"
    assert asset.relative_path.startswith("figures/")

    blocks = parsed.blocks
    headings = [b for b in blocks if isinstance(b, HeadingBlock)]
    tables = [b for b in blocks if isinstance(b, TableBlock)]
    figures = [b for b in blocks if isinstance(b, FigureBlock)]
    paragraphs = [b for b in blocks if isinstance(b, ParagraphBlock)]

    assert len(headings) == 1
    assert headings[0].text == "测试章节"
    assert headings[0].level == 1

    assert len(tables) == 1
    assert tables[0].caption == "表1　测试表"
    assert tables[0].table_no == "表1"
    assert tables[0].headers == ["列A", "列B"]
    assert tables[0].rows[0][0].value == "值1"

    assert len(figures) == 1
    assert figures[0].caption == "图1　测试图"
    assert figures[0].figure_no == "图1"

    assert any(block.text == "正文段落" for block in paragraphs)
    assert any(block.text == "图后段落" for block in paragraphs)

    ordered = [type(block).__name__ for block in blocks]
    assert ordered.index("HeadingBlock") < ordered.index("TableBlock")
    assert ordered.index("TableBlock") < ordered.index("FigureBlock")

    text = serialize(parsed)
    assert "# 测试章节" in text
    assert "表1#1｜列A=值1；列B=值2" in text
    assert "图1　测试图" in text
    assert "[图片]" in text


def test_key_value_table_is_not_treated_as_header() -> None:
    document = DocxDocument()
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "文档编号"
    table.cell(0, 1).text = "QX-KB-2026-001"
    table.cell(1, 0).text = "版本"
    table.cell(1, 1).text = "V3.2"
    buffer = BytesIO()
    document.save(buffer)

    parsed = parse_document_with_assets("a.docx", buffer.getvalue())
    text = serialize(parsed)

    assert "文档编号=QX-KB-2026-001" in text
    assert "版本=V3.2" in text
    assert "列：" not in text
