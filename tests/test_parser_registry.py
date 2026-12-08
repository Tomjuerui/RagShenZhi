import pytest

from app.parsers import (
    Cell,
    DocumentParseError,
    FigureBlock,
    HeadingBlock,
    ListBlock,
    ParagraphBlock,
    ParsedDocument,
    SourceLocator,
    TableBlock,
    make_block_id,
    parse_document_with_assets,
    serialize,
)
from tests.helpers import minimal_pdf


def _source() -> SourceLocator:
    return SourceLocator(format="docx", block_index=0)


def test_registry_selects_by_suffix() -> None:
    parsed = parse_document_with_assets("a.txt", b"hello")
    assert len(parsed.blocks) == 1
    assert isinstance(parsed.blocks[0], ParagraphBlock)
    assert parsed.blocks[0].text == "hello"


def test_registry_magic_fallback_for_unknown_suffix() -> None:
    parsed = parse_document_with_assets("a.bin", minimal_pdf("Hello PDF"))
    assert len(parsed.blocks) == 1
    assert isinstance(parsed.blocks[0], ParagraphBlock)
    assert "Hello PDF" in parsed.blocks[0].text


def test_unknown_suffix_is_rejected() -> None:
    with pytest.raises(DocumentParseError):
        parse_document_with_assets("a.exe", b"data")


def test_block_id_is_stable_for_same_content_and_source() -> None:
    source = _source()
    first = make_block_id("doc", source, "paragraph", "hello")
    second = make_block_id("doc", source, "paragraph", "hello")
    changed = make_block_id("doc", source, "paragraph", "hello!")

    assert first == second
    assert first != changed


def test_serialize_heading_list_table_and_figure() -> None:
    source = _source()
    parsed = ParsedDocument(
        blocks=[
            HeadingBlock(
                block_id="b1",
                ordinal=0,
                parent_id=None,
                section_path=("标题",),
                source=source,
                text="标题",
                level=2,
            ),
            ListBlock(
                block_id="b2",
                ordinal=1,
                parent_id="b1",
                section_path=("标题",),
                source=source,
                items=["第一项", "第二项"],
                ordered=False,
            ),
            TableBlock(
                block_id="b3",
                ordinal=2,
                parent_id="b1",
                section_path=("标题",),
                source=source,
                caption="表1　测试表",
                headers=["列A", "列B"],
                rows=[[Cell("值1"), Cell("值2")]],
                table_no="表1",
            ),
            FigureBlock(
                block_id="b4",
                ordinal=3,
                parent_id="b1",
                section_path=("标题",),
                source=source,
                caption="图1　测试图",
            ),
        ]
    )

    text = serialize(parsed)

    assert "## 标题" in text
    assert "- 第一项" in text
    assert "表1#1｜列A=值1；列B=值2" in text
    assert "图1　测试图" in text
    assert "[图片]" in text
