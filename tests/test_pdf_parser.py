from app.parsers import parse_document_with_assets
from app.parsers.pdf import RawTable, TableRun, _pdf_table_block, merge_raw_tables
from tests.helpers import minimal_pdf


def test_pdf_parser_extracts_text_page() -> None:
    parsed = parse_document_with_assets("a.pdf", minimal_pdf("Hello PDF"))

    assert len(parsed.blocks) == 1
    assert "Hello PDF" in parsed.blocks[0].text
    assert parsed.metadata["page_count"] == 1


def test_merge_cross_page_table_removes_repeated_header() -> None:
    first = RawTable(
        page_no=1,
        top=100,
        bottom=760,
        page_height=800,
        caption="表1　测试表",
        grid=[["列A", "列B"], ["a1", "b1"], ["a2", "b2"]],
        bbox=(0, 100, 500, 760),
    )
    second = RawTable(
        page_no=2,
        top=20,
        bottom=300,
        page_height=800,
        caption="",
        grid=[["列A", "列B"], ["a3", "b3"]],
        bbox=(0, 20, 500, 300),
    )

    runs = merge_raw_tables([first, second])

    assert len(runs) == 1
    run = runs[0]
    assert run.page_start == 1
    assert run.page_end == 2
    assert run.metadata["cross_page"] is True
    assert run.metadata["removed_repeated_headers"] == 1
    assert run.grid == [
        ["列A", "列B"],
        ["a1", "b1"],
        ["a2", "b2"],
        ["a3", "b3"],
    ]


def test_non_contiguous_tables_are_not_merged() -> None:
    first = RawTable(
        page_no=1,
        top=100,
        bottom=760,
        page_height=800,
        caption="",
        grid=[["列A", "列B"], ["a1", "b1"]],
    )
    second = RawTable(
        page_no=3,
        top=20,
        bottom=300,
        page_height=800,
        caption="",
        grid=[["列A", "列B"], ["a3", "b3"]],
    )

    assert len(merge_raw_tables([first, second])) == 2


def test_pdf_table_block_has_caption_rows_and_metadata() -> None:
    run = TableRun(
        page_start=2,
        page_end=3,
        caption="表8　测试表",
        grid=[["列A", "列B"], ["a1", "b1"], ["a2", "b2"]],
        bbox=(10, 20, 500, 700),
        metadata={"cross_page": True, "removed_repeated_headers": 1},
    )

    block = _pdf_table_block(run, "doc-key", 0)

    assert block is not None
    assert block.caption == "表8　测试表"
    assert block.table_no == "表8"
    assert block.headers == ["列A", "列B"]
    assert block.rows[0][0].value == "a1"
    assert block.meta["cross_page"] is True
    assert block.meta["page_start"] == 2
    assert block.meta["page_end"] == 3
