from app.parsers import Cell, ParsedDocument, SourceLocator, TableBlock, serialize
from app.services.table_assets import prepare_large_table_assets
from app.storage.local import LocalAssetStorage


def _table(rows: int) -> TableBlock:
    return TableBlock(
        block_id="b1",
        ordinal=0,
        parent_id=None,
        section_path=("Sheet",),
        source=SourceLocator(format="xlsx", sheet="Sheet", cell_range="A1:B600"),
        caption="大表",
        headers=["列A", "列B"],
        rows=[[Cell(f"a{index}"), Cell(str(index))] for index in range(1, rows + 1)],
        table_no=None,
        meta={"row_count": rows},
    )


def test_large_table_is_summarized_and_stored(tmp_path) -> None:
    parsed = ParsedDocument(blocks=[_table(600)])
    storage = LocalAssetStorage(tmp_path)

    prepared, assets = prepare_large_table_assets(parsed, storage)

    assert len(assets) == 1
    assert prepared.blocks[0].meta["large_table"] is True
    assert (tmp_path / assets[0].storage_key).exists()
    assert assets[0].row_count == 600
    assert assets[0].summary["row_count"] == 600

    text = serialize(prepared)
    assert "总行数=600" in text
    assert "a1" in text
    assert "a600" in text
    assert "a300" not in text


def test_small_table_is_not_marked(tmp_path) -> None:
    parsed = ParsedDocument(blocks=[_table(10)])
    prepared, assets = prepare_large_table_assets(parsed, LocalAssetStorage(tmp_path))

    assert assets == []
    assert not prepared.blocks[0].meta.get("large_table")
