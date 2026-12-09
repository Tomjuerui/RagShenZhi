from app.services.pipeline import ChunkMetaBuilder


def test_chunk_meta_builder_extracts_table_and_section() -> None:
    builder = ChunkMetaBuilder("doc-sha")
    meta = builder.build(
        "# 4 生产基地\n\n## 4.6 产能\n\n表8#1｜产线=L1；良率=96.2%\n表8#2｜产线=L2；良率=97.1%",
        3,
    )

    assert meta["kind"] == "table"
    assert meta["table_no"] == "表8"
    assert meta["row_start"] == 1
    assert meta["row_end"] == 2
    assert meta["section_path"] == ["4 生产基地", "4.6 产能"]
    assert meta["ordinal"] == 3
    assert meta["uid"].startswith("c_")


def test_chunk_meta_builder_prefers_dominant_table() -> None:
    builder = ChunkMetaBuilder("doc-sha")
    meta = builder.build(
        "表3#10｜供应商=甲\n表3#11｜供应商=乙\n"
        "表4#1｜设备=涂布机\n表4#2｜设备=卷绕机\n表4#3｜设备=叠片机\n"
        "总行数=600；列数=6；完整表已保存为表资产",
        0,
    )

    assert meta["table_no"] == "表4"
    assert meta["row_start"] == 1
    assert meta["row_end"] == 600


def test_chunk_meta_builder_extracts_figure() -> None:
    builder = ChunkMetaBuilder("doc-sha")
    meta = builder.build("# 图说\n\n图6　产能\n[图片]\n图6｜L1：良率=96.2%", 0)

    assert meta["kind"] == "figure"
    assert meta["figure_no"] == "图6"
    assert meta["section_path"] == ["图说"]
