from app.services.enrichment import (
    HeuristicImageClassifier,
    ImageClass,
    OcrResult,
    merge_card_with_ocr,
    render_figure_card,
    route_image,
)


def test_structural_image_is_vlm_even_with_high_ocr_quality() -> None:
    ocr = OcrResult(
        text="L1 78%",
        mean_conf=0.99,
        p10_conf=0.95,
        char_count=50,
        numeric_validity=0.99,
        structure_score=0.1,
        ok=True,
    )
    assert route_image(ImageClass("chart", 0.9, "test"), ocr) == "vlm"


def test_text_scan_can_use_high_quality_ocr() -> None:
    ocr = OcrResult(
        text="这是一段扫描文字，长度足够用于测试。",
        mean_conf=0.95,
        p10_conf=0.90,
        char_count=20,
        numeric_validity=0.99,
        structure_score=0.1,
        ok=True,
    )
    assert route_image(ImageClass("text_scan", 0.8, "test"), ocr) == "ocr"


def test_unknown_image_defaults_to_vlm() -> None:
    assert route_image(ImageClass("unknown", 0.3, "test"), None) == "vlm"


def test_caption_keywords_classify_structural_and_text() -> None:
    classifier = HeuristicImageClassifier()
    assert classifier.classify(b"", "图2　集团组织架构", "").label == "chart"
    assert classifier.classify(b"", "扫描件", "").label == "text_scan"


def test_render_figure_card_rows() -> None:
    card = {
        "summary": "产能利用率",
        "data_rows": ["L1：利用率=78%"],
        "relation_rows": [],
        "uncertain": [],
    }
    assert render_figure_card(card, "图6") == "图意：产能利用率\n图6｜L1：利用率=78%"


def test_render_figure_card_uncertain_string_is_not_split() -> None:
    card = {
        "summary": "组织架构",
        "data_rows": [],
        "relation_rows": ["罗敏--汇报-->陈立行"],
        "uncertain": "图中箭头方向表述不一致",
    }
    text = render_figure_card(card, "图1")

    assert "不确定项：图中箭头方向表述不一致" in text


def test_merge_card_reports_number_conflicts() -> None:
    card = {"data_rows": ["L1：利用率=78%"]}
    ocr = OcrResult(text="L1 70%")
    merged, conflicts = merge_card_with_ocr(card, ocr)

    assert "78%" in conflicts
    assert "78%" in merged["uncertain"]


def test_merge_card_keeps_string_uncertain_as_one_item() -> None:
    card = {"data_rows": ["L1：利用率=78%"], "uncertain": "箭头方向不一致"}
    merged, _ = merge_card_with_ocr(card, OcrResult(text="L1 70%"))

    assert merged["uncertain"][0] == "箭头方向不一致"
    assert "78%" in merged["uncertain"]
