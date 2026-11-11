import pytest

from app.parsers import DocumentParseError, parse_document
from tests.helpers import docx_bytes, minimal_pdf


def test_parse_txt_strips_bom_and_nul() -> None:
    data = "\ufeffHello\x00 TXT".encode("utf-8")
    assert parse_document("a.txt", data) == "Hello TXT"


def test_parse_markdown_preserves_text() -> None:
    data = "# 标题\n\n正文".encode()
    assert parse_document("a.md", data) == "# 标题\n\n正文"


def test_parse_docx_extracts_paragraph_and_table() -> None:
    text = parse_document("a.docx", docx_bytes("段落", "表格"))
    assert "段落" in text
    assert "表格" in text


def test_parse_pdf_extracts_text() -> None:
    assert "Hello PDF" in parse_document("a.pdf", minimal_pdf("Hello PDF"))


def test_parse_unsupported_extension_raises() -> None:
    with pytest.raises(DocumentParseError):
        parse_document("a.exe", b"data")


def test_parse_blank_text_raises() -> None:
    with pytest.raises(DocumentParseError):
        parse_document("a.txt", b" \x00 ")


def test_parse_corrupt_pdf_raises() -> None:
    with pytest.raises(DocumentParseError):
        parse_document("a.pdf", b"%PDF-1.4\nnot really")
