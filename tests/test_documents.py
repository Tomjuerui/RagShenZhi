from collections.abc import Iterator
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.config import get_settings
from app.db import get_session_factory
from app.main import app
from app.models import Document
from tests.helpers import docx_bytes, minimal_pdf

pytestmark = pytest.mark.integration

USER_HEADERS = {"X-User-Id": "doc-test-user"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
FORMAT_CASES = [
    ("sample.txt", b"Hello TXT", "Hello TXT"),
    ("sample.md", b"# Hello MD", "Hello MD"),
    ("sample.docx", docx_bytes("Hello DOCX", "Table DOCX"), "Hello DOCX"),
    ("sample.pdf", minimal_pdf("Hello PDF"), "Hello PDF"),
]


@pytest.fixture(scope="module", autouse=True)
def require_db() -> None:
    try:
        with psycopg.connect(
            get_settings().database_url.get_secret_value(), connect_timeout=3
        ):
            pass
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL 不可用，先执行 docker compose up -d：{exc}")


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture()
def created_kbs(client: TestClient) -> Iterator[list[int]]:
    ids: list[int] = []
    yield ids
    for kb_id in ids:
        client.delete(f"/api/kbs/{kb_id}", headers=USER_HEADERS)


def _create_kb(client: TestClient) -> int:
    resp = client.post(
        "/api/kbs",
        headers=USER_HEADERS,
        json={"name": f"doc-kb-{uuid4().hex[:8]}"},
    )
    assert resp.status_code == 201
    return resp.json()["id"]


def _upload(
    client: TestClient,
    kb_id: int,
    filename: str,
    data: bytes,
    headers: dict[str, str] | None = None,
    index: bool = False,
):
    return client.post(
        f"/api/kbs/{kb_id}/documents",
        headers=USER_HEADERS if headers is None else headers,
        files={"file": (filename, data, "application/octet-stream")},
        data={"index": "true" if index else "false"},
    )


def _document_count(kb_id: int) -> int:
    session = get_session_factory()()
    try:
        count = session.scalar(
            select(func.count()).select_from(Document).where(Document.kb_id == kb_id)
        )
        return count or 0
    finally:
        session.close()


def _document_content(doc_id: int) -> str:
    session = get_session_factory()()
    try:
        document = session.get(Document, doc_id)
        assert document is not None
        return document.content
    finally:
        session.close()


@pytest.mark.parametrize(
    ("filename", "data", "expected"),
    FORMAT_CASES,
    ids=["txt", "md", "docx", "pdf"],
)
def test_upload_formats(
    client: TestClient,
    created_kbs: list[int],
    filename: str,
    data: bytes,
    expected: str,
) -> None:
    kb_id = _create_kb(client)
    created_kbs.append(kb_id)

    resp = _upload(client, kb_id, filename, data)
    assert resp.status_code == 201
    body = resp.json()
    assert body["title"] == filename
    assert body["embed_status"] == "pending"
    assert body["graph_status"] == "pending"
    assert "content" not in body
    assert expected in _document_content(body["id"])


def test_list_documents(client: TestClient, created_kbs: list[int]) -> None:
    kb_id = _create_kb(client)
    created_kbs.append(kb_id)
    uploaded = _upload(client, kb_id, "list.txt", b"list content").json()

    resp = client.get(f"/api/kbs/{kb_id}/documents", headers=USER_HEADERS)
    assert resp.status_code == 200
    items = resp.json()
    item = next(entry for entry in items if entry["id"] == uploaded["id"])
    assert item["embed_status"] == "pending"
    assert item["graph_status"] == "pending"
    assert "content" not in item


def test_unsupported_type(client: TestClient, created_kbs: list[int]) -> None:
    kb_id = _create_kb(client)
    created_kbs.append(kb_id)
    resp = _upload(client, kb_id, "bad.exe", b"data")
    assert resp.status_code == 415
    assert resp.json()["code"] == "DOC_UNSUPPORTED_TYPE"
    assert _document_count(kb_id) == 0


def test_oversize(client: TestClient, created_kbs: list[int]) -> None:
    kb_id = _create_kb(client)
    created_kbs.append(kb_id)
    resp = _upload(client, kb_id, "big.txt", b"a" * (MAX_UPLOAD_BYTES + 1))
    assert resp.status_code == 413
    assert resp.json()["code"] == "DOC_TOO_LARGE"
    assert _document_count(kb_id) == 0


def test_parse_failed(client: TestClient, created_kbs: list[int]) -> None:
    kb_id = _create_kb(client)
    created_kbs.append(kb_id)
    resp = _upload(client, kb_id, "bad.pdf", b"not a pdf")
    assert resp.status_code == 422
    assert resp.json()["code"] == "DOC_PARSE_FAILED"
    assert _document_count(kb_id) == 0


def test_kb_not_found(client: TestClient) -> None:
    resp = _upload(client, 999999999, "a.txt", b"hello")
    assert resp.status_code == 404
    assert resp.json()["code"] == "KB_NOT_FOUND"


def test_missing_file(client: TestClient) -> None:
    resp = client.post(
        "/api/kbs/1/documents",
        headers=USER_HEADERS,
        data={"index": "true"},
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "SYS_VALIDATION_ERROR"


def test_missing_user_id(client: TestClient, created_kbs: list[int]) -> None:
    kb_id = _create_kb(client)
    created_kbs.append(kb_id)
    resp = _upload(client, kb_id, "a.txt", b"hello", headers={})
    assert resp.status_code == 400
    assert resp.json()["code"] == "SYS_USER_ID_REQUIRED"
