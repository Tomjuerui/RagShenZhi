import re

from fastapi.testclient import TestClient

from app.context import REQUEST_ID_HEADER, REQUEST_ID_PATTERN
from app.main import app

_REQUEST_ID_RE = re.compile(REQUEST_ID_PATTERN)


def test_health_returns_ok() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert _REQUEST_ID_RE.fullmatch(resp.headers[REQUEST_ID_HEADER])


def test_unknown_path_returns_404() -> None:
    client = TestClient(app)
    resp = client.get("/api/health")
    body = resp.json()
    assert resp.status_code == 404
    assert body["code"] == "HTTP_404"
    assert body["message"] == "Not Found"
    assert body["request_id"] == resp.headers[REQUEST_ID_HEADER]
