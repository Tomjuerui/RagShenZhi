import json
import logging
import re

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.context import REQUEST_ID_HEADER, REQUEST_ID_PATTERN
from app.errors import AppError, register_exception_handlers
from app.logging_config import JsonFormatter
from app.middleware import RequestContextMiddleware

_REQUEST_ID_RE = re.compile(REQUEST_ID_PATTERN)


def build_test_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)

    @app.get("/ok")
    def ok() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/app-error")
    def app_error() -> None:
        raise AppError("KB_NOT_FOUND", "知识库不存在", status_code=404, details={"kb_id": 1})

    @app.get("/validate")
    def validate(q: int) -> dict[str, int]:
        return {"q": q}

    @app.get("/crash")
    def crash() -> None:
        raise RuntimeError("boom-secret")

    return app


@pytest.fixture()
def client() -> TestClient:
    return TestClient(build_test_app(), raise_server_exceptions=False)


def test_request_id_is_echoed(client: TestClient) -> None:
    resp = client.get("/ok", headers={REQUEST_ID_HEADER: "req-123"})
    assert resp.status_code == 200
    assert resp.headers[REQUEST_ID_HEADER] == "req-123"


def test_missing_request_id_is_generated(client: TestClient) -> None:
    resp = client.get("/ok")
    assert _REQUEST_ID_RE.fullmatch(resp.headers[REQUEST_ID_HEADER])


def test_invalid_request_id_is_replaced(client: TestClient) -> None:
    invalid = "a" * 129
    resp = client.get("/ok", headers={REQUEST_ID_HEADER: invalid})
    assert _REQUEST_ID_RE.fullmatch(resp.headers[REQUEST_ID_HEADER])
    assert resp.headers[REQUEST_ID_HEADER] != invalid


def test_app_error_response(client: TestClient) -> None:
    resp = client.get("/app-error")
    body = resp.json()
    assert resp.status_code == 404
    assert body["code"] == "KB_NOT_FOUND"
    assert body["message"] == "知识库不存在"
    assert body["details"] == {"kb_id": 1}
    assert body["request_id"] == resp.headers[REQUEST_ID_HEADER]


def test_validation_error_response(client: TestClient) -> None:
    resp = client.get("/validate", params={"q": "abc"})
    body = resp.json()
    assert resp.status_code == 422
    assert body["code"] == "SYS_VALIDATION_ERROR"
    assert isinstance(body["details"], list)
    assert body["request_id"] == resp.headers[REQUEST_ID_HEADER]


def test_http_error_response(client: TestClient) -> None:
    resp = client.get("/missing")
    body = resp.json()
    assert resp.status_code == 404
    assert body["code"] == "HTTP_404"
    assert body["request_id"] == resp.headers[REQUEST_ID_HEADER]


def test_unhandled_error_response(client: TestClient) -> None:
    resp = client.get("/crash")
    body = resp.json()
    assert resp.status_code == 500
    assert body["code"] == "SYS_INTERNAL_ERROR"
    assert body["message"] == "服务器内部错误"
    assert "boom-secret" not in resp.text
    assert body["request_id"] == resp.headers[REQUEST_ID_HEADER]


def test_access_log_fields(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="app.request"):
        resp = client.get("/ok", headers={REQUEST_ID_HEADER: "req-log"})
    record = next(
        item for item in caplog.records if item.getMessage() == "request_completed"
    )
    assert record.request_id == "req-log"
    assert record.method == "GET"
    assert record.path == "/ok"
    assert record.status_code == resp.status_code
    assert record.latency_ms >= 0


def test_json_formatter_fields() -> None:
    record = logging.LogRecord(
        name="app.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello",
        args=(),
        exc_info=None,
    )
    record.request_id = "req-fmt"
    record.status_code = 200

    payload = json.loads(JsonFormatter("test").format(record))

    assert payload["level"] == "INFO"
    assert payload["logger"] == "app.test"
    assert payload["message"] == "hello"
    assert payload["env"] == "test"
    assert payload["request_id"] == "req-fmt"
    assert payload["status_code"] == 200
    assert "ts" in payload
