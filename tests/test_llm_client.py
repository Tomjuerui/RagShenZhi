import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.rag.llm import LlmClient, LlmError, LlmTimeout


@contextmanager
def mock_llm_server(responder) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            status, payload, delay = responder(self, body)
            if delay:
                time.sleep(delay)
            data = json.dumps(payload).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)


def test_chat_completion_request() -> None:
    captured: dict = {}

    def responder(handler, body):
        captured["path"] = handler.path
        captured["authorization"] = handler.headers.get("Authorization")
        captured["body"] = json.loads(body)
        return 200, {"choices": [{"message": {"content": "hello"}}]}, 0

    with mock_llm_server(responder) as base_url:
        client = LlmClient(base_url, "test-key", "mock-model")
        try:
            content = client.chat(
                [{"role": "user", "content": "hi"}],
                timeout=5,
                temperature=0.2,
                max_tokens=123,
            )
        finally:
            client.close()

    assert content == "hello"
    assert captured["path"] == "/v1/chat/completions"
    assert captured["authorization"] == "Bearer test-key"
    assert captured["body"]["model"] == "mock-model"
    assert captured["body"]["temperature"] == 0.2
    assert captured["body"]["max_tokens"] == 123
    assert captured["body"]["messages"] == [{"role": "user", "content": "hi"}]


def test_chat_with_usage() -> None:
    def responder(handler, body):
        return (
            200,
            {
                "choices": [{"message": {"content": "hello"}}],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 7,
                    "total_tokens": 18,
                },
            },
            0,
        )

    with mock_llm_server(responder) as base_url:
        client = LlmClient(base_url, "test-key", "mock-model")
        try:
            reply = client.chat_with_usage(
                [{"role": "user", "content": "hi"}], timeout=5
            )
        finally:
            client.close()

    assert reply.content == "hello"
    assert reply.prompt_tokens == 11
    assert reply.completion_tokens == 7


def test_chat_timeout() -> None:
    def responder(handler, body):
        return 200, {"choices": [{"message": {"content": "late"}}]}, 1.0

    with mock_llm_server(responder) as base_url:
        client = LlmClient(base_url, "test-key", "mock-model")
        try:
            with pytest.raises(LlmTimeout):
                client.chat([{"role": "user", "content": "hi"}], timeout=0.2)
        finally:
            client.close()


def test_chat_http_error() -> None:
    def responder(handler, body):
        return 500, {"error": {"message": "boom"}}, 0

    with mock_llm_server(responder) as base_url:
        client = LlmClient(base_url, "test-key", "mock-model")
        try:
            with pytest.raises(LlmError):
                client.chat([{"role": "user", "content": "hi"}], timeout=5)
        finally:
            client.close()


def test_chat_malformed_response() -> None:
    def responder(handler, body):
        return 200, {}, 0

    with mock_llm_server(responder) as base_url:
        client = LlmClient(base_url, "test-key", "mock-model")
        try:
            with pytest.raises(LlmError):
                client.chat([{"role": "user", "content": "hi"}], timeout=5)
        finally:
            client.close()
