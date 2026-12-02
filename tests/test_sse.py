from app.api.sse import PING_FRAME, sse_frame


def test_frame_format() -> None:
    frame = sse_frame("delta", {"text": "张伟"})

    assert frame == 'event: delta\ndata: {"text":"张伟"}\n\n'


def test_frame_keeps_chinese() -> None:
    frame = sse_frame("refs", {"refs": [], "title": "手册"})

    assert "手册" in frame
    assert "\\u" not in frame


def test_ping_frame() -> None:
    assert PING_FRAME == ": ping\n\n"
