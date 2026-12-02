import asyncio
import json
import logging
import queue
import threading
from collections.abc import AsyncIterator, Iterator

from fastapi import Request

logger = logging.getLogger("app.sse")

PING_FRAME = ": ping\n\n"
_END = object()


def sse_frame(event: str, data: dict[str, object]) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


def _produce(
    events: Iterator[tuple[str, dict[str, object]]],
    output: queue.Queue,
    cancel_event: threading.Event,
) -> None:
    try:
        for item in events:
            if cancel_event.is_set():
                break
            output.put(item)
    except Exception:
        logger.exception("sse_producer_failed")
    finally:
        try:
            events.close()  # 触发生成器 finally：断连时落 partial
        except Exception:
            logger.exception("sse_generator_close_failed")
        output.put(_END)


async def iter_sse(
    request: Request,
    events: Iterator[tuple[str, dict[str, object]]],
    cancel_event: threading.Event,
    *,
    heartbeat: float = 15.0,
) -> AsyncIterator[str]:
    output: queue.Queue = queue.Queue()
    producer = threading.Thread(
        target=_produce,
        args=(events, output, cancel_event),
        daemon=True,
        name="ask-producer",
    )
    producer.start()
    try:
        while True:
            try:
                item = await asyncio.to_thread(output.get, True, heartbeat)
            except queue.Empty:
                if await request.is_disconnected():
                    cancel_event.set()
                    break
                yield PING_FRAME
                continue
            if item is _END:
                break
            if await request.is_disconnected():
                cancel_event.set()
                break
            event, data = item
            yield sse_frame(event, data)
    finally:
        cancel_event.set()
