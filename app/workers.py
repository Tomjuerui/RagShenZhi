import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from app.services.memory_extract import MemoryJob, run_memory_job
from app.services.pipeline import run_document_pipeline

logger = logging.getLogger("app.workers")

MEMORY_RETRY_DELAYS = (60, 300, 900)  # 1/5/15 分钟

MAX_INDEX_WORKERS = 2
_executor = ThreadPoolExecutor(
    max_workers=MAX_INDEX_WORKERS, thread_name_prefix="indexer"
)
_inflight: set[int] = set()
_inflight_lock = threading.Lock()


def is_index_inflight(doc_id: int) -> bool:
    with _inflight_lock:
        return doc_id in _inflight


def submit_document_pipeline(
    doc_id: int, types: tuple[str, ...] = ("vector", "graph")
) -> bool:
    return submit_index_job(doc_id, types)


def submit_index_job(
    doc_id: int, types: tuple[str, ...] = ("vector", "graph")
) -> bool:
    with _inflight_lock:
        if doc_id in _inflight:
            return False
        _inflight.add(doc_id)
    try:
        _executor.submit(_run_index_job, doc_id, types)
    except RuntimeError:
        with _inflight_lock:
            _inflight.discard(doc_id)
        logger.exception("index_executor_unavailable", extra={"doc_id": doc_id})
        return False
    return True


def _run_index_job(doc_id: int, types: tuple[str, ...]) -> None:
    try:
        run_document_pipeline(doc_id, types=types)
    except Exception:
        logger.exception("index_job_crashed", extra={"doc_id": doc_id})
    finally:
        with _inflight_lock:
            _inflight.discard(doc_id)


_memory_executor = ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="memory"
)


def _daemon_timer(
    delay: float, function: Callable, args: tuple
) -> threading.Timer:
    timer = threading.Timer(delay, function, args)
    timer.daemon = True  # 15 分钟定时器不能拖住进程退出
    return timer


class MemoryJobRunner:
    def __init__(
        self,
        run_job: Callable[[MemoryJob], None] = run_memory_job,
        executor=None,
        timer_factory: Callable[..., threading.Timer] | None = None,
    ) -> None:
        self._run_job = run_job
        self._executor = executor or _memory_executor
        self._timer_factory = timer_factory or _daemon_timer

    def submit(self, job: MemoryJob) -> None:
        self._executor.submit(self._attempt, job, 0)

    def _attempt(self, job: MemoryJob, failures: int) -> None:
        try:
            self._run_job(job)
        except Exception:
            if failures >= len(MEMORY_RETRY_DELAYS):
                logger.exception(
                    "memory_job_failed_final",
                    extra={"source_message_id": job.source_message_id},
                )
                return
            delay = MEMORY_RETRY_DELAYS[failures]
            logger.warning(
                "memory_job_retry",
                extra={"delay_s": delay, "attempt": failures + 1},
            )
            self._timer_factory(
                delay, self._attempt, (job, failures + 1)
            ).start()


_memory_runner = MemoryJobRunner()


def submit_memory_job(job: MemoryJob) -> None:
    _memory_runner.submit(job)
