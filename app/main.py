from fastapi import FastAPI

from app.api.assets import router as assets_router
from app.api.conversations import router as conversations_router
from app.api.documents import router as documents_router
from app.api.health import router as health_router
from app.api.indexing import router as indexing_router
from app.api.kbs import router as kbs_router
from app.api.memories import router as memories_router
from app.api.retrieval import router as retrieval_router
from app.config import get_settings
from app.errors import register_exception_handlers
from app.logging_config import configure_logging
from app.middleware import RequestContextMiddleware


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(level=settings.log_level, app_env=settings.app_env)

    app = FastAPI(title="ShenZhi RAG", version="0.1.0")
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(kbs_router)
    app.include_router(documents_router)
    app.include_router(assets_router)
    app.include_router(indexing_router)
    app.include_router(retrieval_router)
    app.include_router(conversations_router)
    app.include_router(memories_router)
    return app


app = create_app()
