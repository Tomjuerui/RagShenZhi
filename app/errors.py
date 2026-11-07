import logging
from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.context import REQUEST_ID_HEADER, request_id_var

logger = logging.getLogger("app.errors")


class AppError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details


class ErrorResponse(BaseModel):
    code: str
    message: str
    request_id: str
    details: Any = None


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", request_id_var.get())


def _error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    details: Any = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    request_id = _request_id(request)
    response_headers = {REQUEST_ID_HEADER: request_id}
    if headers:
        response_headers.update(headers)
    body = ErrorResponse(
        code=code,
        message=message,
        request_id=request_id,
        details=details,
    )
    return JSONResponse(
        status_code=status_code,
        content=jsonable_encoder(body.model_dump()),
        headers=response_headers,
    )


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        log = logger.error if exc.status_code >= 500 else logger.warning
        log(
            "app_error",
            extra={
                "request_id": _request_id(request),
                "error_code": exc.code,
                "status_code": exc.status_code,
            },
            exc_info=exc if exc.status_code >= 500 else None,
        )
        return _error_response(
            request, exc.status_code, exc.code, exc.message, exc.details
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        logger.warning(
            "validation_error",
            extra={
                "request_id": _request_id(request),
                "error_code": "SYS_VALIDATION_ERROR",
                "status_code": 422,
            },
        )
        return _error_response(
            request,
            422,
            "SYS_VALIDATION_ERROR",
            "请求参数校验失败",
            jsonable_encoder(exc.errors()),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code = f"HTTP_{exc.status_code}"
        log = logger.error if exc.status_code >= 500 else logger.warning
        log(
            "http_error",
            extra={
                "request_id": _request_id(request),
                "error_code": code,
                "status_code": exc.status_code,
            },
        )
        return _error_response(
            request, exc.status_code, code, str(exc.detail), headers=exc.headers
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "unhandled_exception",
            extra={
                "request_id": _request_id(request),
                "error_code": "SYS_INTERNAL_ERROR",
                "status_code": 500,
            },
            exc_info=exc,
        )
        return _error_response(
            request, 500, "SYS_INTERNAL_ERROR", "服务器内部错误"
        )
