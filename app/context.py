from contextvars import ContextVar

REQUEST_ID_HEADER = "X-Request-ID"
REQUEST_ID_PATTERN = r"^[A-Za-z0-9._-]{1,128}$"
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

USER_ID_HEADER = "X-User-Id"
USER_ID_PATTERN = r"^[A-Za-z0-9._-]{1,128}$"
