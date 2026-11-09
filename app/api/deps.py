import re
from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Header
from sqlalchemy.orm import Session

from app.context import USER_ID_HEADER, USER_ID_PATTERN
from app.db import get_session_factory
from app.errors import AppError

_USER_ID_RE = re.compile(USER_ID_PATTERN)


def require_user_id(
    x_user_id: Annotated[str | None, Header(alias=USER_ID_HEADER)] = None,
) -> str:
    user_id = (x_user_id or "").strip()
    if not user_id:
        raise AppError("SYS_USER_ID_REQUIRED", "缺少 X-User-Id", status_code=400)
    if not _USER_ID_RE.fullmatch(user_id):
        raise AppError("SYS_USER_ID_INVALID", "非法的 X-User-Id", status_code=400)
    return user_id


def get_db() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


SessionDep = Annotated[Session, Depends(get_db)]
