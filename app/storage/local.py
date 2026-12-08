from functools import lru_cache
from pathlib import Path

from app.config import BASE_DIR
from app.storage.base import AssetStorage


class LocalAssetStorage:
    def __init__(self, root: Path) -> None:
        self._root = root

    def _path(self, key: str) -> Path:
        normalized = key.replace("\\", "/").lstrip("/")
        parts = [part for part in normalized.split("/") if part]
        if not parts or any(part in {".", ".."} for part in parts):
            raise ValueError(f"非法资产 key：{key!r}")
        path = self._root.joinpath(*parts)
        root = self._root.resolve()
        if root not in path.resolve().parents and path.resolve() != root:
            raise ValueError(f"资产 key 越界：{key!r}")
        return path

    def put(self, key: str, data: bytes, content_type: str) -> str:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return key

    def get(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    def url(self, key: str) -> str | None:
        return None


@lru_cache(maxsize=1)
def get_asset_storage() -> AssetStorage:
    return LocalAssetStorage(BASE_DIR / "data")
