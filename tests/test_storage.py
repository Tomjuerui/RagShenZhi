import pytest

from app.storage.local import LocalAssetStorage


def test_local_storage_roundtrip(tmp_path) -> None:
    storage = LocalAssetStorage(tmp_path)
    key = storage.put("figures/abc.png", b"png", "image/png")

    assert key == "figures/abc.png"
    assert storage.get(key) == b"png"
    storage.delete(key)
    assert not (tmp_path / "figures/abc.png").exists()


def test_local_storage_rejects_path_traversal(tmp_path) -> None:
    storage = LocalAssetStorage(tmp_path)
    with pytest.raises(ValueError):
        storage.put("../escape.txt", b"x", "text/plain")
