import hashlib
import math
import threading
from collections import OrderedDict
from functools import lru_cache
from typing import Protocol

import torch
from transformers import AutoModel, AutoTokenizer

from app.config import get_settings

QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
MAX_SEQUENCE_LENGTH = 512
DEFAULT_BATCH_SIZE = 32
DEFAULT_CACHE_SIZE = 1024


class EmbeddingBackend(Protocol):
    model_name: str
    dimension: int

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class BgeBackend:
    def __init__(self, model_name: str) -> None:
        self._torch = torch
        self.model_name = model_name
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name)
        self._model.eval()
        self.dimension = int(self._model.config.hidden_size)

    def encode(self, texts: list[str]) -> list[list[float]]:
        inputs = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_SEQUENCE_LENGTH,
            return_tensors="pt",
        )
        with self._torch.inference_mode():
            outputs = self._model(**inputs)
        cls_vectors = outputs.last_hidden_state[:, 0]
        return cls_vectors.cpu().tolist()


class EmbeddingService:
    def __init__(
        self,
        backend: EmbeddingBackend,
        batch_size: int = DEFAULT_BATCH_SIZE,
        cache_size: int = DEFAULT_CACHE_SIZE,
    ) -> None:
        if backend.dimension <= 0:
            raise ValueError("backend dimension must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if cache_size <= 0:
            raise ValueError("cache_size must be positive")
        self._backend = backend
        self._batch_size = batch_size
        self._cache_size = cache_size
        self._cache: OrderedDict[str, tuple[float, ...]] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def dimension(self) -> int:
        return self._backend.dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        keys = [self._cache_key(text) for text in texts]
        with self._lock:
            missing: dict[str, str] = {}
            for text, key in zip(texts, keys, strict=True):
                if key not in self._cache and key not in missing:
                    missing[key] = text
            pending = list(missing.values())
            for start in range(0, len(pending), self._batch_size):
                batch = pending[start : start + self._batch_size]
                vectors = self._backend.encode(batch)
                if len(vectors) != len(batch):
                    raise ValueError("backend returned wrong number of vectors")
                for text, vector in zip(batch, vectors, strict=True):
                    normalized = self._normalize(vector)
                    key = self._cache_key(text)
                    self._cache[key] = normalized
                    self._cache.move_to_end(key)
                    if len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)
            return [list(self._cache[key]) for key in keys]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_documents([QUERY_PREFIX + query])[0]

    def _cache_key(self, text: str) -> str:
        payload = f"{self._backend.model_name}\x00{text}".encode()
        return hashlib.sha256(payload).hexdigest()

    def _normalize(self, vector: list[float]) -> tuple[float, ...]:
        if len(vector) != self._backend.dimension:
            raise ValueError("backend returned wrong dimension")
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            raise ValueError("backend returned zero vector")
        return tuple(value / norm for value in vector)


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    settings = get_settings()
    backend = BgeBackend(settings.embedding_model)
    if backend.dimension != settings.embedding_dim:
        raise ValueError(
            "embedding dimension mismatch: "
            f"model={backend.dimension}, config={settings.embedding_dim}"
        )
    return EmbeddingService(backend)
