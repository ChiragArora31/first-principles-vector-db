# base index interface — strategy pattern
# every index must implement build(), add(), search()
# the VectorDB facade picks an index by name and delegates all operations to it

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from vectordb.distance import MetricType
from vectordb.store import VectorStore


@dataclass
class SearchResult:
    id: int
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"SearchResult(id={self.id}, score={self.score:.4f}, metadata={self.metadata})"


class BaseIndex(ABC):

    def __init__(self, metric: MetricType = "cosine"):
        self.metric = metric
        self._store: Optional[VectorStore] = None

    def set_store(self, store: VectorStore) -> None:
        self._store = store

    @property
    def store(self) -> VectorStore:
        if self._store is None:
            raise RuntimeError("Index not bound to a VectorStore. Call set_store() or use VectorDB.")
        return self._store

    @abstractmethod
    def build(self) -> None: ...

    @abstractmethod
    def add(self, vec_id: int, vector: np.ndarray) -> None: ...

    @abstractmethod
    def search(self, query: np.ndarray, top_k: int = 5) -> list[SearchResult]: ...

    def __len__(self) -> int:
        return len(self.store)

    def __repr__(self) -> str:
        name = self.__class__.__name__
        n = len(self.store) if self._store else 0
        return f"{name}(metric={self.metric!r}, vectors={n})"
