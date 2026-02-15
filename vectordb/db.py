# Main facade. Wires together VectorStore, an index strategy, and distance metrics
# behind a single clean interface (add, search, save, load).

from __future__ import annotations

import numpy as np
from typing import Any, Optional, Union

from vectordb.store import VectorStore
from vectordb.indexes.base import BaseIndex, SearchResult
from vectordb.indexes.brute_force import BruteForceIndex
from vectordb.indexes.kdtree import KDTreeIndex
from vectordb.indexes.ivf import IVFIndex
from vectordb.indexes.hnsw import HNSWIndex
from vectordb.distance import MetricType

INDEX_REGISTRY: dict[str, type[BaseIndex]] = {
    "brute_force": BruteForceIndex,
    "kdtree": KDTreeIndex,
    "ivf": IVFIndex,
    "hnsw": HNSWIndex,
}


class VectorDB:

    def __init__(
        self,
        index_type: str = "brute_force",
        metric: MetricType = "cosine",
        dim: Optional[int] = None,
        **index_kwargs,
    ):
        if index_type not in INDEX_REGISTRY:
            available = ", ".join(INDEX_REGISTRY.keys())
            raise ValueError(
                f"Unknown index type '{index_type}'. Available: {available}"
            )

        self._metric = metric
        self._index_type = index_type
        self._store = VectorStore(dim=dim)

        index_class = INDEX_REGISTRY[index_type]
        self._index: BaseIndex = index_class(metric=metric, **index_kwargs)
        self._index.set_store(self._store)
        self._is_built = False

    @property
    def metric(self) -> MetricType:
        return self._metric

    @property
    def index_type(self) -> str:
        return self._index_type

    @property
    def store(self) -> VectorStore:
        return self._store

    @property
    def index(self) -> BaseIndex:
        return self._index

    def __len__(self) -> int:
        return len(self._store)

    def add(
        self,
        vector: Union[np.ndarray, list],
        metadata: Optional[dict[str, Any]] = None,
    ) -> int:
        vector = np.asarray(vector, dtype=np.float32).flatten()
        vec_id = self._store.add(vector, metadata)
        self._index.add(vec_id, vector)
        return vec_id

    def bulk_add(
        self,
        vectors: Union[np.ndarray, list],
        metadata_list: Optional[list[dict]] = None,
    ) -> list[int]:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        if metadata_list is None:
            metadata_list = [None] * len(vectors)

        if len(metadata_list) != len(vectors):
            raise ValueError(
                f"metadata_list length ({len(metadata_list)}) must match "
                f"vectors length ({len(vectors)})"
            )

        ids = []
        for vec, meta in zip(vectors, metadata_list):
            ids.append(self.add(vec, meta))
        return ids

    def build_index(self) -> None:
        self._index.build()
        self._is_built = True

    def search(
        self,
        query: Union[np.ndarray, list],
        top_k: int = 5,
    ) -> list[SearchResult]:
        query = np.asarray(query, dtype=np.float32).flatten()
        return self._index.search(query, top_k)

    def get(self, vec_id: int) -> tuple[np.ndarray, dict[str, Any]]:
        return self._store.get(vec_id)

    def save(self, path: str) -> None:
        from vectordb.persistence import save
        save(self, path)

    @staticmethod
    def load(path: str) -> "VectorDB":
        from vectordb.persistence import load
        return load(path)

    def __repr__(self) -> str:
        return (
            f"VectorDB(index={self._index_type!r}, metric={self._metric!r}, "
            f"vectors={len(self._store)})"
        )
