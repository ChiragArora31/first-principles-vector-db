# Storage engine for vectors and metadata. Vectors are stored as a contiguous
# NumPy array that doubles in capacity on overflow (amortised O(1) append).

from __future__ import annotations

import numpy as np
from typing import Any, Optional, Union


class VectorStore:

    def __init__(self, dim: Optional[int] = None):
        self._dim = dim
        self._next_id = 0
        self._count = 0
        self._capacity = 64
        self._vectors: Optional[np.ndarray] = None
        if dim is not None:
            self._vectors = np.zeros((self._capacity, dim), dtype=np.float32)
        self._metadata: dict[int, dict[str, Any]] = {}
        self._id_to_pos: dict[int, int] = {}

    @property
    def dim(self) -> Optional[int]:
        return self._dim

    def __len__(self) -> int:
        return self._count

    def add(
        self,
        vector: Union[np.ndarray, list],
        metadata: Optional[dict[str, Any]] = None,
    ) -> int:
        vector = np.asarray(vector, dtype=np.float32).flatten()

        if self._dim is None:
            self._dim = len(vector)
            self._vectors = np.zeros(
                (self._capacity, self._dim), dtype=np.float32
            )

        if len(vector) != self._dim:
            raise ValueError(
                f"Vector dimension {len(vector)} doesn't match "
                f"store dimension {self._dim}"
            )

        if self._count >= self._capacity:
            self._capacity *= 2
            new_vectors = np.zeros(
                (self._capacity, self._dim), dtype=np.float32
            )
            new_vectors[: self._count] = self._vectors[: self._count]
            self._vectors = new_vectors

        vec_id = self._next_id
        pos = self._count

        self._vectors[pos] = vector
        self._id_to_pos[vec_id] = pos
        self._metadata[vec_id] = metadata or {}

        self._next_id += 1
        self._count += 1

        return vec_id

    def get(self, vec_id: int) -> tuple[np.ndarray, dict[str, Any]]:
        if vec_id not in self._id_to_pos:
            raise KeyError(f"Vector ID {vec_id} not found in store")
        pos = self._id_to_pos[vec_id]
        return self._vectors[pos].copy(), self._metadata[vec_id]

    def get_vector(self, vec_id: int) -> np.ndarray:
        if vec_id not in self._id_to_pos:
            raise KeyError(f"Vector ID {vec_id} not found in store")
        pos = self._id_to_pos[vec_id]
        return self._vectors[pos].copy()

    def get_metadata(self, vec_id: int) -> dict[str, Any]:
        if vec_id not in self._metadata:
            raise KeyError(f"Vector ID {vec_id} not found in store")
        return self._metadata[vec_id]

    def get_all_vectors(self) -> np.ndarray:
        if self._count == 0:
            if self._dim is not None:
                return np.empty((0, self._dim), dtype=np.float32)
            return np.empty((0, 0), dtype=np.float32)
        return self._vectors[: self._count].copy()

    def get_all_ids(self) -> list[int]:
        return list(self._id_to_pos.keys())

    def get_vectors_by_ids(self, ids: list[int]) -> np.ndarray:
        positions = [self._id_to_pos[vid] for vid in ids]
        return self._vectors[positions].copy()

    def __repr__(self) -> str:
        return (
            f"VectorStore(count={self._count}, dim={self._dim}, "
            f"capacity={self._capacity})"
        )
