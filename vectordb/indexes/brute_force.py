# Brute-force (flat) index. Exact nearest-neighbor search via full linear scan.

import numpy as np

from vectordb.indexes.base import BaseIndex, SearchResult
from vectordb.distance import compute, top_k_indices, MetricType


class BruteForceIndex(BaseIndex):

    def __init__(self, metric: MetricType = "cosine"):
        super().__init__(metric)

    def build(self) -> None:
        pass

    def add(self, vec_id: int, vector: np.ndarray) -> None:
        pass

    def search(self, query: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        query = np.asarray(query, dtype=np.float32).flatten()

        all_vectors = self.store.get_all_vectors()
        all_ids = self.store.get_all_ids()

        if len(all_ids) == 0:
            return []

        scores = compute(query, all_vectors, self.metric)
        k = min(top_k, len(scores))
        best_idx = top_k_indices(scores, k, self.metric)

        results = []
        for idx in best_idx:
            vec_id = all_ids[idx]
            results.append(
                SearchResult(
                    id=vec_id,
                    score=float(scores[idx]),
                    metadata=self.store.get_metadata(vec_id),
                )
            )

        return results
