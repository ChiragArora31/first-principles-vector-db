# brute-force (flat) index — exact nearest-neighbor via full linear scan
# time: O(N × D) per query — computes distance to every stored vector
# recall: 100% — guaranteed to find the true top-k (ground truth baseline)
# build: none — no preprocessing needed, works immediately after add()

import numpy as np

from vectordb.indexes.base import BaseIndex, SearchResult
from vectordb.distance import compute, top_k_indices, MetricType


class BruteForceIndex(BaseIndex):

    def __init__(self, metric: MetricType = "cosine"):
        super().__init__(metric)

    def build(self) -> None:
        pass  # no structure to build — we scan everything at query time

    def add(self, vec_id: int, vector: np.ndarray) -> None:
        pass  # vectors already in the store — nothing extra to maintain

    def search(self, query: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        query = np.asarray(query, dtype=np.float32).flatten()
        all_vectors = self.store.get_all_vectors()
        all_ids = self.store.get_all_ids()
        if len(all_ids) == 0:
            return []

        ### compute distance from query to ALL N vectors in one vectorized call — O(N × D)
        scores = compute(query, all_vectors, self.metric)

        ### select top-k indices — O(N) via argpartition (not full sort)
        k = min(top_k, len(scores))
        best_idx = top_k_indices(scores, k, self.metric)

        return [SearchResult(id=all_ids[i], score=float(scores[i]),
                             metadata=self.store.get_metadata(all_ids[i])) for i in best_idx]
