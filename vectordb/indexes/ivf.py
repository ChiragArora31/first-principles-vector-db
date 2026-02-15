# IVF (Inverted File Index). Partitions vectors into k-means clusters,
# then searches only the n_probe nearest clusters at query time.

from __future__ import annotations

import numpy as np
from typing import Optional

from vectordb.indexes.base import BaseIndex, SearchResult
from vectordb.distance import (
    compute,
    top_k_indices,
    euclidean_distance,
    HIGHER_IS_BETTER,
    MetricType,
)


def kmeans(
    vectors: np.ndarray,
    n_clusters: int,
    max_iters: int = 50,
    tol: float = 1e-4,
    seed: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    N, D = vectors.shape
    n_clusters = min(n_clusters, N)

    indices = rng.choice(N, size=n_clusters, replace=False)
    centroids = vectors[indices].copy()
    assignments = np.zeros(N, dtype=np.int32)

    for iteration in range(max_iters):
        # ||a-b||² = ||a||² + ||b||² - 2a·b
        vec_sq = np.sum(vectors ** 2, axis=1, keepdims=True)
        cent_sq = np.sum(centroids ** 2, axis=1, keepdims=True)
        cross = vectors @ centroids.T
        distances_sq = vec_sq + cent_sq.T - 2 * cross

        new_assignments = np.argmin(distances_sq, axis=1)

        new_centroids = np.zeros_like(centroids)
        for k in range(n_clusters):
            mask = new_assignments == k
            if np.any(mask):
                new_centroids[k] = vectors[mask].mean(axis=0)
            else:
                new_centroids[k] = vectors[rng.randint(N)]

        shift = np.max(np.linalg.norm(new_centroids - centroids, axis=1))
        centroids = new_centroids
        assignments = new_assignments

        if shift < tol:
            break

    return centroids, assignments


class IVFIndex(BaseIndex):

    def __init__(
        self,
        metric: MetricType = "cosine",
        n_clusters: int = 16,
        n_probe: int = 4,
        kmeans_iters: int = 50,
        seed: Optional[int] = None,
    ):
        super().__init__(metric)
        self._n_clusters = n_clusters
        self._n_probe = n_probe
        self._kmeans_iters = kmeans_iters
        self._seed = seed
        self._centroids: Optional[np.ndarray] = None
        self._inverted_lists: dict[int, list[int]] = {}

    @property
    def n_clusters(self) -> int:
        return self._n_clusters

    @property
    def n_probe(self) -> int:
        return self._n_probe

    @n_probe.setter
    def n_probe(self, value: int) -> None:
        self._n_probe = value

    def build(self) -> None:
        all_vectors = self.store.get_all_vectors()
        all_ids = self.store.get_all_ids()

        if len(all_ids) == 0:
            return

        actual_clusters = min(self._n_clusters, len(all_ids))

        self._centroids, assignments = kmeans(
            all_vectors,
            n_clusters=actual_clusters,
            max_iters=self._kmeans_iters,
            seed=self._seed,
        )

        self._inverted_lists = {k: [] for k in range(actual_clusters)}
        for i, cluster_id in enumerate(assignments):
            self._inverted_lists[int(cluster_id)].append(all_ids[i])

    def add(self, vec_id: int, vector: np.ndarray) -> None:
        pass

    def search(self, query: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        if self._centroids is None:
            return []

        query = np.asarray(query, dtype=np.float32).flatten()

        centroid_dists = euclidean_distance(query, self._centroids)
        n_probe = min(self._n_probe, len(self._centroids))

        if n_probe >= len(self._centroids):
            nearest_clusters = np.arange(len(self._centroids))
        else:
            nearest_clusters = np.argpartition(centroid_dists, n_probe)[:n_probe]

        candidate_ids = []
        for cluster_idx in nearest_clusters:
            candidate_ids.extend(self._inverted_lists.get(int(cluster_idx), []))

        if len(candidate_ids) == 0:
            return []

        candidate_vectors = self.store.get_vectors_by_ids(candidate_ids)
        scores = compute(query, candidate_vectors, self.metric)

        k = min(top_k, len(scores))
        best_local_idx = top_k_indices(scores, k, self.metric)

        results = []
        for idx in best_local_idx:
            vec_id = candidate_ids[idx]
            results.append(
                SearchResult(
                    id=vec_id,
                    score=float(scores[idx]),
                    metadata=self.store.get_metadata(vec_id),
                )
            )

        return results

    def get_cluster_sizes(self) -> dict[int, int]:
        return {k: len(v) for k, v in self._inverted_lists.items()}

    def __repr__(self) -> str:
        n = len(self.store) if self._store else 0
        return (
            f"IVFIndex(metric={self.metric!r}, vectors={n}, "
            f"clusters={self._n_clusters}, n_probe={self._n_probe})"
        )
