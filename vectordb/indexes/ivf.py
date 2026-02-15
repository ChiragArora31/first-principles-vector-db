# IVF (Inverted File Index) — partition vectors into k-means clusters,
# then at query time only scan the n_probe nearest clusters
# build: O(N × K × iters) — k-means Lloyd's algorithm until convergence
# search: O(n_probe × cluster_size × D) — brute-force within selected clusters
# recall: tunable — n_probe=1 is fast but lossy, n_probe=K is exact (= brute force)
# key insight: trade recall for speed by reducing search space from N to N×(n_probe/K)

from __future__ import annotations

import numpy as np
from typing import Optional

from vectordb.indexes.base import BaseIndex, SearchResult
from vectordb.distance import compute, top_k_indices, euclidean_distance, HIGHER_IS_BETTER, MetricType


def kmeans(vectors: np.ndarray, n_clusters: int, max_iters: int = 50,
           tol: float = 1e-4, seed: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    N, D = vectors.shape
    n_clusters = min(n_clusters, N)

    ### initialize: pick K random vectors as initial centroids (Forgy method)
    centroids = vectors[rng.choice(N, size=n_clusters, replace=False)].copy()
    assignments = np.zeros(N, dtype=np.int32)

    for _ in range(max_iters):
        ### assignment step: assign each vector to its nearest centroid
        # using the expansion trick: ||a-b||² = ||a||² + ||b||² - 2(a·b)
        # this avoids N×K explicit distance computations — one matmul instead → O(N×K×D)
        vec_sq = np.sum(vectors ** 2, axis=1, keepdims=True)       # (N, 1)
        cent_sq = np.sum(centroids ** 2, axis=1, keepdims=True)    # (K, 1)
        dists_sq = vec_sq + cent_sq.T - 2 * (vectors @ centroids.T)  # (N, K)
        new_assignments = np.argmin(dists_sq, axis=1)

        ### update step: move each centroid to the mean of its assigned vectors
        new_centroids = np.zeros_like(centroids)
        for k in range(n_clusters):
            mask = new_assignments == k
            if np.any(mask):
                new_centroids[k] = vectors[mask].mean(axis=0)
            else:
                # dead centroid — reinitialize to a random vector
                new_centroids[k] = vectors[rng.randint(N)]

        ### convergence check: stop if centroids barely moved
        shift = np.max(np.linalg.norm(new_centroids - centroids, axis=1))
        centroids, assignments = new_centroids, new_assignments
        if shift < tol:
            break

    return centroids, assignments


class IVFIndex(BaseIndex):

    def __init__(self, metric: MetricType = "cosine", n_clusters: int = 16,
                 n_probe: int = 4, kmeans_iters: int = 50, seed: Optional[int] = None):
        super().__init__(metric)
        self._n_clusters = n_clusters
        self._n_probe = n_probe
        self._kmeans_iters = kmeans_iters
        self._seed = seed
        self._centroids: Optional[np.ndarray] = None
        self._inverted_lists: dict[int, list[int]] = {}  # cluster_id → [vec_ids]

    @property
    def n_clusters(self) -> int: return self._n_clusters

    @property
    def n_probe(self) -> int: return self._n_probe

    @n_probe.setter
    def n_probe(self, value: int) -> None: self._n_probe = value

    def build(self) -> None:
        all_vectors, all_ids = self.store.get_all_vectors(), self.store.get_all_ids()
        if len(all_ids) == 0:
            return

        ### phase 1: run k-means to partition N vectors into K clusters — O(N × K × iters)
        actual_k = min(self._n_clusters, len(all_ids))
        self._centroids, assignments = kmeans(all_vectors, actual_k, self._kmeans_iters, seed=self._seed)

        ### phase 2: build inverted lists — map each cluster → its member vector IDs
        self._inverted_lists = {k: [] for k in range(actual_k)}
        for i, cluster_id in enumerate(assignments):
            self._inverted_lists[int(cluster_id)].append(all_ids[i])

    def add(self, vec_id: int, vector: np.ndarray) -> None:
        pass  # IVF is static — must call build_index() after adding vectors

    def search(self, query: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        if self._centroids is None:
            return []
        query = np.asarray(query, dtype=np.float32).flatten()

        ### phase 1: find the n_probe closest centroids — O(K × D)
        # why euclidean for centroid selection? centroids represent cluster centers in
        # the original space, and euclidean gives a clean geometric "closest region" meaning
        centroid_dists = euclidean_distance(query, self._centroids)
        n_probe = min(self._n_probe, len(self._centroids))

        # argpartition is O(K) vs argsort O(K log K) — we only need the top n_probe, not sorted
        if n_probe >= len(self._centroids):
            nearest = np.arange(len(self._centroids))
        else:
            nearest = np.argpartition(centroid_dists, n_probe)[:n_probe]

        ### phase 2: collect all candidate vectors from selected clusters
        # search space reduced from N to roughly N × (n_probe / K)
        candidate_ids = []
        for cidx in nearest:
            candidate_ids.extend(self._inverted_lists.get(int(cidx), []))
        if not candidate_ids:
            return []

        ### phase 3: brute-force search within candidates — O(n_candidates × D)
        candidate_vecs = self.store.get_vectors_by_ids(candidate_ids)
        scores = compute(query, candidate_vecs, self.metric)
        k = min(top_k, len(scores))
        best_idx = top_k_indices(scores, k, self.metric)

        return [SearchResult(id=candidate_ids[i], score=float(scores[i]),
                             metadata=self.store.get_metadata(candidate_ids[i])) for i in best_idx]

    def get_cluster_sizes(self) -> dict[int, int]:
        return {k: len(v) for k, v in self._inverted_lists.items()}

    def __repr__(self) -> str:
        n = len(self.store) if self._store else 0
        return f"IVFIndex(metric={self.metric!r}, vectors={n}, clusters={self._n_clusters}, n_probe={self._n_probe})"
