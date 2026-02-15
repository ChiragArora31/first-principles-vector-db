# KD-Tree index. Binary space partitioning with max-variance split dimension
# selection and backtracking pruning for nearest-neighbor search.

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional

from vectordb.indexes.base import BaseIndex, SearchResult
from vectordb.distance import compute, HIGHER_IS_BETTER, MetricType


@dataclass
class KDNode:
    vec_id: Optional[int] = None
    vector: Optional[np.ndarray] = None
    split_dim: Optional[int] = None
    split_val: Optional[float] = None
    left: Optional[KDNode] = None
    right: Optional[KDNode] = None

    @property
    def is_leaf(self) -> bool:
        return self.vec_id is not None


class KDTreeIndex(BaseIndex):

    def __init__(self, metric: MetricType = "cosine", leaf_size: int = 1):
        super().__init__(metric)
        self._root: Optional[KDNode] = None
        self._leaf_size = leaf_size

    def build(self) -> None:
        ids = self.store.get_all_ids()
        vectors = self.store.get_all_vectors()

        if len(ids) == 0:
            self._root = None
            return

        points = list(zip(ids, vectors))
        self._root = self._build_recursive(points)

    def _build_recursive(self, points: list[tuple[int, np.ndarray]]) -> KDNode:
        if len(points) == 1:
            vec_id, vector = points[0]
            return KDNode(vec_id=vec_id, vector=vector.copy())

        vectors_matrix = np.array([p[1] for p in points])
        variances = np.var(vectors_matrix, axis=0)
        split_dim = int(np.argmax(variances))

        points.sort(key=lambda p: p[1][split_dim])
        median_idx = len(points) // 2
        split_val = float(points[median_idx][1][split_dim])

        left_points = points[:median_idx]
        right_points = points[median_idx:]

        if len(left_points) == 0:
            left_points = [right_points.pop(0)]
        if len(right_points) == 0:
            right_points = [left_points.pop()]

        left_child = self._build_recursive(left_points)
        right_child = self._build_recursive(right_points)

        return KDNode(
            split_dim=split_dim,
            split_val=split_val,
            left=left_child,
            right=right_child,
        )

    def add(self, vec_id: int, vector: np.ndarray) -> None:
        pass

    def search(self, query: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        if self._root is None:
            return []

        query = np.asarray(query, dtype=np.float32).flatten()
        candidates: list[tuple[int, float]] = []

        self._search_recursive(
            node=self._root,
            query=query,
            top_k=top_k,
            candidates=candidates,
        )

        higher_better = HIGHER_IS_BETTER[self.metric]
        candidates.sort(key=lambda x: x[1], reverse=higher_better)
        top_candidates = candidates[:top_k]

        results = []
        for vec_id, score in top_candidates:
            results.append(
                SearchResult(
                    id=vec_id,
                    score=score,
                    metadata=self.store.get_metadata(vec_id),
                )
            )

        return results

    def _search_recursive(
        self,
        node: KDNode,
        query: np.ndarray,
        top_k: int,
        candidates: list[tuple[int, float]],
    ) -> None:
        if node.is_leaf:
            score = compute(
                query, node.vector.reshape(1, -1), self.metric
            )[0]
            candidates.append((node.vec_id, float(score)))
            return

        query_val = query[node.split_dim]
        diff = query_val - node.split_val

        if diff <= 0:
            near_child, far_child = node.left, node.right
        else:
            near_child, far_child = node.right, node.left

        self._search_recursive(near_child, query, top_k, candidates)

        # Pruning: skip far branch if splitting plane is farther than worst candidate
        should_prune = False
        if len(candidates) >= top_k:
            plane_dist = abs(diff)
            higher_better = HIGHER_IS_BETTER[self.metric]
            if higher_better:
                worst_score = min(c[1] for c in candidates)
                if self.metric == "euclidean":
                    should_prune = plane_dist > worst_score
            else:
                worst_score = max(c[1] for c in candidates)
                should_prune = plane_dist > worst_score

        if not should_prune:
            self._search_recursive(far_child, query, top_k, candidates)
