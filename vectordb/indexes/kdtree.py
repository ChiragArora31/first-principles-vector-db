# kd-tree index — binary space partition with max-variance split dimension
# build: O(N log N) — recursively split points at median of highest-variance dim
# search: O(log N) average, O(N) worst case in high dimensions (curse of dimensionality)
# recall: 100% — exact index, backtracking guarantees no neighbors are missed
# key insight: prune far subtree when split-plane distance > current worst candidate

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
        ids, vectors = self.store.get_all_ids(), self.store.get_all_vectors()
        if len(ids) == 0:
            self._root = None
            return
        self._root = self._build_recursive(list(zip(ids, vectors)))

    def _build_recursive(self, points: list[tuple[int, np.ndarray]]) -> KDNode:
        ### base case: single point becomes a leaf node
        if len(points) == 1:
            vid, vec = points[0]
            return KDNode(vec_id=vid, vector=vec.copy())

        ### pick split dimension = dimension with maximum variance
        # why variance? — splitting along the most spread-out axis maximizes the chance
        # that the split actually separates nearby points from far ones
        vecs = np.array([p[1] for p in points])
        split_dim = int(np.argmax(np.var(vecs, axis=0)))

        ### split at median — guarantees balanced tree → O(log N) depth
        points.sort(key=lambda p: p[1][split_dim])
        mid = len(points) // 2
        split_val = float(points[mid][1][split_dim])

        left_pts, right_pts = points[:mid], points[mid:]
        # edge case: all points have same value on split_dim → force at least 1 per side
        if len(left_pts) == 0:
            left_pts = [right_pts.pop(0)]
        if len(right_pts) == 0:
            right_pts = [left_pts.pop()]

        return KDNode(split_dim=split_dim, split_val=split_val,
                      left=self._build_recursive(left_pts),
                      right=self._build_recursive(right_pts))

    def add(self, vec_id: int, vector: np.ndarray) -> None:
        pass  # kd-tree is static — must rebuild after adding vectors

    def search(self, query: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        if self._root is None:
            return []
        query = np.asarray(query, dtype=np.float32).flatten()
        candidates: list[tuple[int, float]] = []

        self._search_recursive(self._root, query, top_k, candidates)

        ### sort candidates by score — O(k log k) where k = found candidates
        higher_better = HIGHER_IS_BETTER[self.metric]
        candidates.sort(key=lambda x: x[1], reverse=higher_better)
        return [SearchResult(id=vid, score=s, metadata=self.store.get_metadata(vid))
                for vid, s in candidates[:top_k]]

    def _search_recursive(self, node: KDNode, query: np.ndarray,
                          top_k: int, candidates: list[tuple[int, float]]) -> None:
        ### leaf node: compute exact distance and add to candidates — O(D)
        if node.is_leaf:
            score = compute(query, node.vector.reshape(1, -1), self.metric)[0]
            candidates.append((node.vec_id, float(score)))
            return

        ### decide which subtree to search first based on query position
        diff = query[node.split_dim] - node.split_val
        near, far = (node.left, node.right) if diff <= 0 else (node.right, node.left)

        ### always search the near subtree first — most likely to contain neighbors
        self._search_recursive(near, query, top_k, candidates)

        ### pruning: can we skip the far subtree entirely?
        # the split plane is |diff| away from the query along that dimension.
        # for euclidean: this 1D distance is a lower bound on the true distance to any
        #   point in the far subtree, so if it exceeds our worst candidate → safe to prune
        # for cosine/dot: coordinate-space distance ≠ similarity score, so we can't prune
        #   (plane_dist is in coordinate units, worst_score is in similarity units → incomparable)
        should_prune = False
        if len(candidates) >= top_k and not HIGHER_IS_BETTER[self.metric]:
            # only euclidean (lower-is-better) supports valid coordinate-space pruning
            plane_dist = abs(diff)
            worst_score = max(c[1] for c in candidates)
            should_prune = plane_dist > worst_score

        if not should_prune:
            self._search_recursive(far, query, top_k, candidates)
