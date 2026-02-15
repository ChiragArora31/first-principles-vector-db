# HNSW — Hierarchical Navigable Small World graph index.
# Multi-layer skip-list graph with greedy descent + beam search at layer 0.

from __future__ import annotations

import math
import heapq
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from vectordb.indexes.base import BaseIndex, SearchResult
from vectordb.distance import compute, HIGHER_IS_BETTER, MetricType


@dataclass
class HNSWSearchTrace:
    layers_visited: dict[int, list[tuple[int, float]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    distance_computations: int = 0
    entry_point: Optional[int] = None
    max_layer: int = 0


class HNSWIndex(BaseIndex):

    def __init__(
        self,
        metric: MetricType = "cosine",
        M: int = 16,
        ef_construction: int = 100,
        ef_search: int = 50,
        seed: Optional[int] = None,
    ):
        super().__init__(metric)
        self._M = M
        self._M0 = 2 * M
        self._ef_construction = ef_construction
        self._ef_search = ef_search
        self._ml = 1.0 / math.log(M) if M > 1 else 1.0
        self._rng = np.random.RandomState(seed)

        self._graph: dict[int, dict[int, set[int]]] = defaultdict(
            lambda: defaultdict(set)
        )
        self._node_layers: dict[int, int] = {}
        self._entry_point: Optional[int] = None
        self._max_layer: int = -1
        self._vectors: dict[int, np.ndarray] = {}
        self._last_trace: Optional[HNSWSearchTrace] = None

    @property
    def M(self) -> int:
        return self._M

    @property
    def ef_search(self) -> int:
        return self._ef_search

    @ef_search.setter
    def ef_search(self, value: int) -> None:
        self._ef_search = value

    @property
    def last_search_trace(self) -> Optional[HNSWSearchTrace]:
        return self._last_trace

    def _random_level(self) -> int:
        r = self._rng.random()
        return int(-math.log(r) * self._ml)

    def _distance(self, vec_id_a: int, vec_id_b: int) -> float:
        va = self._vectors[vec_id_a]
        vb = self._vectors[vec_id_b]
        return float(compute(va, vb.reshape(1, -1), self.metric)[0])

    def _distance_to_query(self, query: np.ndarray, vec_id: int) -> float:
        v = self._vectors[vec_id]
        return float(compute(query, v.reshape(1, -1), self.metric)[0])

    def _is_closer(self, score_a: float, score_b: float) -> bool:
        if HIGHER_IS_BETTER[self.metric]:
            return score_a > score_b
        return score_a < score_b

    def _worst_score(self) -> float:
        if HIGHER_IS_BETTER[self.metric]:
            return float("-inf")
        return float("inf")

    def build(self) -> None:
        all_ids = self.store.get_all_ids()
        all_vectors = self.store.get_all_vectors()

        self._graph = defaultdict(lambda: defaultdict(set))
        self._node_layers = {}
        self._entry_point = None
        self._max_layer = -1
        self._vectors = {}

        for vec_id, vector in zip(all_ids, all_vectors):
            self._vectors[vec_id] = vector.copy()
            self._insert(vec_id)

    def add(self, vec_id: int, vector: np.ndarray) -> None:
        self._vectors[vec_id] = np.asarray(vector, dtype=np.float32).copy()
        self._insert(vec_id)

    def _insert(self, vec_id: int) -> None:
        node_layer = self._random_level()
        self._node_layers[vec_id] = node_layer

        if self._entry_point is None:
            self._entry_point = vec_id
            self._max_layer = node_layer
            for layer in range(node_layer + 1):
                self._graph[layer][vec_id] = set()
            return

        ep = self._entry_point

        # Greedy descent from top layer to node_layer + 1
        for layer in range(self._max_layer, node_layer, -1):
            if layer not in self._graph or ep not in self._graph[layer]:
                continue
            ep = self._greedy_closest(vec_id, ep, layer)

        # Beam search + connect at each layer from min(node_layer, max_layer) down to 0
        for layer in range(min(node_layer, self._max_layer), -1, -1):
            max_conn = self._M0 if layer == 0 else self._M
            candidates = self._search_layer(vec_id, ep, self._ef_construction, layer)
            neighbors = self._select_neighbors(vec_id, candidates, max_conn)

            self._graph[layer][vec_id] = set()
            for neighbor_id, _ in neighbors:
                self._graph[layer][vec_id].add(neighbor_id)
                self._graph[layer][neighbor_id].add(vec_id)

                if len(self._graph[layer][neighbor_id]) > max_conn:
                    self._prune_connections(neighbor_id, max_conn, layer)

            if candidates:
                ep = candidates[0][0]

        if node_layer > self._max_layer:
            self._entry_point = vec_id
            self._max_layer = node_layer

    def _greedy_closest(self, query_id: int, ep: int, layer: int) -> int:
        current = ep
        current_dist = self._distance(query_id, current)

        while True:
            improved = False
            neighbors = self._graph[layer].get(current, set())
            for neighbor in neighbors:
                d = self._distance(query_id, neighbor)
                if self._is_closer(d, current_dist):
                    current = neighbor
                    current_dist = d
                    improved = True
            if not improved:
                break

        return current

    def _search_layer(
        self,
        query_id: int,
        ep: int,
        ef: int,
        layer: int,
    ) -> list[tuple[int, float]]:
        ep_dist = self._distance(query_id, ep)
        higher_better = HIGHER_IS_BETTER[self.metric]

        visited = {ep}
        candidates = []
        results = []

        if higher_better:
            heapq.heappush(candidates, (-ep_dist, ep))
            heapq.heappush(results, (ep_dist, ep))
        else:
            heapq.heappush(candidates, (ep_dist, ep))
            heapq.heappush(results, (-ep_dist, ep))

        while candidates:
            if higher_better:
                c_neg_dist, c_id = heapq.heappop(candidates)
                c_dist = -c_neg_dist
                worst_r_dist = results[0][0]
                if c_dist < worst_r_dist:
                    break
            else:
                c_dist, c_id = heapq.heappop(candidates)
                worst_r_neg_dist = results[0][0]
                worst_r_dist = -worst_r_neg_dist
                if c_dist > worst_r_dist:
                    break

            for neighbor in self._graph[layer].get(c_id, set()):
                if neighbor in visited:
                    continue
                visited.add(neighbor)

                d = self._distance(query_id, neighbor)

                if higher_better:
                    worst_r_dist = results[0][0]
                    if d > worst_r_dist or len(results) < ef:
                        heapq.heappush(candidates, (-d, neighbor))
                        heapq.heappush(results, (d, neighbor))
                        if len(results) > ef:
                            heapq.heappop(results)
                else:
                    worst_r_neg_dist = results[0][0]
                    worst_r_dist = -worst_r_neg_dist
                    if d < worst_r_dist or len(results) < ef:
                        heapq.heappush(candidates, (d, neighbor))
                        heapq.heappush(results, (-d, neighbor))
                        if len(results) > ef:
                            heapq.heappop(results)

        if higher_better:
            return [(nid, dist) for dist, nid in sorted(results, reverse=True)]
        else:
            return [(nid, -neg_dist) for neg_dist, nid in sorted(results, reverse=True)]

    def _search_layer_query(
        self,
        query: np.ndarray,
        ep: int,
        ef: int,
        layer: int,
        trace: Optional[HNSWSearchTrace] = None,
    ) -> list[tuple[int, float]]:
        ep_dist = self._distance_to_query(query, ep)
        if trace:
            trace.distance_computations += 1
            trace.layers_visited[layer].append((ep, ep_dist))

        higher_better = HIGHER_IS_BETTER[self.metric]
        visited = {ep}
        candidates = []
        results = []

        if higher_better:
            heapq.heappush(candidates, (-ep_dist, ep))
            heapq.heappush(results, (ep_dist, ep))
        else:
            heapq.heappush(candidates, (ep_dist, ep))
            heapq.heappush(results, (-ep_dist, ep))

        while candidates:
            if higher_better:
                c_neg_dist, c_id = heapq.heappop(candidates)
                c_dist = -c_neg_dist
                worst_r_dist = results[0][0]
                if c_dist < worst_r_dist:
                    break
            else:
                c_dist, c_id = heapq.heappop(candidates)
                worst_r_dist = -results[0][0]
                if c_dist > worst_r_dist:
                    break

            for neighbor in self._graph[layer].get(c_id, set()):
                if neighbor in visited:
                    continue
                visited.add(neighbor)

                d = self._distance_to_query(query, neighbor)
                if trace:
                    trace.distance_computations += 1
                    trace.layers_visited[layer].append((neighbor, d))

                if higher_better:
                    worst_r_dist = results[0][0]
                    if d > worst_r_dist or len(results) < ef:
                        heapq.heappush(candidates, (-d, neighbor))
                        heapq.heappush(results, (d, neighbor))
                        if len(results) > ef:
                            heapq.heappop(results)
                else:
                    worst_r_dist = -results[0][0]
                    if d < worst_r_dist or len(results) < ef:
                        heapq.heappush(candidates, (d, neighbor))
                        heapq.heappush(results, (-d, neighbor))
                        if len(results) > ef:
                            heapq.heappop(results)

        if higher_better:
            return [(nid, dist) for dist, nid in sorted(results, reverse=True)]
        else:
            return [(nid, -neg_dist) for neg_dist, nid in sorted(results, reverse=True)]

    def _select_neighbors(
        self,
        query_id: int,
        candidates: list[tuple[int, float]],
        max_count: int,
    ) -> list[tuple[int, float]]:
        return candidates[:max_count]

    def _prune_connections(self, node_id: int, max_conn: int, layer: int) -> None:
        neighbors = self._graph[layer][node_id]
        if len(neighbors) <= max_conn:
            return

        scored = []
        for nid in neighbors:
            d = self._distance(node_id, nid)
            scored.append((nid, d))

        higher_better = HIGHER_IS_BETTER[self.metric]
        scored.sort(key=lambda x: x[1], reverse=higher_better)
        self._graph[layer][node_id] = set(nid for nid, _ in scored[:max_conn])

    def search(self, query: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        if self._entry_point is None:
            self._last_trace = None
            return []

        query = np.asarray(query, dtype=np.float32).flatten()

        trace = HNSWSearchTrace(
            entry_point=self._entry_point,
            max_layer=self._max_layer,
        )

        ep = self._entry_point

        # Greedy descent through upper layers
        for layer in range(self._max_layer, 0, -1):
            if layer not in self._graph or ep not in self._graph[layer]:
                continue

            current = ep
            current_dist = self._distance_to_query(query, current)
            trace.distance_computations += 1
            trace.layers_visited[layer].append((current, current_dist))

            improved = True
            while improved:
                improved = False
                for neighbor in self._graph[layer].get(current, set()):
                    d = self._distance_to_query(query, neighbor)
                    trace.distance_computations += 1
                    trace.layers_visited[layer].append((neighbor, d))

                    if self._is_closer(d, current_dist):
                        current = neighbor
                        current_dist = d
                        improved = True

            ep = current

        # Beam search at layer 0
        ef = max(self._ef_search, top_k)
        results_layer0 = self._search_layer_query(query, ep, ef, layer=0, trace=trace)
        self._last_trace = trace

        top_results = results_layer0[:top_k]
        results = []
        for vec_id, score in top_results:
            results.append(
                SearchResult(
                    id=vec_id,
                    score=score,
                    metadata=self.store.get_metadata(vec_id),
                )
            )

        return results

    def get_graph_stats(self) -> dict:
        stats = {
            "max_layer": self._max_layer,
            "entry_point": self._entry_point,
            "total_nodes": len(self._node_layers),
            "nodes_per_layer": {},
            "avg_connections_per_layer": {},
        }

        for layer in range(self._max_layer + 1):
            nodes_at_layer = self._graph[layer]
            n = len(nodes_at_layer)
            stats["nodes_per_layer"][layer] = n
            if n > 0:
                avg_conn = sum(
                    len(neighbors) for neighbors in nodes_at_layer.values()
                ) / n
                stats["avg_connections_per_layer"][layer] = round(avg_conn, 2)

        return stats

    def __repr__(self) -> str:
        n = len(self._node_layers)
        return (
            f"HNSWIndex(metric={self.metric!r}, vectors={n}, "
            f"M={self._M}, ef_search={self._ef_search}, "
            f"layers={self._max_layer + 1})"
        )
