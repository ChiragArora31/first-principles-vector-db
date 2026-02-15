# HNSW — Hierarchical Navigable Small World graph index
# idea: multi-layer skip-list graph. upper layers = long-range express links,
# layer 0 = dense local graph. search starts coarse (top) and refines down (bottom).
#
# build: O(N × log N × ef_construction) — each insert does greedy descent + beam search
# search: O(log N × ef_search × M) — greedy descent through ~log N layers, beam at layer 0
# recall: tunable via ef_search — higher ef = more exploration = better recall
# space: O(N × M) edges — each node stores up to M neighbors per layer (2M at layer 0)
#
# key parameters:
#   M             = max edges per node per layer (M0 = 2M at layer 0 for denser local graph)
#   ef_construction = beam width when building — controls graph quality
#   ef_search     = beam width when querying — controls recall/speed tradeoff
#   ml = 1/ln(M)  — level multiplier, P(level=L) ∝ exp(-L/ml)

from __future__ import annotations

import math, heapq
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from vectordb.indexes.base import BaseIndex, SearchResult
from vectordb.distance import compute, HIGHER_IS_BETTER, MetricType


@dataclass
class HNSWSearchTrace:
    layers_visited: dict[int, list[tuple[int, float]]] = field(default_factory=lambda: defaultdict(list))
    distance_computations: int = 0
    entry_point: Optional[int] = None
    max_layer: int = 0


class HNSWIndex(BaseIndex):

    def __init__(self, metric: MetricType = "cosine", M: int = 16,
                 ef_construction: int = 100, ef_search: int = 50, seed: Optional[int] = None):
        super().__init__(metric)
        self._M = M
        self._M0 = 2 * M                  # layer 0 gets 2× connections — beam search lives here
        self._ef_construction = ef_construction
        self._ef_search = ef_search
        self._ml = 1.0 / math.log(M) if M > 1 else 1.0
        self._rng = np.random.RandomState(seed)

        # graph[layer][node_id] = set of neighbor IDs
        self._graph: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
        self._node_layers: dict[int, int] = {}     # node_id → max layer assigned
        self._entry_point: Optional[int] = None
        self._max_layer: int = -1
        self._vectors: dict[int, np.ndarray] = {}  # local copy for O(1) distance lookups
        self._last_trace: Optional[HNSWSearchTrace] = None

    @property
    def M(self) -> int: return self._M

    @property
    def ef_search(self) -> int: return self._ef_search

    @ef_search.setter
    def ef_search(self, val: int) -> None: self._ef_search = val

    @property
    def last_search_trace(self) -> Optional[HNSWSearchTrace]: return self._last_trace

    # ── core helpers ──────────────────────────────────────────────────────────

    def _random_level(self) -> int:
        # draw from geometric distribution: P(level=L) ∝ exp(-L/ml)
        # most nodes land at layer 0, exponentially fewer at higher layers
        return int(-math.log(self._rng.random()) * self._ml)

    def _dist(self, id_a: int, id_b: int) -> float:
        return float(compute(self._vectors[id_a], self._vectors[id_b].reshape(1, -1), self.metric)[0])

    def _dist_to_query(self, query: np.ndarray, vid: int) -> float:
        return float(compute(query, self._vectors[vid].reshape(1, -1), self.metric)[0])

    def _is_closer(self, a: float, b: float) -> bool:
        return a > b if HIGHER_IS_BETTER[self.metric] else a < b

    # ── build & insert ────────────────────────────────────────────────────────

    def build(self) -> None:
        ids, vectors = self.store.get_all_ids(), self.store.get_all_vectors()
        self._graph = defaultdict(lambda: defaultdict(set))
        self._node_layers, self._entry_point, self._max_layer, self._vectors = {}, None, -1, {}
        for vid, vec in zip(ids, vectors):
            self._vectors[vid] = vec.copy()
            self._insert(vid)

    def add(self, vec_id: int, vector: np.ndarray) -> None:
        self._vectors[vec_id] = np.asarray(vector, dtype=np.float32).copy()
        self._insert(vec_id)

    def _insert(self, vec_id: int) -> None:
        node_layer = self._random_level()
        self._node_layers[vec_id] = node_layer

        ### first node — just create empty adjacency lists at each assigned layer
        if self._entry_point is None:
            self._entry_point = vec_id
            self._max_layer = node_layer
            for l in range(node_layer + 1):
                self._graph[l][vec_id] = set()
            return

        ep = self._entry_point

        ### phase 1: greedy descent from top layer to node_layer + 1
        # only navigating, not connecting — take big coarse jumps first
        for layer in range(self._max_layer, node_layer, -1):
            if layer not in self._graph or ep not in self._graph[layer]:
                continue
            ep = self._greedy_closest(vec_id, ep, layer)

        ### phase 2: beam search + bidirectional connect at layers [node_layer ... 0]
        # at each layer: find ef_construction nearest neighbors, keep top M
        for layer in range(min(node_layer, self._max_layer), -1, -1):
            max_conn = self._M0 if layer == 0 else self._M
            candidates = self._search_layer(vec_id, ep, self._ef_construction, layer)
            neighbors = candidates[:max_conn]  # simple truncation = heuristic neighbor selection

            self._graph[layer][vec_id] = set()
            for nid, _ in neighbors:
                # bidirectional edges — graph is undirected at each layer
                self._graph[layer][vec_id].add(nid)
                self._graph[layer][nid].add(vec_id)
                # if neighbor now exceeds degree limit — prune its weakest edges
                if len(self._graph[layer][nid]) > max_conn:
                    self._prune(nid, max_conn, layer)

            if candidates:
                ep = candidates[0][0]

        ### if this node is the tallest so far — it becomes the new global entry point
        if node_layer > self._max_layer:
            self._entry_point = vec_id
            self._max_layer = node_layer

    # ── graph navigation ──────────────────────────────────────────────────────

    def _greedy_closest(self, qid: int, ep: int, layer: int) -> int:
        # greedy walk: keep moving to closest neighbor until local minimum
        # time: O(diameter × M) per layer — diameter ≈ O(log N) in small-world graphs
        cur, cur_d = ep, self._dist(qid, ep)
        while True:
            improved = False
            for nbr in self._graph[layer].get(cur, set()):
                d = self._dist(qid, nbr)
                if self._is_closer(d, cur_d):
                    cur, cur_d, improved = nbr, d, True
            if not improved:
                break
        return cur

    def _search_layer(self, qid: int, ep: int, ef: int, layer: int) -> list[tuple[int, float]]:
        # beam search with width=ef during index construction
        # two heaps: candidates (best-first to explore) + results (worst-first to evict)
        # time: O(ef × M × log ef) — each of ~ef×M neighbors checked, heap ops are O(log ef)
        ep_dist = self._dist(qid, ep)
        hb = HIGHER_IS_BETTER[self.metric]
        visited = {ep}
        # heap strategy: python heapq is a min-heap
        # for higher-is-better: candidates stores -score (pop smallest = most negative = highest score)
        #                       results stores +score (pop smallest = lowest score = worst result)
        # for lower-is-better:  candidates stores +dist (pop smallest = closest = best candidate)
        #                       results stores -dist (pop smallest = most negative = farthest = worst)
        cands = [(-ep_dist, ep)] if hb else [(ep_dist, ep)]
        res = [(ep_dist, ep)] if hb else [(-ep_dist, ep)]

        while cands:
            if hb:
                neg_cd, c_id = heapq.heappop(cands)
                c_dist = -neg_cd
                if c_dist < res[0][0]:
                    break  # best remaining candidate is worse than our worst result → done
            else:
                c_dist, c_id = heapq.heappop(cands)
                if c_dist > -res[0][0]:
                    break

            for nbr in self._graph[layer].get(c_id, set()):
                if nbr in visited:
                    continue
                visited.add(nbr)
                d = self._dist(qid, nbr)

                if hb:
                    if d > res[0][0] or len(res) < ef:
                        heapq.heappush(cands, (-d, nbr))
                        heapq.heappush(res, (d, nbr))
                        if len(res) > ef:
                            heapq.heappop(res)  # evict worst result to maintain beam width
                else:
                    if d < -res[0][0] or len(res) < ef:
                        heapq.heappush(cands, (d, nbr))
                        heapq.heappush(res, (-d, nbr))
                        if len(res) > ef:
                            heapq.heappop(res)

        ### sort results best-first and return as (node_id, score) pairs
        if hb:
            return [(nid, dist) for dist, nid in sorted(res, reverse=True)]
        else:
            return [(nid, -neg_d) for neg_d, nid in sorted(res, reverse=True)]

    def _search_layer_query(self, query: np.ndarray, ep: int, ef: int, layer: int,
                            trace: Optional[HNSWSearchTrace] = None) -> list[tuple[int, float]]:
        # same beam search but for an external query vector (not yet in the graph)
        # identical algorithm to _search_layer, but uses _dist_to_query instead of _dist
        ep_dist = self._dist_to_query(query, ep)
        if trace:
            trace.distance_computations += 1
            trace.layers_visited[layer].append((ep, ep_dist))

        hb = HIGHER_IS_BETTER[self.metric]
        visited = {ep}
        cands = [(-ep_dist, ep)] if hb else [(ep_dist, ep)]
        res = [(ep_dist, ep)] if hb else [(-ep_dist, ep)]

        while cands:
            if hb:
                neg_cd, c_id = heapq.heappop(cands)
                c_dist = -neg_cd
                if c_dist < res[0][0]:
                    break
            else:
                c_dist, c_id = heapq.heappop(cands)
                if c_dist > -res[0][0]:
                    break

            for nbr in self._graph[layer].get(c_id, set()):
                if nbr in visited:
                    continue
                visited.add(nbr)
                d = self._dist_to_query(query, nbr)
                if trace:
                    trace.distance_computations += 1
                    trace.layers_visited[layer].append((nbr, d))

                if hb:
                    if d > res[0][0] or len(res) < ef:
                        heapq.heappush(cands, (-d, nbr))
                        heapq.heappush(res, (d, nbr))
                        if len(res) > ef:
                            heapq.heappop(res)
                else:
                    if d < -res[0][0] or len(res) < ef:
                        heapq.heappush(cands, (d, nbr))
                        heapq.heappush(res, (-d, nbr))
                        if len(res) > ef:
                            heapq.heappop(res)

        if hb:
            return [(nid, dist) for dist, nid in sorted(res, reverse=True)]
        else:
            return [(nid, -neg_d) for neg_d, nid in sorted(res, reverse=True)]

    def _prune(self, node_id: int, max_conn: int, layer: int) -> None:
        # keep only the max_conn closest neighbors — drop weakest edges
        neighbors = self._graph[layer][node_id]
        if len(neighbors) <= max_conn:
            return
        scored = [(nid, self._dist(node_id, nid)) for nid in neighbors]
        scored.sort(key=lambda x: x[1], reverse=HIGHER_IS_BETTER[self.metric])
        self._graph[layer][node_id] = set(nid for nid, _ in scored[:max_conn])

    # ── search ────────────────────────────────────────────────────────────────

    def search(self, query: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        if self._entry_point is None:
            self._last_trace = None
            return []
        query = np.asarray(query, dtype=np.float32).flatten()
        trace = HNSWSearchTrace(entry_point=self._entry_point, max_layer=self._max_layer)
        ep = self._entry_point

        ### phase 1: greedy descent through upper layers (coarse-to-fine navigation)
        # each layer has exponentially fewer nodes — like express highway → service road
        # time: O(max_layer × M) ≈ O(log N × M), since max_layer ≈ log(N)/ln(M)
        for layer in range(self._max_layer, 0, -1):
            if layer not in self._graph or ep not in self._graph[layer]:
                continue
            cur, cur_d = ep, self._dist_to_query(query, ep)
            trace.distance_computations += 1
            trace.layers_visited[layer].append((cur, cur_d))

            improved = True
            while improved:
                improved = False
                for nbr in self._graph[layer].get(cur, set()):
                    d = self._dist_to_query(query, nbr)
                    trace.distance_computations += 1
                    trace.layers_visited[layer].append((nbr, d))
                    if self._is_closer(d, cur_d):
                        cur, cur_d, improved = nbr, d, True
            ep = cur

        ### phase 2: beam search at layer 0 — the dense fine-grained graph
        # ef = max(ef_search, top_k) ensures we explore enough candidates
        # time: O(ef_search × M0 × log ef_search)
        ef = max(self._ef_search, top_k)
        layer0_results = self._search_layer_query(query, ep, ef, layer=0, trace=trace)
        self._last_trace = trace

        ### phase 3: extract top-k from beam search results
        return [SearchResult(id=vid, score=s, metadata=self.store.get_metadata(vid))
                for vid, s in layer0_results[:top_k]]

    # ── introspection ─────────────────────────────────────────────────────────

    def get_graph_stats(self) -> dict:
        stats = {"max_layer": self._max_layer, "entry_point": self._entry_point,
                 "total_nodes": len(self._node_layers), "nodes_per_layer": {},
                 "avg_connections_per_layer": {}}
        for layer in range(self._max_layer + 1):
            nodes = self._graph[layer]
            n = len(nodes)
            stats["nodes_per_layer"][layer] = n
            if n > 0:
                stats["avg_connections_per_layer"][layer] = round(
                    sum(len(nbrs) for nbrs in nodes.values()) / n, 2)
        return stats

    def __repr__(self) -> str:
        n = len(self._node_layers)
        return (f"HNSWIndex(metric={self.metric!r}, vectors={n}, "
                f"M={self._M}, ef_search={self._ef_search}, layers={self._max_layer + 1})")
