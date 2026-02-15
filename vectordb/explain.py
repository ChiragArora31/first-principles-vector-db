# Result explainability — per-dimension contribution analysis and HNSW path tracing.

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from vectordb.indexes.base import SearchResult
from vectordb.distance import HIGHER_IS_BETTER, MetricType


def explain_result(
    query: np.ndarray,
    result: SearchResult,
    result_vector: np.ndarray,
    metric: MetricType,
    all_results: Optional[list[SearchResult]] = None,
) -> dict[str, Any]:
    query = np.asarray(query, dtype=np.float32).flatten()
    result_vector = np.asarray(result_vector, dtype=np.float32).flatten()

    explanation: dict[str, Any] = {
        "id": result.id,
        "score": result.score,
        "metric": metric,
        "higher_is_better": HIGHER_IS_BETTER[metric],
    }

    if metric == "cosine":
        q_norm = np.linalg.norm(query) + 1e-10
        r_norm = np.linalg.norm(result_vector) + 1e-10
        q_unit = query / q_norm
        r_unit = result_vector / r_norm
        contributions = q_unit * r_unit
        explanation["dimension_contributions"] = contributions.tolist()
        explanation["top_contributing_dims"] = int(np.argmax(np.abs(contributions)))

    elif metric == "dot":
        contributions = query * result_vector
        explanation["dimension_contributions"] = contributions.tolist()
        explanation["top_contributing_dims"] = int(np.argmax(np.abs(contributions)))

    elif metric == "euclidean":
        diffs = query - result_vector
        explanation["dimension_diffs"] = diffs.tolist()
        explanation["dimension_squared_diffs"] = (diffs ** 2).tolist()
        explanation["largest_diff_dim"] = int(np.argmax(np.abs(diffs)))

    if all_results and len(all_results) > 0:
        rank = None
        for i, r in enumerate(all_results):
            if r.id == result.id:
                rank = i + 1
                break

        explanation["rank"] = rank

        if rank is not None and rank < len(all_results):
            next_result = all_results[rank]
            explanation["margin_to_next"] = abs(result.score - next_result.score)

    return explanation


def explain_hnsw_search(trace: Any) -> dict[str, Any]:
    if trace is None:
        return {"error": "No search trace available."}

    explanation: dict[str, Any] = {
        "entry_point": trace.entry_point,
        "max_layer": trace.max_layer,
        "total_distance_computations": trace.distance_computations,
        "layers_traversed": {},
    }

    for layer in sorted(trace.layers_visited.keys(), reverse=True):
        visits = trace.layers_visited[layer]
        explanation["layers_traversed"][layer] = {
            "nodes_visited": len(visits),
            "first_node": visits[0] if visits else None,
            "best_node": min(visits, key=lambda x: x[1]) if visits else None,
        }

    return explanation
