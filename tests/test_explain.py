import numpy as np
import pytest

from vectordb import VectorDB
from vectordb.explain import explain_result, explain_hnsw_search
from vectordb.indexes.base import SearchResult


class TestExplainResult:
    def test_cosine_explanation(self):
        db = VectorDB(index_type="brute_force", metric="cosine")
        db.add([1.0, 0.0, 0.0], {"label": "x"})
        db.add([0.0, 1.0, 0.0], {"label": "y"})
        db.add([0.0, 0.0, 1.0], {"label": "z"})

        query = np.array([1.0, 0.0, 0.0])
        results = db.search(query, top_k=3)

        vec, _ = db.get(results[0].id)
        explanation = explain_result(query, results[0], vec, "cosine", results)

        assert explanation["score"] == pytest.approx(1.0, abs=1e-5)
        assert explanation["metric"] == "cosine"
        assert explanation["higher_is_better"] is True
        assert explanation["rank"] == 1
        assert "dimension_contributions" in explanation
        assert "top_contributing_dims" in explanation

    def test_euclidean_explanation(self):
        db = VectorDB(index_type="brute_force", metric="euclidean")
        db.add([1.0, 2.0], {"label": "a"})
        db.add([3.0, 4.0], {"label": "b"})

        query = np.array([1.0, 2.0])
        results = db.search(query, top_k=2)

        vec, _ = db.get(results[0].id)
        explanation = explain_result(query, results[0], vec, "euclidean", results)

        assert explanation["score"] == pytest.approx(0.0, abs=1e-5)
        assert "dimension_diffs" in explanation
        assert "largest_diff_dim" in explanation
        assert explanation["rank"] == 1
        assert "margin_to_next" in explanation

    def test_dot_explanation(self):
        db = VectorDB(index_type="brute_force", metric="dot")
        db.add([1.0, 0.0])
        db.add([0.0, 1.0])

        query = np.array([1.0, 0.0])
        results = db.search(query, top_k=2)

        vec, _ = db.get(results[0].id)
        explanation = explain_result(query, results[0], vec, "dot")

        assert explanation["score"] == pytest.approx(1.0, abs=1e-5)
        assert "dimension_contributions" in explanation


class TestExplainHNSW:
    def test_hnsw_path_explanation(self):
        np.random.seed(42)
        db = VectorDB(
            index_type="hnsw", metric="cosine",
            M=8, ef_construction=50, ef_search=20, seed=42,
        )
        for _ in range(50):
            db.add(np.random.randn(8))

        db.search(np.random.randn(8), top_k=5)

        trace = db.index.last_search_trace
        explanation = explain_hnsw_search(trace)

        assert explanation["entry_point"] is not None
        assert explanation["total_distance_computations"] > 0
        assert 0 in explanation["layers_traversed"]
        assert explanation["layers_traversed"][0]["nodes_visited"] > 0

    def test_no_trace(self):
        explanation = explain_hnsw_search(None)
        assert "error" in explanation
