import numpy as np
import pytest

from vectordb import VectorDB
from vectordb.indexes.hnsw import HNSWSearchTrace


class TestHNSWRecall:
    """HNSW is approximate — test that recall is acceptably high."""

    def test_high_recall_cosine(self):
        """Recall@10 should be ≥ 0.85 on random 128-D data."""
        np.random.seed(42)
        dim = 128
        n_vectors = 1000
        top_k = 10

        # Ground truth
        bf_db = VectorDB(index_type="brute_force", metric="cosine")
        hnsw_db = VectorDB(
            index_type="hnsw", metric="cosine",
            M=16, ef_construction=100, ef_search=50, seed=42,
        )

        vectors = np.random.randn(n_vectors, dim).astype(np.float32)
        for v in vectors:
            bf_db.add(v)
            hnsw_db.add(v)

        # Test recall over multiple queries
        recalls = []
        for _ in range(20):
            query = np.random.randn(dim).astype(np.float32)
            bf_ids = set(r.id for r in bf_db.search(query, top_k=top_k))
            hnsw_ids = set(r.id for r in hnsw_db.search(query, top_k=top_k))
            recall = len(bf_ids & hnsw_ids) / len(bf_ids)
            recalls.append(recall)

        avg_recall = sum(recalls) / len(recalls)
        assert avg_recall >= 0.85, f"Average recall {avg_recall:.3f} < 0.85"

    def test_high_recall_euclidean(self):
        """Recall should also be high for euclidean metric."""
        np.random.seed(7)
        dim = 32
        n_vectors = 500
        top_k = 10

        bf_db = VectorDB(index_type="brute_force", metric="euclidean")
        hnsw_db = VectorDB(
            index_type="hnsw", metric="euclidean",
            M=16, ef_construction=100, ef_search=50, seed=7,
        )

        vectors = np.random.randn(n_vectors, dim).astype(np.float32)
        for v in vectors:
            bf_db.add(v)
            hnsw_db.add(v)

        recalls = []
        for _ in range(10):
            query = np.random.randn(dim).astype(np.float32)
            bf_ids = set(r.id for r in bf_db.search(query, top_k=top_k))
            hnsw_ids = set(r.id for r in hnsw_db.search(query, top_k=top_k))
            recall = len(bf_ids & hnsw_ids) / len(bf_ids)
            recalls.append(recall)

        avg_recall = sum(recalls) / len(recalls)
        assert avg_recall >= 0.80, f"Average recall {avg_recall:.3f} < 0.80"


class TestHNSWSearchTrace:
    """Verify that search path tracing works for explainability."""

    def test_trace_is_recorded(self):
        """After a search, the trace should be non-empty."""
        np.random.seed(42)
        db = VectorDB(
            index_type="hnsw", metric="cosine",
            M=8, ef_construction=50, ef_search=20, seed=42,
        )
        for _ in range(100):
            db.add(np.random.randn(16))

        db.search(np.random.randn(16), top_k=5)

        trace = db.index.last_search_trace
        assert trace is not None
        assert isinstance(trace, HNSWSearchTrace)
        assert trace.entry_point is not None
        assert trace.distance_computations > 0

    def test_trace_has_layer_0(self):
        """Trace should always include layer 0 (where beam search happens)."""
        np.random.seed(42)
        db = VectorDB(
            index_type="hnsw", metric="cosine",
            M=8, ef_construction=50, ef_search=20, seed=42,
        )
        for _ in range(50):
            db.add(np.random.randn(8))

        db.search(np.random.randn(8), top_k=3)

        trace = db.index.last_search_trace
        assert 0 in trace.layers_visited
        assert len(trace.layers_visited[0]) > 0


class TestHNSWEdgeCases:
    def test_single_vector(self):
        db = VectorDB(index_type="hnsw", metric="cosine", M=4, seed=0)
        db.add([1.0, 0.0, 0.0], {"label": "only"})

        results = db.search([1.0, 0.0, 0.0], top_k=5)
        assert len(results) == 1
        assert results[0].metadata["label"] == "only"

    def test_two_vectors(self):
        db = VectorDB(index_type="hnsw", metric="cosine", M=4, seed=0)
        db.add([1.0, 0.0], {"label": "close"})
        db.add([0.0, 1.0], {"label": "far"})

        results = db.search([1.0, 0.0], top_k=2)
        assert len(results) == 2
        assert results[0].metadata["label"] == "close"

    def test_empty_database(self):
        db = VectorDB(index_type="hnsw", metric="cosine", M=4)
        results = db.search([1.0, 2.0, 3.0], top_k=5)
        assert results == []

    def test_exact_match_returns_first(self):
        """Searching for an existing vector should return it as top-1."""
        db = VectorDB(
            index_type="hnsw", metric="cosine", M=8, ef_search=50, seed=42,
        )
        db.add([1.0, 0.0, 0.0], {"label": "x"})
        db.add([0.0, 1.0, 0.0], {"label": "y"})
        db.add([0.0, 0.0, 1.0], {"label": "z"})

        results = db.search([1.0, 0.0, 0.0], top_k=1)
        assert results[0].metadata["label"] == "x"
        assert results[0].score == pytest.approx(1.0, abs=1e-5)


class TestHNSWEfSearchTuning:
    """Higher ef_search should give better recall."""

    def test_recall_increases_with_ef_search(self):
        np.random.seed(42)
        dim = 64
        n_vectors = 500
        top_k = 10

        bf_db = VectorDB(index_type="brute_force", metric="cosine")
        vectors = np.random.randn(n_vectors, dim).astype(np.float32)
        for v in vectors:
            bf_db.add(v)

        query = np.random.randn(dim).astype(np.float32)
        gt_ids = set(r.id for r in bf_db.search(query, top_k=top_k))

        recalls = []
        for ef in [10, 30, 100]:
            hnsw_db = VectorDB(
                index_type="hnsw", metric="cosine",
                M=16, ef_construction=100, ef_search=ef, seed=42,
            )
            for v in vectors:
                hnsw_db.add(v)

            hnsw_ids = set(r.id for r in hnsw_db.search(query, top_k=top_k))
            recall = len(hnsw_ids & gt_ids) / len(gt_ids)
            recalls.append(recall)

        # Recall should be non-decreasing
        for i in range(len(recalls) - 1):
            assert recalls[i] <= recalls[i + 1] + 0.05, (
                f"Recall decreased: {recalls}"
            )


class TestHNSWGraphStats:
    """Test graph introspection utilities."""

    def test_graph_stats(self):
        db = VectorDB(
            index_type="hnsw", metric="cosine",
            M=8, ef_construction=50, seed=42,
        )
        for _ in range(100):
            db.add(np.random.randn(16))

        stats = db.index.get_graph_stats()
        assert stats["total_nodes"] == 100
        assert stats["max_layer"] >= 0
        assert 0 in stats["nodes_per_layer"]
        assert stats["nodes_per_layer"][0] == 100  # all nodes at layer 0
