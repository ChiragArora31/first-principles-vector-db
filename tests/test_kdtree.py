import numpy as np
import pytest

from vectordb import VectorDB


class TestKDTreeExactness:
    """KD-Tree is an exact index — its results MUST match brute-force."""

    def test_matches_brute_force_cosine(self):
        """Top-k results should be identical to brute-force for cosine."""
        np.random.seed(42)
        dim, n_vectors, top_k = 8, 100, 5

        # Build brute-force DB
        bf_db = VectorDB(index_type="brute_force", metric="cosine")
        kd_db = VectorDB(index_type="kdtree", metric="cosine")

        vectors = np.random.randn(n_vectors, dim).astype(np.float32)
        for v in vectors:
            bf_db.add(v)
            kd_db.add(v)

        kd_db.build_index()

        # Query
        query = np.random.randn(dim).astype(np.float32)
        bf_results = bf_db.search(query, top_k=top_k)
        kd_results = kd_db.search(query, top_k=top_k)

        # Compare IDs
        bf_ids = [r.id for r in bf_results]
        kd_ids = [r.id for r in kd_results]
        assert bf_ids == kd_ids, (
            f"Brute-force IDs: {bf_ids}, KD-Tree IDs: {kd_ids}"
        )

    def test_matches_brute_force_euclidean(self):
        """Top-k results should match brute-force for euclidean."""
        np.random.seed(123)
        dim, n_vectors, top_k = 4, 50, 3

        bf_db = VectorDB(index_type="brute_force", metric="euclidean")
        kd_db = VectorDB(index_type="kdtree", metric="euclidean")

        vectors = np.random.randn(n_vectors, dim).astype(np.float32)
        for v in vectors:
            bf_db.add(v)
            kd_db.add(v)

        kd_db.build_index()

        query = np.random.randn(dim).astype(np.float32)
        bf_results = bf_db.search(query, top_k=top_k)
        kd_results = kd_db.search(query, top_k=top_k)

        bf_ids = [r.id for r in bf_results]
        kd_ids = [r.id for r in kd_results]
        assert bf_ids == kd_ids

    def test_matches_brute_force_dot(self):
        """Top-k results should match brute-force for dot product."""
        np.random.seed(7)
        dim, n_vectors, top_k = 6, 80, 5

        bf_db = VectorDB(index_type="brute_force", metric="dot")
        kd_db = VectorDB(index_type="kdtree", metric="dot")

        vectors = np.random.randn(n_vectors, dim).astype(np.float32)
        for v in vectors:
            bf_db.add(v)
            kd_db.add(v)

        kd_db.build_index()

        query = np.random.randn(dim).astype(np.float32)
        bf_results = bf_db.search(query, top_k=top_k)
        kd_results = kd_db.search(query, top_k=top_k)

        bf_ids = [r.id for r in bf_results]
        kd_ids = [r.id for r in kd_results]
        assert bf_ids == kd_ids


class TestKDTreeEdgeCases:
    def test_single_vector(self):
        """Should work with a single vector in the database."""
        db = VectorDB(index_type="kdtree", metric="cosine")
        db.add([1.0, 0.0, 0.0], {"label": "only"})
        db.build_index()

        results = db.search([1.0, 0.0, 0.0], top_k=5)
        assert len(results) == 1
        assert results[0].metadata["label"] == "only"

    def test_two_vectors(self):
        """Should correctly rank two vectors."""
        db = VectorDB(index_type="kdtree", metric="cosine")
        db.add([1.0, 0.0], {"label": "close"})
        db.add([0.0, 1.0], {"label": "far"})
        db.build_index()

        results = db.search([1.0, 0.0], top_k=2)
        assert results[0].metadata["label"] == "close"
        assert results[1].metadata["label"] == "far"

    def test_empty_database(self):
        """Should return empty list for empty database."""
        db = VectorDB(index_type="kdtree", metric="cosine")
        db.build_index()
        results = db.search([1.0, 2.0, 3.0], top_k=5)
        assert results == []

    def test_duplicate_vectors(self):
        """Should handle duplicate vectors without crashing."""
        db = VectorDB(index_type="kdtree", metric="cosine")
        for i in range(10):
            db.add([1.0, 0.0, 0.0], {"i": i})
        db.build_index()

        results = db.search([1.0, 0.0, 0.0], top_k=5)
        assert len(results) == 5
        # All should have similarity 1.0
        for r in results:
            assert r.score == pytest.approx(1.0, abs=1e-5)

    def test_metadata_preserved(self):
        """Metadata should be correctly returned in search results."""
        db = VectorDB(index_type="kdtree", metric="euclidean")
        db.add([0.0, 0.0], {"name": "origin"})
        db.add([1.0, 0.0], {"name": "east"})
        db.add([0.0, 1.0], {"name": "north"})
        db.build_index()

        results = db.search([0.0, 0.0], top_k=1)
        assert results[0].metadata["name"] == "origin"
        assert results[0].score == pytest.approx(0.0, abs=1e-5)


class TestKDTreeBatch:
    def test_multiple_queries_consistent(self):
        """Multiple queries should each return correct results."""
        np.random.seed(42)
        db = VectorDB(index_type="kdtree", metric="cosine")
        bf_db = VectorDB(index_type="brute_force", metric="cosine")

        dim = 8
        for _ in range(50):
            v = np.random.randn(dim)
            db.add(v.tolist())
            bf_db.add(v.tolist())

        db.build_index()

        # Run 10 different queries, each should match brute-force
        for _ in range(10):
            query = np.random.randn(dim)
            kd_results = db.search(query, top_k=3)
            bf_results = bf_db.search(query, top_k=3)
            assert [r.id for r in kd_results] == [r.id for r in bf_results]
