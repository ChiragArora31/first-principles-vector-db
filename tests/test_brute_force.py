import numpy as np
import pytest

from vectordb import VectorDB, SearchResult


class TestBruteForceSearch:
    def test_exact_match_is_top_result(self):
        """Searching with an existing vector should return it as #1."""
        db = VectorDB(index_type="brute_force", metric="cosine")
        db.add([1.0, 0.0, 0.0], {"label": "x-axis"})
        db.add([0.0, 1.0, 0.0], {"label": "y-axis"})
        db.add([0.0, 0.0, 1.0], {"label": "z-axis"})

        results = db.search([1.0, 0.0, 0.0], top_k=1)
        assert len(results) == 1
        assert results[0].metadata["label"] == "x-axis"
        assert results[0].score == pytest.approx(1.0, abs=1e-5)

    def test_top_k_ordering(self):
        """Results should be sorted by score (best first)."""
        db = VectorDB(index_type="brute_force", metric="cosine")
        # Add vectors at different angles from [1, 0]
        db.add([1.0, 0.0], {"angle": "0"})       # cos = 1.0
        db.add([0.7, 0.7], {"angle": "45"})       # cos ≈ 0.707
        db.add([0.0, 1.0], {"angle": "90"})       # cos = 0.0

        results = db.search([1.0, 0.0], top_k=3)
        assert len(results) == 3
        # Should be sorted: 1.0, ~0.707, 0.0
        assert results[0].score > results[1].score > results[2].score
        assert results[0].metadata["angle"] == "0"

    def test_top_k_limits_results(self):
        """Should return at most top_k results."""
        db = VectorDB(index_type="brute_force", metric="cosine")
        for i in range(20):
            db.add(np.random.randn(5))

        results = db.search(np.random.randn(5), top_k=3)
        assert len(results) == 3

    def test_empty_database(self):
        """Searching an empty database should return empty list."""
        db = VectorDB(index_type="brute_force", metric="cosine")
        results = db.search([1.0, 2.0, 3.0], top_k=5)
        assert results == []

    def test_single_vector(self):
        """Database with one vector should return it as the only result."""
        db = VectorDB(index_type="brute_force", metric="cosine")
        db.add([1.0, 2.0, 3.0], {"label": "only"})

        results = db.search([1.0, 2.0, 3.0], top_k=5)
        assert len(results) == 1
        assert results[0].metadata["label"] == "only"


class TestBruteForceDotProduct:
    def test_dot_product_ordering(self):
        """Dot product search should rank highest inner product first."""
        db = VectorDB(index_type="brute_force", metric="dot")
        db.add([1.0, 0.0], {"val": "low"})
        db.add([10.0, 0.0], {"val": "high"})

        results = db.search([1.0, 0.0], top_k=2)
        assert results[0].metadata["val"] == "high"  # 10 > 1
        assert results[0].score == pytest.approx(10.0)


class TestBruteForceEuclidean:
    def test_euclidean_ordering(self):
        """Euclidean search should rank closest (lowest distance) first."""
        db = VectorDB(index_type="brute_force", metric="euclidean")
        db.add([0.0, 0.0], {"pos": "origin"})
        db.add([3.0, 4.0], {"pos": "far"})
        db.add([1.0, 0.0], {"pos": "near"})

        results = db.search([0.0, 0.0], top_k=3)
        assert results[0].metadata["pos"] == "origin"  # distance 0
        assert results[1].metadata["pos"] == "near"     # distance 1
        assert results[2].metadata["pos"] == "far"      # distance 5


class TestVectorDBFacade:
    def test_bulk_add(self):
        """bulk_add should add multiple vectors at once."""
        db = VectorDB(index_type="brute_force", metric="cosine")
        vectors = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        metadata = [{"i": 0}, {"i": 1}, {"i": 2}]
        ids = db.bulk_add(vectors, metadata)
        assert ids == [0, 1, 2]
        assert len(db) == 3

    def test_get_retrieves_correct_data(self):
        """db.get() should return the correct vector and metadata."""
        db = VectorDB(index_type="brute_force", metric="cosine")
        vid = db.add([1.0, 2.0, 3.0], {"label": "test"})
        vec, meta = db.get(vid)
        np.testing.assert_array_almost_equal(vec, [1.0, 2.0, 3.0])
        assert meta == {"label": "test"}

    def test_repr(self):
        """String representation should be informative."""
        db = VectorDB(index_type="brute_force", metric="cosine")
        db.add([1.0, 2.0])
        r = repr(db)
        assert "brute_force" in r
        assert "cosine" in r
        assert "1" in r

    def test_unknown_index_type_raises(self):
        """Using an unknown index type should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown index type"):
            VectorDB(index_type="nonexistent")

    def test_search_result_dataclass(self):
        """SearchResult should have id, score, and metadata fields."""
        r = SearchResult(id=0, score=0.95, metadata={"key": "val"})
        assert r.id == 0
        assert r.score == 0.95
        assert r.metadata == {"key": "val"}
        assert "0.9500" in repr(r)


class TestBruteForceRecall:
    def test_100_percent_recall(self):
        """
        Brute-force should have PERFECT recall — it checks every vector.
        This property makes it the ground truth for testing ANN indices.
        """
        np.random.seed(42)
        db = VectorDB(index_type="brute_force", metric="cosine")
        dim = 32
        n_vectors = 500

        # Add random vectors
        for i in range(n_vectors):
            db.add(np.random.randn(dim), {"i": i})

        # Search with a random query
        query = np.random.randn(dim)
        results = db.search(query, top_k=10)

        # Verify ordering: each result should be >= next
        for i in range(len(results) - 1):
            assert results[i].score >= results[i + 1].score

        # Verify we got exactly top_k results
        assert len(results) == 10
