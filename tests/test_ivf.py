import numpy as np
import pytest

from vectordb import VectorDB
from vectordb.indexes.ivf import kmeans


class TestKMeans:
    """Test the from-scratch k-means implementation."""

    def test_convergence(self):
        """K-means should converge on well-separated clusters."""
        np.random.seed(42)
        # Create 3 well-separated clusters
        c1 = np.random.randn(50, 2) + np.array([10, 10])
        c2 = np.random.randn(50, 2) + np.array([-10, -10])
        c3 = np.random.randn(50, 2) + np.array([10, -10])
        vectors = np.vstack([c1, c2, c3]).astype(np.float32)

        centroids, assignments = kmeans(vectors, n_clusters=3, seed=42)

        assert centroids.shape == (3, 2)
        assert len(assignments) == 150

        # Each cluster should have roughly 50 points
        for k in range(3):
            count = np.sum(assignments == k)
            assert 30 <= count <= 70, f"Cluster {k} has {count} points"

    def test_single_cluster(self):
        """With n_clusters=1, all points should be in the same cluster."""
        vectors = np.random.randn(20, 3).astype(np.float32)
        centroids, assignments = kmeans(vectors, n_clusters=1, seed=0)
        assert centroids.shape == (1, 3)
        assert np.all(assignments == 0)

    def test_n_clusters_equals_n(self):
        """With n_clusters=N, each point is its own cluster."""
        vectors = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
        centroids, assignments = kmeans(vectors, n_clusters=3, seed=0)
        assert centroids.shape == (3, 2)
        # Each cluster should have exactly 1 point
        assert len(set(assignments)) == 3


class TestIVFExactRecall:
    """When n_probe=n_clusters, IVF should match brute-force exactly."""

    def test_full_probe_matches_brute_force_cosine(self):
        """IVF with n_probe=n_clusters should have 100% recall."""
        np.random.seed(42)
        n_clusters = 8
        n_vectors = 200
        dim = 16

        bf_db = VectorDB(index_type="brute_force", metric="cosine")
        ivf_db = VectorDB(
            index_type="ivf", metric="cosine",
            n_clusters=n_clusters, n_probe=n_clusters, seed=42,
        )

        vectors = np.random.randn(n_vectors, dim).astype(np.float32)
        for v in vectors:
            bf_db.add(v)
            ivf_db.add(v)

        ivf_db.build_index()

        query = np.random.randn(dim).astype(np.float32)
        bf_results = bf_db.search(query, top_k=10)
        ivf_results = ivf_db.search(query, top_k=10)

        bf_ids = set(r.id for r in bf_results)
        ivf_ids = set(r.id for r in ivf_results)
        assert bf_ids == ivf_ids, (
            f"Brute-force IDs: {bf_ids}, IVF IDs: {ivf_ids}"
        )

    def test_full_probe_matches_brute_force_euclidean(self):
        np.random.seed(7)
        n_clusters = 5
        n_vectors = 100
        dim = 8

        bf_db = VectorDB(index_type="brute_force", metric="euclidean")
        ivf_db = VectorDB(
            index_type="ivf", metric="euclidean",
            n_clusters=n_clusters, n_probe=n_clusters, seed=7,
        )

        vectors = np.random.randn(n_vectors, dim).astype(np.float32)
        for v in vectors:
            bf_db.add(v)
            ivf_db.add(v)

        ivf_db.build_index()

        query = np.random.randn(dim).astype(np.float32)
        bf_results = bf_db.search(query, top_k=5)
        ivf_results = ivf_db.search(query, top_k=5)

        bf_ids = set(r.id for r in bf_results)
        ivf_ids = set(r.id for r in ivf_results)
        assert bf_ids == ivf_ids


class TestIVFRecallVsProbe:
    """Recall should increase as n_probe increases."""

    def test_recall_increases_with_n_probe(self):
        """More probes should give better (or equal) recall."""
        np.random.seed(42)
        dim = 32
        n_vectors = 500
        n_clusters = 16
        top_k = 10

        # Build ground truth with brute-force
        bf_db = VectorDB(index_type="brute_force", metric="cosine")
        vectors = np.random.randn(n_vectors, dim).astype(np.float32)
        for v in vectors:
            bf_db.add(v)

        query = np.random.randn(dim).astype(np.float32)
        gt_ids = set(r.id for r in bf_db.search(query, top_k=top_k))

        # Test recall at different n_probe values
        recalls = []
        for n_probe in [1, 4, 8, 16]:
            ivf_db = VectorDB(
                index_type="ivf", metric="cosine",
                n_clusters=n_clusters, n_probe=n_probe, seed=42,
            )
            for v in vectors:
                ivf_db.add(v)
            ivf_db.build_index()

            ivf_ids = set(r.id for r in ivf_db.search(query, top_k=top_k))
            recall = len(ivf_ids & gt_ids) / len(gt_ids)
            recalls.append(recall)

        # Recall should be non-decreasing
        for i in range(len(recalls) - 1):
            assert recalls[i] <= recalls[i + 1] + 0.01, (
                f"Recall decreased: {recalls}"
            )

        # With all probes, recall should be perfect
        assert recalls[-1] == 1.0


class TestIVFEdgeCases:
    def test_empty_database(self):
        db = VectorDB(index_type="ivf", metric="cosine", n_clusters=4)
        db.build_index()
        results = db.search([1.0, 2.0, 3.0], top_k=5)
        assert results == []

    def test_fewer_vectors_than_clusters(self):
        """Should handle n_vectors < n_clusters gracefully."""
        db = VectorDB(index_type="ivf", metric="cosine", n_clusters=10, n_probe=10, seed=42)
        db.add([1.0, 0.0], {"label": "a"})
        db.add([0.0, 1.0], {"label": "b"})
        db.build_index()

        results = db.search([1.0, 0.0], top_k=2)
        assert len(results) == 2
        assert results[0].metadata["label"] == "a"

    def test_n_probe_setter(self):
        """Should be able to change n_probe after building."""
        db = VectorDB(index_type="ivf", metric="cosine", n_clusters=4, n_probe=1, seed=0)
        for _ in range(20):
            db.add(np.random.randn(4))
        db.build_index()

        # Change n_probe
        db.index.n_probe = 4
        results = db.search(np.random.randn(4), top_k=5)
        assert len(results) > 0
