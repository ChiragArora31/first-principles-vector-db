import os
import shutil
import tempfile

import numpy as np
import pytest

from vectordb import VectorDB


@pytest.fixture
def tmp_dir():
    """Create a temp directory for save/load tests."""
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d)


class TestPersistenceRoundTrip:
    """Core round-trip tests: save → load → verify."""

    def test_brute_force_round_trip(self, tmp_dir):
        """Brute-force DB should survive save/load with exact results."""
        db = VectorDB(index_type="brute_force", metric="cosine")

        db.add([1.0, 0.0, 0.0], {"label": "x"})
        db.add([0.0, 1.0, 0.0], {"label": "y"})
        db.add([0.0, 0.0, 1.0], {"label": "z"})

        path = os.path.join(tmp_dir, "test_bf")
        db.save(path)

        loaded = VectorDB.load(path)

        assert len(loaded) == 3
        assert loaded.metric == "cosine"
        assert loaded.index_type == "brute_force"

        # Search should return same results
        results_orig = db.search([1.0, 0.0, 0.0], top_k=3)
        results_loaded = loaded.search([1.0, 0.0, 0.0], top_k=3)

        for r_orig, r_loaded in zip(results_orig, results_loaded):
            assert r_orig.score == pytest.approx(r_loaded.score, abs=1e-5)
            assert r_orig.metadata == r_loaded.metadata

    def test_ivf_round_trip(self, tmp_dir):
        """IVF DB should survive save/load."""
        np.random.seed(42)
        db = VectorDB(
            index_type="ivf", metric="cosine",
            n_clusters=4, n_probe=4, seed=42,
        )
        for i in range(50):
            db.add(np.random.randn(8), {"idx": i})
        db.build_index()

        path = os.path.join(tmp_dir, "test_ivf")
        db.save(path)

        loaded = VectorDB.load(path)
        assert len(loaded) == 50
        assert loaded.index_type == "ivf"

    def test_hnsw_round_trip(self, tmp_dir):
        """HNSW DB should survive save/load."""
        np.random.seed(42)
        db = VectorDB(
            index_type="hnsw", metric="cosine",
            M=8, ef_construction=50, ef_search=20, seed=42,
        )
        for i in range(30):
            db.add(np.random.randn(4), {"idx": i})

        path = os.path.join(tmp_dir, "test_hnsw")
        db.save(path)

        loaded = VectorDB.load(path)
        assert len(loaded) == 30
        assert loaded.index_type == "hnsw"

        # Search should work after load
        query = np.random.randn(4).astype(np.float32)
        results = loaded.search(query, top_k=5)
        assert len(results) > 0


class TestPersistenceVectors:
    """Verify vector data integrity through save/load."""

    def test_vectors_preserved_exactly(self, tmp_dir):
        """Loaded vectors should be byte-exact with originals."""
        db = VectorDB(index_type="brute_force", metric="euclidean")

        v1 = np.array([1.5, -2.3, 0.7], dtype=np.float32)
        v2 = np.array([-0.1, 3.14, 2.71], dtype=np.float32)
        db.add(v1, {"name": "first"})
        db.add(v2, {"name": "second"})

        path = os.path.join(tmp_dir, "test_exact")
        db.save(path)
        loaded = VectorDB.load(path)

        vec1_loaded, meta1 = loaded.get(0)
        vec2_loaded, meta2 = loaded.get(1)

        np.testing.assert_array_equal(vec1_loaded, v1)
        np.testing.assert_array_equal(vec2_loaded, v2)
        assert meta1 == {"name": "first"}
        assert meta2 == {"name": "second"}


class TestPersistenceEdgeCases:
    def test_empty_database(self, tmp_dir):
        """Empty DB should save/load without errors."""
        db = VectorDB(index_type="brute_force", metric="cosine", dim=4)
        path = os.path.join(tmp_dir, "test_empty")
        db.save(path)

        loaded = VectorDB.load(path)
        assert len(loaded) == 0

    def test_save_creates_directory(self, tmp_dir):
        """Save should create the directory if it doesn't exist."""
        db = VectorDB(index_type="brute_force", metric="cosine")
        db.add([1.0, 2.0])

        path = os.path.join(tmp_dir, "nested", "deep", "path")
        db.save(path)

        assert os.path.exists(path)
        loaded = VectorDB.load(path)
        assert len(loaded) == 1

    def test_overwrite_existing_save(self, tmp_dir):
        """Saving to the same path should overwrite cleanly."""
        path = os.path.join(tmp_dir, "test_overwrite")

        db1 = VectorDB(index_type="brute_force", metric="cosine")
        db1.add([1.0, 0.0])
        db1.save(path)

        db2 = VectorDB(index_type="brute_force", metric="cosine")
        db2.add([0.0, 1.0])
        db2.add([1.0, 1.0])
        db2.save(path)

        loaded = VectorDB.load(path)
        assert len(loaded) == 2
