import numpy as np
import pytest

from vectordb.store import VectorStore


class TestVectorStoreBasics:
    def test_add_and_get(self):
        """Should store and retrieve a vector with metadata."""
        store = VectorStore()
        vec = [1.0, 2.0, 3.0]
        meta = {"label": "test"}
        vid = store.add(vec, meta)

        retrieved_vec, retrieved_meta = store.get(vid)
        np.testing.assert_array_almost_equal(retrieved_vec, vec)
        assert retrieved_meta == meta

    def test_auto_increment_ids(self):
        """IDs should auto-increment from 0."""
        store = VectorStore()
        id0 = store.add([1.0, 2.0, 3.0])
        id1 = store.add([4.0, 5.0, 6.0])
        id2 = store.add([7.0, 8.0, 9.0])
        assert (id0, id1, id2) == (0, 1, 2)

    def test_len(self):
        """__len__ should return the number of stored vectors."""
        store = VectorStore()
        assert len(store) == 0
        store.add([1.0, 2.0])
        assert len(store) == 1
        store.add([3.0, 4.0])
        assert len(store) == 2

    def test_dimension_inferred(self):
        """Dimension should be inferred from the first vector."""
        store = VectorStore()
        assert store.dim is None
        store.add([1.0, 2.0, 3.0])
        assert store.dim == 3

    def test_dimension_explicit(self):
        """Should accept explicit dimension at construction."""
        store = VectorStore(dim=5)
        assert store.dim == 5

    def test_dimension_mismatch_raises(self):
        """Adding a vector with wrong dimension should raise ValueError."""
        store = VectorStore(dim=3)
        store.add([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="dimension"):
            store.add([1.0, 2.0])  # dim=2, expected 3


class TestVectorStoreRetrieval:
    def test_get_vector(self):
        """get_vector should return just the vector, no metadata."""
        store = VectorStore()
        vid = store.add([1.0, 2.0, 3.0], {"key": "value"})
        vec = store.get_vector(vid)
        np.testing.assert_array_almost_equal(vec, [1.0, 2.0, 3.0])

    def test_get_metadata(self):
        """get_metadata should return just the metadata dict."""
        store = VectorStore()
        vid = store.add([1.0, 2.0, 3.0], {"key": "value"})
        meta = store.get_metadata(vid)
        assert meta == {"key": "value"}

    def test_get_nonexistent_raises(self):
        """Accessing a nonexistent ID should raise KeyError."""
        store = VectorStore()
        with pytest.raises(KeyError):
            store.get(999)

    def test_default_metadata_is_empty_dict(self):
        """If no metadata provided, default should be empty dict."""
        store = VectorStore()
        vid = store.add([1.0, 2.0])
        _, meta = store.get(vid)
        assert meta == {}

    def test_get_all_vectors(self):
        """get_all_vectors should return (N, D) matrix."""
        store = VectorStore()
        store.add([1.0, 2.0])
        store.add([3.0, 4.0])
        store.add([5.0, 6.0])

        all_vecs = store.get_all_vectors()
        assert all_vecs.shape == (3, 2)
        np.testing.assert_array_almost_equal(all_vecs[0], [1.0, 2.0])
        np.testing.assert_array_almost_equal(all_vecs[2], [5.0, 6.0])

    def test_get_all_ids(self):
        """get_all_ids should return IDs in insertion order."""
        store = VectorStore()
        store.add([1.0, 2.0])
        store.add([3.0, 4.0])
        assert store.get_all_ids() == [0, 1]

    def test_get_vectors_by_ids(self):
        """Should return only the vectors for the specified IDs."""
        store = VectorStore()
        store.add([1.0, 2.0])
        store.add([3.0, 4.0])
        store.add([5.0, 6.0])

        result = store.get_vectors_by_ids([0, 2])
        assert result.shape == (2, 2)
        np.testing.assert_array_almost_equal(result[0], [1.0, 2.0])
        np.testing.assert_array_almost_equal(result[1], [5.0, 6.0])


class TestVectorStoreGrowth:
    def test_grow_beyond_initial_capacity(self):
        """Store should handle more vectors than initial capacity (64)."""
        store = VectorStore(dim=3)
        for i in range(200):
            store.add(np.random.randn(3))
        assert len(store) == 200

    def test_vectors_preserved_after_growth(self):
        """All vectors should be intact after internal array growth."""
        store = VectorStore(dim=2)
        vectors = []
        for i in range(100):
            v = [float(i), float(i * 2)]
            store.add(v)
            vectors.append(v)

        for i, expected in enumerate(vectors):
            actual = store.get_vector(i)
            np.testing.assert_array_almost_equal(actual, expected)

    def test_empty_store_get_all_vectors(self):
        """get_all_vectors on empty store should return empty array."""
        store = VectorStore(dim=3)
        result = store.get_all_vectors()
        assert result.shape == (0, 3)
