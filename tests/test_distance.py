import numpy as np
import pytest

from vectordb.distance import (
    cosine_similarity,
    dot_product,
    euclidean_distance,
    compute,
    top_k_indices,
    HIGHER_IS_BETTER,
)


class TestCosineSimilarity:
    def test_identical_vectors(self):
        """Identical vectors should have cosine similarity = 1.0."""
        a = np.array([1.0, 2.0, 3.0])
        B = np.array([[1.0, 2.0, 3.0]])
        result = cosine_similarity(a, B)
        np.testing.assert_almost_equal(result[0], 1.0, decimal=5)

    def test_opposite_vectors(self):
        """Negated vectors should have cosine similarity = -1.0."""
        a = np.array([1.0, 0.0, 0.0])
        B = np.array([[-1.0, 0.0, 0.0]])
        result = cosine_similarity(a, B)
        np.testing.assert_almost_equal(result[0], -1.0, decimal=5)

    def test_orthogonal_vectors(self):
        """Perpendicular vectors should have cosine similarity = 0.0."""
        a = np.array([1.0, 0.0])
        B = np.array([[0.0, 1.0]])
        result = cosine_similarity(a, B)
        np.testing.assert_almost_equal(result[0], 0.0, decimal=5)

    def test_zero_vector_query(self):
        """Zero query vector should return 0, not NaN."""
        a = np.array([0.0, 0.0, 0.0])
        B = np.array([[1.0, 2.0, 3.0]])
        result = cosine_similarity(a, B)
        assert not np.isnan(result[0])
        np.testing.assert_almost_equal(result[0], 0.0, decimal=5)

    def test_zero_vector_in_B(self):
        """Zero vector in B should return 0, not NaN."""
        a = np.array([1.0, 2.0, 3.0])
        B = np.array([[0.0, 0.0, 0.0]])
        result = cosine_similarity(a, B)
        assert not np.isnan(result[0])
        np.testing.assert_almost_equal(result[0], 0.0, decimal=5)

    def test_batch_multiple_vectors(self):
        """Should correctly compute similarity for multiple vectors at once."""
        a = np.array([1.0, 0.0])
        B = np.array([
            [1.0, 0.0],   # identical → 1.0
            [0.0, 1.0],   # orthogonal → 0.0
            [-1.0, 0.0],  # opposite → -1.0
        ])
        result = cosine_similarity(a, B)
        np.testing.assert_almost_equal(result[0], 1.0, decimal=5)
        np.testing.assert_almost_equal(result[1], 0.0, decimal=5)
        np.testing.assert_almost_equal(result[2], -1.0, decimal=5)

    def test_magnitude_invariance(self):
        """Cosine should be magnitude-invariant: [1, 2, 3] ~ [10, 20, 30]."""
        a = np.array([1.0, 2.0, 3.0])
        B = np.array([[10.0, 20.0, 30.0]])
        result = cosine_similarity(a, B)
        np.testing.assert_almost_equal(result[0], 1.0, decimal=5)


class TestDotProduct:
    def test_known_value(self):
        """[1,2,3] · [4,5,6] = 4 + 10 + 18 = 32."""
        a = np.array([1.0, 2.0, 3.0])
        B = np.array([[4.0, 5.0, 6.0]])
        result = dot_product(a, B)
        np.testing.assert_almost_equal(result[0], 32.0)

    def test_orthogonal(self):
        """Orthogonal vectors have dot product = 0."""
        a = np.array([1.0, 0.0])
        B = np.array([[0.0, 1.0]])
        result = dot_product(a, B)
        np.testing.assert_almost_equal(result[0], 0.0)

    def test_magnitude_sensitive(self):
        """Dot product IS magnitude-sensitive (unlike cosine)."""
        a = np.array([1.0, 0.0])
        B = np.array([[1.0, 0.0], [10.0, 0.0]])
        result = dot_product(a, B)
        assert result[1] > result[0]  # 10 > 1


class TestEuclideanDistance:
    def test_identical_vectors(self):
        """Distance between identical vectors should be 0."""
        a = np.array([1.0, 2.0, 3.0])
        B = np.array([[1.0, 2.0, 3.0]])
        result = euclidean_distance(a, B)
        np.testing.assert_almost_equal(result[0], 0.0, decimal=5)

    def test_known_distance(self):
        """[0, 0] to [3, 4] = 5 (3-4-5 triangle)."""
        a = np.array([0.0, 0.0])
        B = np.array([[3.0, 4.0]])
        result = euclidean_distance(a, B)
        np.testing.assert_almost_equal(result[0], 5.0, decimal=5)

    def test_symmetry(self):
        """d(a, b) should equal d(b, a)."""
        a = np.array([1.0, 2.0])
        b = np.array([4.0, 6.0])
        d1 = euclidean_distance(a, b.reshape(1, -1))[0]
        d2 = euclidean_distance(b, a.reshape(1, -1))[0]
        np.testing.assert_almost_equal(d1, d2, decimal=5)


class TestCompute:
    def test_cosine_dispatch(self):
        a = np.array([1.0, 0.0])
        B = np.array([[1.0, 0.0]])
        result = compute(a, B, "cosine")
        np.testing.assert_almost_equal(result[0], 1.0, decimal=5)

    def test_dot_dispatch(self):
        a = np.array([2.0, 3.0])
        B = np.array([[4.0, 5.0]])
        result = compute(a, B, "dot")
        np.testing.assert_almost_equal(result[0], 23.0)

    def test_euclidean_dispatch(self):
        a = np.array([0.0, 0.0])
        B = np.array([[3.0, 4.0]])
        result = compute(a, B, "euclidean")
        np.testing.assert_almost_equal(result[0], 5.0, decimal=5)

    def test_unknown_metric(self):
        a = np.array([1.0])
        B = np.array([[1.0]])
        with pytest.raises(ValueError, match="Unknown metric"):
            compute(a, B, "unknown_metric")


class TestTopKIndices:
    def test_similarity_metric(self):
        """For cosine, highest scores should come first."""
        scores = np.array([0.1, 0.9, 0.5, 0.7, 0.3])
        idx = top_k_indices(scores, k=3, metric="cosine")
        assert list(idx) == [1, 3, 2]  # 0.9, 0.7, 0.5

    def test_distance_metric(self):
        """For euclidean, lowest scores (closest) should come first."""
        scores = np.array([5.0, 1.0, 3.0, 0.5, 4.0])
        idx = top_k_indices(scores, k=3, metric="euclidean")
        assert list(idx) == [3, 1, 2]  # 0.5, 1.0, 3.0

    def test_k_larger_than_array(self):
        """If k > N, return all N results."""
        scores = np.array([0.5, 0.8])
        idx = top_k_indices(scores, k=10, metric="cosine")
        assert len(idx) == 2
