# Distance and similarity metrics (cosine, dot product, euclidean).
# All functions take a query vector (D,) and a matrix (N, D), returning (N,) scores.

import numpy as np
from typing import Literal

MetricType = Literal["cosine", "dot", "euclidean"]

HIGHER_IS_BETTER = {
    "cosine": True,
    "dot": True,
    "euclidean": False,
}


def cosine_similarity(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    norm_a = np.linalg.norm(a)
    norms_B = np.linalg.norm(B, axis=1)
    denominator = np.maximum(norm_a * norms_B, np.finfo(float).eps)
    dots = B @ a
    return dots / denominator


def dot_product(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    return B @ a


def euclidean_distance(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    diff = B - a
    return np.sqrt(np.sum(diff ** 2, axis=1))


def compute(
    a: np.ndarray,
    B: np.ndarray,
    metric: MetricType = "cosine",
) -> np.ndarray:
    if metric == "cosine":
        return cosine_similarity(a, B)
    elif metric == "dot":
        return dot_product(a, B)
    elif metric == "euclidean":
        return euclidean_distance(a, B)
    else:
        raise ValueError(
            f"Unknown metric '{metric}'. Choose from: cosine, dot, euclidean"
        )


def top_k_indices(
    scores: np.ndarray,
    k: int,
    metric: MetricType = "cosine",
) -> np.ndarray:
    k = min(k, len(scores))

    if k == 0:
        return np.array([], dtype=int)

    if HIGHER_IS_BETTER[metric]:
        if k >= len(scores):
            idx = np.argsort(-scores)
        else:
            idx = np.argpartition(-scores, k)[:k]
            idx = idx[np.argsort(-scores[idx])]
    else:
        if k >= len(scores):
            idx = np.argsort(scores)
        else:
            idx = np.argpartition(scores, k)[:k]
            idx = idx[np.argsort(scores[idx])]

    return idx
