# TF-IDF vectorizer built from scratch with Python + NumPy.

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Optional

import numpy as np


STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can", "need",
    "dare", "ought", "used", "to", "of", "in", "for", "on", "with", "at",
    "by", "from", "as", "into", "through", "during", "before", "after",
    "above", "below", "between", "out", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why",
    "how", "all", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "nor", "not", "only", "own", "same", "so", "than",
    "too", "very", "just", "because", "if", "while", "about", "up",
    "it", "its", "this", "that", "these", "those", "i", "me", "my",
    "we", "our", "you", "your", "he", "him", "his", "she", "her",
    "they", "them", "their", "what", "which", "who", "whom",
    "also", "am", "an", "any",
})


def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    return [t for t in tokens if t not in STOPWORDS and len(t) >= 2]


class TFIDFVectorizer:

    def __init__(
        self,
        max_features: Optional[int] = 512,
        min_df: int = 1,
        max_df_ratio: float = 0.95,
    ):
        self._max_features = max_features
        self._min_df = min_df
        self._max_df_ratio = max_df_ratio
        self._vocabulary: dict[str, int] = {}
        self._idf: np.ndarray = np.array([])
        self._is_fitted = False

    @property
    def vocabulary_size(self) -> int:
        return len(self._vocabulary)

    @property
    def vocabulary(self) -> dict[str, int]:
        return dict(self._vocabulary)

    def fit(self, documents: list[str]) -> "TFIDFVectorizer":
        n_docs = len(documents)
        if n_docs == 0:
            return self

        tokenized = [tokenize(doc) for doc in documents]

        df: Counter = Counter()
        for tokens in tokenized:
            for token in set(tokens):
                df[token] += 1

        max_df_count = int(n_docs * self._max_df_ratio)
        filtered_terms = {
            term: count for term, count in df.items()
            if count >= self._min_df and count <= max_df_count
        }

        term_idf = {}
        for term, count in filtered_terms.items():
            term_idf[term] = math.log(n_docs / (1 + count)) + 1

        sorted_terms = sorted(term_idf.keys(), key=lambda t: term_idf[t], reverse=True)
        if self._max_features:
            sorted_terms = sorted_terms[:self._max_features]

        self._vocabulary = {term: idx for idx, term in enumerate(sorted_terms)}
        self._idf = np.array([term_idf[term] for term in sorted_terms], dtype=np.float32)
        self._is_fitted = True

        return self

    def transform(self, documents: list[str]) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Vectorizer not fitted. Call fit() first.")

        n_docs = len(documents)
        n_features = len(self._vocabulary)
        matrix = np.zeros((n_docs, n_features), dtype=np.float32)

        for i, doc in enumerate(documents):
            tokens = tokenize(doc)
            if len(tokens) == 0:
                continue

            tf_counts = Counter(tokens)
            doc_len = len(tokens)

            for term, count in tf_counts.items():
                if term in self._vocabulary:
                    idx = self._vocabulary[term]
                    tf = count / doc_len
                    matrix[i, idx] = tf * self._idf[idx]

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        matrix = matrix / norms

        return matrix

    def fit_transform(self, documents: list[str]) -> np.ndarray:
        self.fit(documents)
        return self.transform(documents)

    def get_state(self) -> dict:
        return {
            "vocabulary": self._vocabulary,
            "idf": self._idf.tolist(),
            "max_features": self._max_features,
            "min_df": self._min_df,
            "max_df_ratio": self._max_df_ratio,
        }

    @classmethod
    def from_state(cls, state: dict) -> "TFIDFVectorizer":
        v = cls(
            max_features=state["max_features"],
            min_df=state["min_df"],
            max_df_ratio=state["max_df_ratio"],
        )
        v._vocabulary = state["vocabulary"]
        v._idf = np.array(state["idf"], dtype=np.float32)
        v._is_fitted = True
        return v
