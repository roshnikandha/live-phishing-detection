"""Fast online similarity assignment using a stable hashing vectorizer."""
from __future__ import annotations

from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


class URLVectorizer:
    """Maps URL strings into a fixed-size feature space suitable for streaming."""

    def __init__(self, n_features: int = 2**12):
        self._vectorizer = HashingVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
            lowercase=True,
        )

    @staticmethod
    def _representation(features: dict) -> str:
        # Weight hostname evidence more heavily while retaining path/query clues.
        host = features["host"]
        path = features["path"]
        query = features["query"]
        return f"{host} {host} {host} {path} {query}"

    def transform_features(self, features: dict):
        matrix = self._vectorizer.transform([self._representation(features)])
        return normalize(matrix)

    def transform_urls(self, features_list: list[dict]):
        texts = [self._representation(item) for item in features_list]
        return normalize(self._vectorizer.transform(texts))
