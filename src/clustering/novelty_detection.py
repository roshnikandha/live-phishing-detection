"""Novelty decision helper for incremental campaign assignment."""


def is_novel(similarity: float | None, threshold: float) -> bool:
    """A URL is novel when no campaign exists or best similarity is too low."""
    return similarity is None or similarity < threshold
