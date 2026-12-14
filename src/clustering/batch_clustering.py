"""Periodic HDBSCAN clustering over the accumulated URL observations."""
from __future__ import annotations


def run_hdbscan(matrix, min_cluster_size: int = 3, min_samples: int | None = None):
    """Run HDBSCAN and return integer labels.

    HDBSCAN is imported lazily so ingestion and incremental assignment remain
    usable even when the optional batch-clustering dependency is unavailable.
    """
    try:
        from hdbscan import HDBSCAN
    except ImportError as exc:
        raise ImportError(
            "Batch clustering requires HDBSCAN. Install it with: pip install hdbscan"
        ) from exc

    if matrix.shape[0] < min_cluster_size:
        return [-1] * matrix.shape[0]

    # URL vectors are L2-normalized; Euclidean distance preserves cosine
    # similarity ordering and works reliably with HDBSCAN's dense input.
    dense = matrix.toarray() if hasattr(matrix, "toarray") else matrix
    model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
    )
    return model.fit_predict(dense).tolist()
