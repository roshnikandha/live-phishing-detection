from urllib.parse import urlsplit

from src.preprocessing.cleaning import clean_url
from src.preprocessing.features import extract_url_features


def preprocess_url(url: str) -> dict:
    """
    Clean a URL and extract generic numerical features.

    Preserves original scheme information before canonicalization.
    This implementation is provisional until aligned with
    the baseline model's exact preprocessing pipeline.
    """
    if not isinstance(url, str):
        raise TypeError("URL must be a string")

    original_url = url.strip()

    # Preserve original scheme information
    parsed_original = urlsplit(
        original_url if "://" in original_url else "//" + original_url
    )

    original_scheme = parsed_original.scheme.lower()

    has_https = int(original_scheme == "https")
    has_http = int(original_scheme == "http")

    # Canonicalize URL
    cleaned_url = clean_url(original_url)

    # Extract generic features
    features = extract_url_features(cleaned_url)

    # Restore original scheme-based indicators
    features["has_https"] = has_https
    features["has_http"] = has_http

    return {
        "original_url": original_url,
        "cleaned_url": cleaned_url,
        "features": features,
    }