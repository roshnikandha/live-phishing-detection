
from src.preprocessing.cleaning import clean_url
from src.preprocessing.features import extract_url_features


def preprocess_url(url: str) -> dict:
    """
    Preprocess a URL using the notebook-aligned pipeline.

    Steps:
    1. Validate input
    2. Clean and canonicalize the URL
    3. Extract the 35 numerical features
    """

    if not isinstance(url, str):
        raise TypeError("URL must be a string")

    original_url = url.strip()

    # Canonicalize the URL
    cleaned_url = clean_url(original_url)

    # Extract the notebook's 35 features
    features = extract_url_features(cleaned_url)

    return {
        "original_url": original_url,
        "cleaned_url": cleaned_url,
        "features": features,
    }
