
from src.preprocessing.cleaning import clean_url
from src.preprocessing.features import extract_url_features
from src.preprocessing.encoding import load_char_vocab, encode_url


# Load the character vocabulary once
_CHAR_VOCAB = load_char_vocab()


def preprocess_url(url: str) -> dict:
    """
    Preprocess a URL using the notebook-aligned pipeline.

    Steps:
    1. Validate input
    2. Clean and canonicalize the URL
    3. Extract the 35 numerical URL features
    4. Encode the canonical URL into a 128-character sequence

    Args:
        url (str): Raw input URL

    Returns:
        dict: Contains original URL, cleaned URL,
              extracted features, and character sequence
    """

    # Step 1: Validate input
    if not isinstance(url, str):
        raise TypeError("URL must be a string")

    # Step 2: Store original URL and clean it
    original_url = url.strip()
    cleaned_url = clean_url(original_url)

    # Step 3: Extract numerical features
    features = extract_url_features(cleaned_url)

    # Step 4: Encode URL into character sequence
    char_sequence = encode_url(cleaned_url, _CHAR_VOCAB)

    # Step 5: Return preprocessed output
    return {
        "original_url": original_url,
        "cleaned_url": cleaned_url,
        "features": features,
        "char_sequence": char_sequence,
    }
