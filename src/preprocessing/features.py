import math
import re
from collections import Counter
from urllib.parse import urlsplit


SUSPICIOUS_KEYWORDS = [
    "login",
    "verify",
    "account",
    "secure",
    "update",
    "password",
    "banking",
    "signin",
    "confirm",
    "wallet",
]


def extract_url_features(url: str) -> dict:
    """
    Extract generic numerical features from a URL.

    Note:
    This is a generic feature set and is not yet confirmed
    to match the teammate's baseline model's 35 features.
    """
    if not isinstance(url, str):
        raise TypeError("URL must be a string")

    url = url.strip()

    parsed = urlsplit(url if "://" in url else "//" + url)

    hostname = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""
    full_url = url

    # Character counts
    char_counts = Counter(full_url)

    # Shannon entropy
    entropy = 0.0
    if full_url:
        length = len(full_url)
        entropy = -sum(
            (count / length) * math.log2(count / length)
            for count in char_counts.values()
        )

    features = {
        "url_length": len(full_url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "query_length": len(query),
        "count_dots": full_url.count("."),
        "count_hyphens": full_url.count("-"),
        "count_underscores": full_url.count("_"),
        "count_slashes": full_url.count("/"),
        "count_question_marks": full_url.count("?"),
        "count_equal_signs": full_url.count("="),
        "count_at_symbols": full_url.count("@"),
        "count_ampersands": full_url.count("&"),
        "count_digits": sum(c.isdigit() for c in full_url),
        "count_letters": sum(c.isalpha() for c in full_url),
        "count_percent": full_url.count("%"),
        "count_hash": full_url.count("#"),
        "count_colons": full_url.count(":"),
        "count_semicolons": full_url.count(";"),
        "count_brackets": full_url.count("[") + full_url.count("]"),
        "count_subdomains": max(hostname.count(".") - 1, 0),
        "has_ip_address": int(
            bool(re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", hostname))
        ),
        "has_https": int(url.lower().startswith("https://")),
        "has_http": int(url.lower().startswith("http://")),
        "has_port": int(parsed.port is not None),
        "has_query": int(bool(query)),
        "has_fragment": int(bool(parsed.fragment)),
        "has_at_symbol": int("@" in full_url),
        "has_double_slash_in_path": int("//" in path),
        "has_hyphen_in_hostname": int("-" in hostname),
        "suspicious_keyword_count": sum(
            keyword in full_url.lower()
            for keyword in SUSPICIOUS_KEYWORDS
        ),
        "url_entropy": entropy,
    }

    return features
