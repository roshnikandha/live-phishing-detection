import html
import re
from urllib.parse import urlsplit


def clean_url(url: str) -> str:
    """
    Canonicalize a URL using the preprocessing conventions
    documented by the baseline training pipeline.
    """
    if not isinstance(url, str):
        raise TypeError("URL must be a string")

    url = url.strip()

    # Decode HTML entities repeatedly until stable
    previous = None
    while url != previous:
        previous = url
        url = html.unescape(url)

    # Remove URL scheme
    url = re.sub(r"^https?://", "", url, flags=re.IGNORECASE)

    # Remove leading www
    url = re.sub(r"^www\.", "", url, flags=re.IGNORECASE)

    # Remove port from hostname
    if url:
        parts = urlsplit("//" + url)
        hostname = parts.hostname or ""

        # Preserve path, query, and fragment
        remainder = url[len(parts.netloc):]
        url = hostname + remainder

    # Remove a lone trailing slash
    if url.endswith("/"):
        url = url[:-1]

    # Convert to lowercase
    url = url.lower()

    return url