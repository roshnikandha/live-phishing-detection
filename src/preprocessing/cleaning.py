import html
import re
from urllib.parse import urlsplit


# Match only semicolon-terminated HTML entities.
HTML_ENTITY_PATTERN = re.compile(
    r"&(?:[a-zA-Z][a-zA-Z0-9]+|#[0-9]+|#x[0-9a-fA-F]+);"
)


def _decode_html_entities(url: str) -> str:
    """
    Repeatedly decode semicolon-terminated HTML entities
    until the URL stops changing.
    """
    previous = None

    while url != previous:
        previous = url
        url = HTML_ENTITY_PATTERN.sub(
            lambda match: html.unescape(match.group(0)),
            url,
        )

    return url


def clean_url(url: str) -> str:
    """
    Canonicalize a URL using the baseline preprocessing
    conventions documented in the teammate's notebook.

    Steps:
    1. Strip leading and trailing whitespace.
    2. Decode semicolon-terminated HTML entities repeatedly.
    3. Remove HTTP/HTTPS scheme.
    4. Remove port.
    5. Remove leading www. from hostname.
    6. Remove a lone trailing slash.
    7. Lowercase the entire URL.
    """
    if not isinstance(url, str):
        raise TypeError("URL must be a string")

    # Step 1: Strip whitespace.
    url = url.strip()

    # Step 2: Decode HTML entities repeatedly.
    url = _decode_html_entities(url)

    # Step 3: Remove HTTP/HTTPS scheme.
    url = re.sub(
        r"^https?://",
        "",
        url,
        flags=re.IGNORECASE,
    )

    # Parse hostname, port, path, query, and fragment.
    parts = urlsplit("//" + url)

    hostname = parts.hostname or ""

    # Preserve user information if present.
    username_info = ""

    if "@" in parts.netloc:
        username_info = parts.netloc.rsplit("@", 1)[0] + "@"

    # Step 4: Remove leading www. from hostname.
    if hostname.lower().startswith("www."):
        hostname = hostname[4:]

    # Handle IPv6 hostnames.
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"

    # Step 5: Reconstruct URL without port.
    cleaned_url = username_info + hostname

    # Preserve path, query, and fragment.
    remainder = parts.path

    if parts.query:
        remainder += "?" + parts.query

    if parts.fragment:
        remainder += "#" + parts.fragment

    cleaned_url += remainder

    # Step 6: Remove a lone trailing slash.
    # Step 6: Remove a trailing slash.
    if cleaned_url.endswith("/"):
        cleaned_url = cleaned_url[:-1]

    # Step 7: Lowercase the entire canonical URL.
    cleaned_url = cleaned_url.lower()

    return cleaned_url