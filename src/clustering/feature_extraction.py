"""Deterministic URL/domain features for phishing campaign clustering."""
from __future__ import annotations

import ipaddress
import re
from urllib.parse import parse_qsl, urlsplit


SUSPICIOUS_TERMS = {
    "account", "authenticate", "billing", "claim", "confirm", "login",
    "password", "payment", "secure", "signin", "update", "verify",
}


def _safe_urlsplit(url: str):
    candidate = url.strip()
    if not candidate:
        raise ValueError("URL must not be empty.")
    if "://" not in candidate:
        candidate = "http://" + candidate
    parsed = urlsplit(candidate)
    if not parsed.hostname:
        raise ValueError(f"URL has no valid hostname: {url!r}")
    return parsed


def extract_url_features(url: str) -> dict:
    """Return explainable lexical/domain features without visiting the URL.

    This function is deliberately offline: it never makes an HTTP request or
    resolves DNS. `domain` is the hostname, not an inferred registrable domain.
    """
    parsed = _safe_urlsplit(url)
    host = (parsed.hostname or "").lower().rstrip(".")
    path = parsed.path or "/"
    query = parsed.query
    lowered = url.lower()
    labels = [part for part in host.split(".") if part]
    try:
        ipaddress.ip_address(host)
        ip_host = True
    except ValueError:
        ip_host = False

    terms = set(re.findall(r"[a-z]{3,}", f"{host} {path} {query}".lower()))
    suspicious = sorted(terms & SUSPICIOUS_TERMS)
    total_chars = max(len(url), 1)
    special_chars = sum(not char.isalnum() for char in url)
    digit_chars = sum(char.isdigit() for char in url)

    return {
        "url": url,
        "domain": host,
        "host": host,
        "path": path,
        "query": query,
        "url_length": len(url),
        "host_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "subdomain_count": max(len(labels) - 2, 0),
        "dot_count": host.count("."),
        "hyphen_count": lowered.count("-"),
        "digit_ratio": digit_chars / total_chars,
        "special_ratio": special_chars / total_chars,
        "at_symbol": "@" in url,
        "ip_host": ip_host,
        "https": parsed.scheme.lower() == "https",
        "punycode": "xn--" in host,
        "suspicious_words": suspicious,
    }
