import math
import re
from collections import Counter

import tldextract


# Avoid network requests for the Public Suffix List.
ext = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True
)


# Suspicious keywords used in the notebook
KEYWORDS = [
    "login", "signin", "secure", "account", "update", "verify",
    "confirm", "password", "bank", "paypal", "support", "billing",
    "wallet", "webmail", "invoice", "service", "security", "auth",
    "recover", "unlock"
]


# IP address pattern used in the notebook
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


# Calculate Shannon entropy
def entropy(s):
    if not s:
        return 0.0

    n = len(s)

    return -sum(
        (v / n) * math.log2(v / n)
        for v in Counter(s).values()
    )


# Cache extracted hostname components
_ext_cache = {}


def split_host(host):
    if host not in _ext_cache:
        r = ext(host)

        _ext_cache[host] = (
            r.subdomain,
            r.domain,
            r.suffix
        )

    return _ext_cache[host]


# Extract features from a cleaned URL
def extract_url_features(url: str) -> dict:
    canon = url

    # Extract hostname from the cleaned URL
    m = re.search(r"[/?#]", canon)

    host = canon[:m.start()] if m else canon

    # Extract path and query
    tail = canon[m.start():] if m else ""

    path, _, query = tail.partition("?")

    # Extract domain components
    sub, dom, suf = split_host(host)

    # Check whether hostname is an IP address
    is_ip = bool(IP_RE.match(host))

    labels = host.split(".")

    # URL character counts
    n = max(len(canon), 1)

    n_dig = sum(c.isdigit() for c in canon)
    n_let = sum(c.isalpha() for c in canon)

    n_spec = len(canon) - n_dig - n_let

    # Host character counts
    hd = sum(c.isdigit() for c in host)

    features = {
        "len_url": len(canon),
        "len_host": len(host),
        "len_path": len(path),
        "len_query": len(query),

        "n_labels": len(labels),

        "n_subdomains": (
            0
            if (is_ip or not suf)
            else (len(sub.split(".")) if sub else 0)
        ),

        "len_reg_domain": len(dom),
        "tld_len": len(suf),
        "longest_label": max(len(x) for x in labels),

        "is_ip": int(is_ip),

        "n_hyphen_host": host.count("-"),
        "n_digit_host": hd,

        "digit_ratio_host": hd / max(len(host), 1),

        "entropy_host": entropy(host),

        "path_depth": path.count("/"),
        "n_dot_path": path.count("."),

        "n_digit_url": n_dig,
        "digit_ratio_url": n_dig / n,

        "letter_ratio_url": n_let / n,

        "n_special": n_spec,
        "special_ratio": n_spec / n,

        "n_hyphen_url": canon.count("-"),
        "n_underscore": canon.count("_"),
        "n_equals": canon.count("="),
        "n_qmark": canon.count("?"),
        "n_amp": canon.count("&"),
        "n_at": canon.count("@"),
        "n_percent": canon.count("%"),

        "has_double_slash_path": int("//" in path),

        "entropy_url": entropy(canon),
        "entropy_path": entropy(path),

        "n_keywords": sum(
            canon.count(k) for k in KEYWORDS
        ),

        "has_keyword_host": int(
            any(k in host for k in KEYWORDS)
        ),

        "ends_php": int(path.endswith(".php")),

        "ends_html": int(
            path.endswith((".html", ".htm"))
        ),
    }

    return features