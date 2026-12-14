import tldextract


# Match the private Public Suffix List handling used by the hybrid model.
_tld_extractor = tldextract.TLDExtract(
    include_psl_private_domains=True
)


def extract_tld(url: str) -> str:
    """
    Extract the public suffix (TLD) from a URL.

    Examples:
        https://www.google.com -> com
        https://mail.example.co.uk -> co.uk
        https://abc.blogspot.com -> blogspot.com
    """
    if not isinstance(url, str):
        raise TypeError("URL must be a string")

    url = url.strip()

    if not url:
        return ""

    result = _tld_extractor(url)
    return result.suffix
