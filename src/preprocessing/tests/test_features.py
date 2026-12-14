import pytest

from src.preprocessing.features import extract_url_features


def test_extract_features_returns_dictionary():
    features = extract_url_features("https://example.com/login?id=123")

    assert isinstance(features, dict)


def test_extract_features_returns_31_features():
    features = extract_url_features("https://example.com/login?id=123")

    assert len(features) == 31


def test_https_detection():
    features = extract_url_features("https://example.com")

    assert features["has_https"] == 1
    assert features["has_http"] == 0


def test_http_detection():
    features = extract_url_features("http://example.com")

    assert features["has_http"] == 1
    assert features["has_https"] == 0


def test_suspicious_keyword_detection():
    features = extract_url_features("https://example.com/login")

    assert features["suspicious_keyword_count"] == 1


def test_query_detection():
    features = extract_url_features("https://example.com/page?id=1")

    assert features["has_query"] == 1
    assert features["query_length"] > 0


def test_ip_address_detection():
    features = extract_url_features("http://192.168.1.1/login")

    assert features["has_ip_address"] == 1


def test_entropy_is_non_negative():
    features = extract_url_features("https://example.com")

    assert features["url_entropy"] >= 0


def test_non_string_input():
    with pytest.raises(TypeError):
        extract_url_features(None)
