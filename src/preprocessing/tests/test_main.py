import pytest

from src.preprocessing.main import preprocess_url


def test_preprocess_url_returns_expected_keys():
    result = preprocess_url("https://example.com/login")

    assert "original_url" in result
    assert "cleaned_url" in result
    assert "features" in result


def test_preprocess_url_cleans_url():
    result = preprocess_url(" HTTPS://WWW.Example.com/login/ ")

    assert result["cleaned_url"] == "example.com/login"


def test_preprocess_url_preserves_https():
    result = preprocess_url("https://example.com/login")

    assert result["features"]["has_https"] == 1
    assert result["features"]["has_http"] == 0


def test_preprocess_url_preserves_http():
    result = preprocess_url("http://example.com/login")

    assert result["features"]["has_http"] == 1
    assert result["features"]["has_https"] == 0


def test_preprocess_url_without_scheme():
    result = preprocess_url("example.com/login")

    assert result["features"]["has_https"] == 0
    assert result["features"]["has_http"] == 0


def test_preprocess_url_features_are_dictionary():
    result = preprocess_url("https://example.com")

    assert isinstance(result["features"], dict)


def test_preprocess_url_non_string_input():
    with pytest.raises(TypeError):
        preprocess_url(None)
