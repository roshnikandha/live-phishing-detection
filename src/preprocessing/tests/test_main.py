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


def test_preprocess_url_returns_35_features():
    result = preprocess_url("https://example.com/login")

    assert len(result["features"]) == 35


def test_preprocess_url_features_are_dictionary():
    result = preprocess_url("https://example.com")

    assert isinstance(result["features"], dict)


def test_preprocess_url_features_match_notebook():
    result = preprocess_url("https://example.com/login")

    expected_features = {
        "len_url",
        "len_host",
        "len_path",
        "len_query",
        "n_labels",
        "n_subdomains",
        "len_reg_domain",
        "tld_len",
        "longest_label",
        "is_ip",
        "n_hyphen_host",
        "n_digit_host",
        "digit_ratio_host",
        "entropy_host",
        "path_depth",
        "n_dot_path",
        "n_digit_url",
        "digit_ratio_url",
        "letter_ratio_url",
        "n_special",
        "special_ratio",
        "n_hyphen_url",
        "n_underscore",
        "n_equals",
        "n_qmark",
        "n_amp",
        "n_at",
        "n_percent",
        "has_double_slash_path",
        "entropy_url",
        "entropy_path",
        "n_keywords",
        "has_keyword_host",
        "ends_php",
        "ends_html",
    }

    assert set(result["features"].keys()) == expected_features


def test_preprocess_url_non_string_input():
    with pytest.raises(TypeError):
        preprocess_url(None)