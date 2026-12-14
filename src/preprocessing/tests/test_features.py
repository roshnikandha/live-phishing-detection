from src.preprocessing.features import extract_url_features


def test_extracts_exactly_35_features():
    url = "example.com/login?user=test"

    features = extract_url_features(url)

    assert len(features) == 35


def test_feature_names_match_notebook():
    url = "example.com/login"
    features = extract_url_features(url)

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

    assert set(features.keys()) == expected_features


def test_extracts_url_lengths():
    url = "example.com/login"

    features = extract_url_features(url)

    assert features["len_url"] == len(url)
    assert features["len_host"] == len("example.com")
    assert features["len_path"] == len("/login")


def test_detects_suspicious_keywords():
    url = "example.com/login/verify"

    features = extract_url_features(url)

    assert features["n_keywords"] == 2


def test_detects_keyword_in_host():
    url = "secure-example.com/login"

    features = extract_url_features(url)

    assert features["has_keyword_host"] == 1


def test_detects_ip_address():
    url = "192.168.1.1/login"

    features = extract_url_features(url)

    assert features["is_ip"] == 1


def test_detects_php_extension():
    url = "example.com/index.php"

    features = extract_url_features(url)

    assert features["ends_php"] == 1


def test_detects_html_extension():
    url = "example.com/index.html"

    features = extract_url_features(url)

    assert features["ends_html"] == 1


def test_entropy_is_non_negative():
    url = "example.com/login"

    features = extract_url_features(url)

    assert features["entropy_url"] >= 0
    assert features["entropy_host"] >= 0
    assert features["entropy_path"] >= 0


def test_detects_double_slash_in_path():
    url = "example.com//login"

    features = extract_url_features(url)

    assert features["has_double_slash_path"] == 1


def test_detects_query_parameters():
    url = "example.com/login?user=test&id=123"

    features = extract_url_features(url)

    assert features["len_query"] == len("user=test&id=123")
    assert features["n_qmark"] == 1
    assert features["n_equals"] == 2
    assert features["n_amp"] == 1