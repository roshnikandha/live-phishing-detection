import pytest

from src.preprocessing.cleaning import clean_url


def test_removes_scheme_and_www():
    assert clean_url("https://www.Example.com/") == "example.com"


def test_removes_trailing_slash():
    assert clean_url("https://example.com/") == "example.com"


def test_decodes_html_entities():
    assert clean_url("example.com/&amp;test=1") == "example.com/&test=1"


def test_removes_port():
    assert clean_url("http://example.com:80/") == "example.com"


def test_strips_whitespace():
    assert clean_url("  https://example.com  ") == "example.com"


def test_lowercases_url():
    assert clean_url("HTTPS://EXAMPLE.COM/Path") == "example.com/path"


def test_repeated_html_entity_decoding():
    assert clean_url("example.com/&amp;amp;test=1") == "example.com/&test=1"


def test_non_string_input():
    with pytest.raises(TypeError):
        clean_url(None)
