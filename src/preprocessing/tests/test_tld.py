from src.preprocessing.tld import extract_tld


def test_extract_tld_com():
    assert extract_tld("https://example.com/login") == "com"


def test_extract_tld_co_uk():
    assert extract_tld("https://example.co.uk/login") == "co.uk"


def test_extract_tld_ip_address():
    assert extract_tld("http://209.141.57.175/") == ""