import pytest
from unittest.mock import Mock
from src.ingestion.openphish import check_openphish_update
from src.ingestion.openphish import save_openphish_snapshot
from src.ingestion.openphish import run_openphish_ingestion

from src.ingestion.openphish import validate_openphish_feed


def test_validate_openphish_feed():
    response = Mock()
    response.text = (
        "https://example.com/login\n"
        "https://suspicious-site.com/verify\n"
    )

    records = validate_openphish_feed(response)

    assert len(records) == 2
    assert records[0] == "https://example.com/login"
    assert records[1] == "https://suspicious-site.com/verify"


def test_validate_empty_openphish_feed():
    response = Mock()
    response.text = ""

    with pytest.raises(ValueError):
        validate_openphish_feed(response)


def test_validate_whitespace_openphish_feed():
    response = Mock()
    response.text = "   \n  \n"

    with pytest.raises(ValueError):
        validate_openphish_feed(response)

from unittest.mock import patch


def test_check_openphish_update():
    mock_response = Mock()
    mock_response.status_code = 304

    with patch(
        "src.ingestion.openphish.requests.head",
        return_value=mock_response
    ) as mock_head:

        response = check_openphish_update("test-etag")

        assert response.status_code == 304

        headers = mock_head.call_args.kwargs["headers"]
        assert headers["If-None-Match"] == "test-etag"

def test_save_openphish_snapshot(tmp_path):
    response = Mock()
    response.content = (
        b"https://example.com/login\n"
        b"https://suspicious-site.com/verify\n"
    )

    with patch(
        "src.ingestion.openphish.OPENPHISH_RAW_DIR",
        tmp_path
    ):
        file_path = save_openphish_snapshot(response)

    assert file_path.exists()
    assert file_path.suffix == ".txt"
    assert file_path.read_bytes() == response.content

def test_openphish_ingestion_unchanged():

    mock_response = Mock()
    mock_response.status_code = 304

    with patch(
        "src.ingestion.openphish.check_openphish_update",
        return_value=mock_response
    ), patch(
        "src.ingestion.openphish.fetch_openphish_feed"
    ) as mock_fetch, patch(
        "src.ingestion.openphish.save_openphish_snapshot"
    ) as mock_save:

        result = run_openphish_ingestion("test-etag")

    assert result["source"] == "openphish"
    assert result["status"] == "unchanged"
    assert result["etag"] == "test-etag"
    assert result["records"] is None
    assert result["snapshot_path"] is None

    mock_fetch.assert_not_called()
    mock_save.assert_not_called()

def test_openphish_ingestion_updated(tmp_path):

    mock_head_response = Mock()
    mock_head_response.status_code = 200

    mock_get_response = Mock()
    mock_get_response.status_code = 200
    mock_get_response.text = (
        "https://example.com/login\n"
        "https://suspicious-site.com/verify\n"
    )
    mock_get_response.content = mock_get_response.text.encode("utf-8")
    mock_get_response.headers = {
        "ETag": "new-test-etag"
    }

    with patch(
        "src.ingestion.openphish.check_openphish_update",
        return_value=mock_head_response
    ), patch(
        "src.ingestion.openphish.fetch_openphish_feed",
        return_value=mock_get_response
    ), patch(
        "src.ingestion.openphish.OPENPHISH_RAW_DIR",
        tmp_path
    ):

        result = run_openphish_ingestion("old-test-etag")

    assert result["source"] == "openphish"
    assert result["status"] == "updated"
    assert result["etag"] == "new-test-etag"

    assert len(result["records"]) == 2

    assert result["records"][0] == "https://example.com/login"
    assert result["records"][1] == "https://suspicious-site.com/verify"

    assert result["snapshot_path"].exists()
    assert result["snapshot_path"].suffix == ".txt"

    assert (
        result["snapshot_path"].read_bytes()
        == mock_get_response.content
    )