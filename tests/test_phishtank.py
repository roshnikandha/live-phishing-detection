import json
from unittest.mock import Mock, patch
from pathlib import Path
from tempfile import TemporaryDirectory


from src.ingestion.phishtank import run_phishtank_ingestion

# ==========================================
# TEST 1: UNCHANGED FEED (HTTP 304)
# ==========================================

def test_phishtank_unchanged():

    mock_response = Mock()
    mock_response.status_code = 304

    with patch(
        "src.ingestion.phishtank.requests.head",
        return_value=mock_response
    ) as mock_head, patch(
        "src.ingestion.phishtank.requests.get"
    ) as mock_get, patch(
        "src.ingestion.phishtank.save_raw_snapshot"
    ) as mock_save:

        result = run_phishtank_ingestion(
            saved_etag="old-test-etag"
        )

        # Verify HEAD request was made
        mock_head.assert_called_once()

        # Verify GET was not called
        mock_get.assert_not_called()

        # Verify no snapshot was saved
        mock_save.assert_not_called()

        # Verify returned result
        assert result["source"] == "phishtank"
        assert result["status"] == "unchanged"
        assert result["etag"] == "old-test-etag"
        assert result["records"] is None
        assert result["snapshot_path"] is None

        print("PHISHTANK TEST 1 PASSED: 304 handled correctly.")
# ==========================================
# TEST 2: UPDATED FEED (HTTP 200)
# ==========================================

def test_phishtank_updated():

    sample_records = [
        {
            "phish_id": 12345,
            "url": "https://example-test.com"
        },
        {
            "phish_id": 12346,
            "url": "https://another-test.com"
        }
    ]

    sample_content = json.dumps(sample_records).encode("utf-8")

    mock_head = Mock()
    mock_head.status_code = 200

    mock_get = Mock()
    mock_get.status_code = 200
    mock_get.content = sample_content
    mock_get.headers = {"ETag": "new-test-etag"}
    mock_get.json.return_value = sample_records

    with TemporaryDirectory() as temp_dir:

        test_raw_dir = Path(temp_dir) / "phishtank"

        with patch(
            "src.ingestion.phishtank.check_phishtank_update",
            return_value=mock_head
        ), patch(
            "src.ingestion.phishtank.fetch_phishtank_feed",
            return_value=mock_get
        ), patch(
            "src.ingestion.phishtank.PHISHTANK_RAW_DIR",
            test_raw_dir
        ):

            result = run_phishtank_ingestion(
                saved_etag="old-test-etag"
            )

            assert result["status"] == "updated"
            assert result["etag"] == "new-test-etag"
            assert result["records"] == sample_records

            # Verify snapshot exists
            snapshot_path = result["snapshot_path"]

            assert snapshot_path.exists()

            # Verify original response bytes were saved
            assert snapshot_path.read_bytes() == sample_content

            print("PHISHTANK TEST 2 PASSED: Updated feed saved correctly.")


# ==========================================
# TEST 3: INVALID JSON
# ==========================================

def test_phishtank_invalid_json():

    mock_head = Mock()
    mock_head.status_code = 200

    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.content = b"{invalid json"
    mock_response.headers = {"ETag": "invalid-test-etag"}

    # Simulate JSON decoding failure
    import requests

    mock_response.json.side_effect = requests.exceptions.JSONDecodeError(
        "Invalid JSON",
        "{invalid json",
        1
    )

    with patch(
        "src.ingestion.phishtank.check_phishtank_update",
        return_value=mock_head
    ), patch(
        "src.ingestion.phishtank.fetch_phishtank_feed",
        return_value=mock_response
    ), patch(
        "src.ingestion.phishtank.save_raw_snapshot"
    ) as mock_save:

        try:
            run_phishtank_ingestion(
                saved_etag="old-test-etag"
            )

            assert False, "Expected ValueError was not raised."

        except ValueError as error:

            assert str(error) == "PhishTank feed is not valid JSON."

        # Ensure invalid data was not saved
        mock_save.assert_not_called()

        print("PHISHTANK TEST 3 PASSED: Invalid JSON rejected.")



if __name__ == "__main__":
    test_phishtank_unchanged()
    test_phishtank_updated()
    test_phishtank_invalid_json()
    print("\nPhishTank tests passed!")
