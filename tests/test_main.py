
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, Mock

from src.ingestion.metadata import (
    DEFAULT_METADATA,
    load_metadata,
    save_metadata
)
from src.ingestion.main import main


def mock_unchanged_source(source):
    """Return a simulated unchanged-feed result."""
    return {
        "source": source,
        "status": "unchanged",
        "etag": None,
        "records": None,
        "snapshot_path": None
    }


def test_unchanged_feed():

    with TemporaryDirectory() as temp_dir:

        test_metadata_file = (
            Path(temp_dir) / "ingestion_state.json"
        )

        # Create initial test metadata
        metadata = deepcopy(DEFAULT_METADATA)

        metadata["sources"]["phishtank"] = {
            "etag": "old-test-etag",
            "last_checked_at": "2026-11-01T10:00:00+00:00",
            "last_successful_fetch_at": "2026-11-01T09:00:00+00:00",
            "last_snapshot": "old_snapshot.json"
        }

        with patch(
            "src.ingestion.metadata.INGESTION_METADATA_FILE",
            test_metadata_file
        ):

            save_metadata(metadata)

            # Mock PhishTank returning HTTP 304
            mock_result = {
                "source": "phishtank",
                "status": "unchanged",
                "etag": "old-test-etag",
                "records": None,
                "snapshot_path": None
            }

            with patch(
                "src.ingestion.main.run_phishtank_ingestion",
                return_value=mock_result
            ) as mock_ingestion, patch(
                "src.ingestion.main.run_openphish_ingestion",
                return_value=mock_unchanged_source("openphish")
            ), patch(
                "src.ingestion.main.run_tranco_ingestion",
                return_value=mock_unchanged_source("tranco")
            ):

                main()

                # Confirm ingestion was called with saved ETag
                mock_ingestion.assert_called_once_with(
                    "old-test-etag"
                )

            # Read the updated test metadata
            updated_metadata = load_metadata()

            phishtank = updated_metadata["sources"]["phishtank"]

            # Verify only last_checked_at changed
            assert phishtank["etag"] == "old-test-etag"

            assert (
                phishtank["last_successful_fetch_at"]
                == "2026-11-01T09:00:00+00:00"
            )

            assert phishtank["last_snapshot"] == "old_snapshot.json"

            assert (
                phishtank["last_checked_at"]
                != "2026-11-01T10:00:00+00:00"
            )

            print(
                "304 TEST PASSED: Only last_checked_at was updated."
            )


def test_updated_feed():

    with TemporaryDirectory() as temp_dir:

        temp_path = Path(temp_dir)

        test_metadata_file = temp_path / "ingestion_state.json"
        test_raw_dir = temp_path / "raw"

        # Create initial metadata with an old ETag
        metadata = deepcopy(DEFAULT_METADATA)

        metadata["sources"]["phishtank"] = {
            "etag": "old-test-etag",
            "last_checked_at": "2026-11-01T10:00:00+00:00",
            "last_successful_fetch_at": "2026-11-01T09:00:00+00:00",
            "last_snapshot": "old_snapshot.json"
        }

        # Small sample feed
        sample_records = [
            {
                "phish_id": 12345,
                "url": "https://example-phishing-test.com",
                "verified": "yes"
            },
            {
                "phish_id": 12346,
                "url": "https://another-phishing-test.com",
                "verified": "yes"
            }
        ]

        sample_content = json.dumps(sample_records).encode("utf-8")

        # Create a mock GET response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.content = sample_content
        mock_response.headers = {
            "ETag": "new-test-etag"
        }
        mock_response.json.return_value = sample_records

        # Create a mock HEAD response
        mock_head_response = Mock()
        mock_head_response.status_code = 200

        with patch(
            "src.ingestion.metadata.INGESTION_METADATA_FILE",
            test_metadata_file
        ), patch(
            "src.config.PHISHTANK_RAW_DIR",
            test_raw_dir
        ):

            # Save initial metadata
            save_metadata(metadata)

            # Simulate snapshot creation for this test
            test_raw_dir.mkdir(parents=True, exist_ok=True)

            snapshot_path = test_raw_dir / "test_snapshot.json"
            snapshot_path.write_bytes(sample_content)

            with patch(
                "src.ingestion.main.run_phishtank_ingestion",
                return_value={
                    "source": "phishtank",
                    "status": "updated",
                    "etag": "new-test-etag",
                    "records": sample_records,
                    "snapshot_path": snapshot_path
                }
            ) as mock_ingestion, patch(
                "src.ingestion.main.run_openphish_ingestion",
                return_value=mock_unchanged_source("openphish")
            ), patch(
                "src.ingestion.main.run_tranco_ingestion",
                return_value=mock_unchanged_source("tranco")
            ):

                main()

                mock_ingestion.assert_called_once_with(
                    "old-test-etag"
                )

            # Read updated metadata
            updated_metadata = load_metadata()

            phishtank = updated_metadata["sources"]["phishtank"]

            # Verify updated metadata
            assert phishtank["etag"] == "new-test-etag"

            assert (
                phishtank["last_checked_at"]
                != "2026-11-01T10:00:00+00:00"
            )

            assert (
                phishtank["last_successful_fetch_at"]
                != "2026-11-01T09:00:00+00:00"
            )

            assert phishtank["last_snapshot"] == "test_snapshot.json"

            # Verify snapshot exists and contains the sample feed
            assert snapshot_path.exists()

            saved_records = json.loads(
                snapshot_path.read_text(encoding="utf-8")
            )

            assert saved_records == sample_records

            print(
                "200 TEST PASSED: Updated feed metadata and snapshot verified."
            )


if __name__ == "__main__":
    test_unchanged_feed()
    test_updated_feed()
    print("\nAll main pipeline scenario checks passed!")
