
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from src.ingestion.metadata import (
    DEFAULT_METADATA,
    save_metadata,
    load_metadata,
)

from src.ingestion.main import main


# ==========================================
# HELPER: MOCK UNCHANGED SOURCE
# ==========================================

def mock_unchanged_source(source):
    return {
        "source": source,
        "status": "unchanged",
        "etag": None,
        "records": None,
        "snapshot_path": None,
    }


# ==========================================
# TEST 1: COMPLETE PIPELINE — UNCHANGED FEED
# ==========================================

def test_integration_unchanged():

    with TemporaryDirectory() as temp_dir:

        temp_path = Path(temp_dir)
        metadata_file = temp_path / "ingestion_state.json"
        raw_dir = temp_path / "raw"

        # Prepare previous metadata
        metadata = deepcopy(DEFAULT_METADATA)

        metadata["sources"]["phishtank"] = {
            "etag": "old-test-etag",
            "last_checked_at": "2026-11-01T10:00:00+00:00",
            "last_successful_fetch_at": "2026-11-01T09:00:00+00:00",
            "last_snapshot": "old_snapshot.json",
        }

        with patch(
            "src.ingestion.metadata.INGESTION_METADATA_FILE",
            metadata_file,
        ), patch(
            "src.ingestion.phishtank.PHISHTANK_RAW_DIR",
            raw_dir,
        ), patch(
            "src.ingestion.main.run_openphish_ingestion",
            return_value=mock_unchanged_source("openphish"),
        ), patch(
            "src.ingestion.main.run_tranco_ingestion",
            return_value=mock_unchanged_source("tranco"),
        ):

            save_metadata(metadata)

            mock_head_response = Mock()
            mock_head_response.status_code = 304

            with patch(
                "src.ingestion.phishtank.requests.head",
                return_value=mock_head_response,
            ) as mock_head, patch(
                "src.ingestion.phishtank.requests.get",
            ) as mock_get:

                # Run the actual main pipeline
                main()

                # Confirm HEAD received the previous ETag
                sent_headers = mock_head.call_args.kwargs["headers"]

                assert sent_headers["If-None-Match"] == "old-test-etag"

                # Confirm no GET request happened
                mock_get.assert_not_called()

            # Read metadata after the pipeline
            updated_metadata = load_metadata()
            phishtank = updated_metadata["sources"]["phishtank"]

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

            # No new snapshot directory should be created
            assert not raw_dir.exists()

            print(
                "INTEGRATION TEST 1 PASSED: "
                "Unchanged feed workflow."
            )


# ==========================================
# TEST 2: COMPLETE PIPELINE — UPDATED FEED
# ==========================================

def test_integration_updated():

    with TemporaryDirectory() as temp_dir:

        temp_path = Path(temp_dir)
        metadata_file = temp_path / "ingestion_state.json"
        raw_dir = temp_path / "raw"

        # Prepare previous metadata
        metadata = deepcopy(DEFAULT_METADATA)

        metadata["sources"]["phishtank"] = {
            "etag": "old-test-etag",
            "last_checked_at": "2026-11-01T10:00:00+00:00",
            "last_successful_fetch_at": "2026-11-01T09:00:00+00:00",
            "last_snapshot": "old_snapshot.json",
        }

        # Prepare a small sample feed
        sample_records = [
            {
                "phish_id": 12345,
                "url": "https://example-test.com",
            },
            {
                "phish_id": 12346,
                "url": "https://another-test.com",
            },
        ]

        sample_content = json.dumps(sample_records).encode("utf-8")

        # Mock HEAD response
        mock_head_response = Mock()
        mock_head_response.status_code = 200

        # Mock GET response
        mock_get_response = Mock()
        mock_get_response.status_code = 200
        mock_get_response.content = sample_content
        mock_get_response.headers = {
            "ETag": "new-test-etag",
        }
        mock_get_response.json.return_value = sample_records

        with patch(
            "src.ingestion.metadata.INGESTION_METADATA_FILE",
            metadata_file,
        ), patch(
            "src.ingestion.phishtank.PHISHTANK_RAW_DIR",
            raw_dir,
        ), patch(
            "src.ingestion.main.run_openphish_ingestion",
            return_value=mock_unchanged_source("openphish"),
        ), patch(
            "src.ingestion.main.run_tranco_ingestion",
            return_value=mock_unchanged_source("tranco"),
        ):

            save_metadata(metadata)

            with patch(
                "src.ingestion.phishtank.requests.head",
                return_value=mock_head_response,
            ) as mock_head, patch(
                "src.ingestion.phishtank.requests.get",
                return_value=mock_get_response,
            ) as mock_get:

                # Run the actual main pipeline
                main()

                # Verify previous ETag was sent
                sent_headers = mock_head.call_args.kwargs["headers"]

                assert sent_headers["If-None-Match"] == "old-test-etag"

                # Verify GET was called
                mock_get.assert_called_once()

            # Verify snapshot was saved
            snapshots = list(raw_dir.glob("*.json"))

            assert len(snapshots) == 1

            saved_records = json.loads(
                snapshots[0].read_text(encoding="utf-8")
            )

            assert saved_records == sample_records

            # Verify updated metadata
            updated_metadata = load_metadata()
            phishtank = updated_metadata["sources"]["phishtank"]

            assert phishtank["etag"] == "new-test-etag"
            assert phishtank["last_snapshot"] == snapshots[0].name

            assert (
                phishtank["last_checked_at"]
                != "2026-11-01T10:00:00+00:00"
            )

            assert (
                phishtank["last_successful_fetch_at"]
                != "2026-11-01T09:00:00+00:00"
            )

            print(
                "INTEGRATION TEST 2 PASSED: "
                "Updated feed workflow."
            )


# ==========================================
# RUN ALL INTEGRATION TESTS
# ==========================================

if __name__ == "__main__":

    test_integration_unchanged()
    test_integration_updated()

    print("\nAll integration tests passed!")
