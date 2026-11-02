
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from copy import deepcopy

from src.ingestion.metadata import (
    load_metadata,
    save_metadata,
    get_source_metadata,
    update_source_metadata
)

from src.ingestion.metadata import DEFAULT_METADATA


# ==========================================
# TEST 1: LOAD DEFAULT METADATA
# ==========================================

def test_load_metadata():
    with tempfile.TemporaryDirectory() as temp_dir:

        test_file = Path(temp_dir) / "ingestion_state.json"

        with patch(
            "src.ingestion.metadata.INGESTION_METADATA_FILE",
            test_file
        ):
            metadata = load_metadata()

            assert metadata == DEFAULT_METADATA
            assert test_file.exists() is False

            print("TEST 1 PASSED: Default metadata loaded.")


# ==========================================
# TEST 2: SAVE AND LOAD METADATA
# ==========================================

def test_save_and_load_metadata():
    with tempfile.TemporaryDirectory() as temp_dir:

        test_file = Path(temp_dir) / "ingestion_state.json"

        with patch(
            "src.ingestion.metadata.INGESTION_METADATA_FILE",
            test_file
        ):
            metadata = load_metadata()

            metadata["sources"]["phishtank"]["etag"] = "test-etag"

            save_metadata(metadata)

            assert test_file.exists()

            with open(test_file, "r", encoding="utf-8") as file:
                saved_data = json.load(file)

            assert saved_data["sources"]["phishtank"]["etag"] == "test-etag"

            print("TEST 2 PASSED: Metadata saved successfully.")


# ==========================================
# TEST 3: GET SOURCE METADATA
# ==========================================

def test_get_source_metadata():

    metadata = deepcopy(DEFAULT_METADATA)

    phishtank_data = get_source_metadata(
        metadata,
        "phishtank"
    )

    assert "etag" in phishtank_data
    assert "last_checked_at" in phishtank_data

    print("TEST 3 PASSED: PhishTank metadata retrieved.")


# ==========================================
# TEST 4: UPDATE SOURCE METADATA
# ==========================================

def test_update_source_metadata():

    metadata = deepcopy(DEFAULT_METADATA)

    original_metadata = metadata["sources"]["phishtank"].copy()

    update_source_metadata(
        metadata,
        "phishtank",
        {
            "etag": "new-test-etag",
            "last_checked_at": "2026-11-02T10:00:00+00:00"
        }
    )

    updated_data = metadata["sources"]["phishtank"]

    assert updated_data["etag"] == "new-test-etag"
    assert updated_data["last_checked_at"] == "2026-11-02T10:00:00+00:00"

    assert (
        updated_data["last_successful_fetch_at"]
        == original_metadata["last_successful_fetch_at"]
    )

    assert (
        updated_data["last_snapshot"]
        == original_metadata["last_snapshot"]
    )

    print("TEST 4 PASSED: Selected fields updated; other fields preserved.")


# ==========================================
# RUN ALL TESTS
# ==========================================

if __name__ == "__main__":

    test_load_metadata()
    test_save_and_load_metadata()
    test_get_source_metadata()
    test_update_source_metadata()

    print("\nAll metadata tests passed!")
