
import json
from copy import deepcopy

from src.config import INGESTION_METADATA_FILE


# ==========================================
# DEFAULT METADATA STRUCTURE
# ==========================================

DEFAULT_METADATA = {
    "sources": {
        "phishtank": {
            "etag": None,
            "last_checked_at": None,
            "last_successful_fetch_at": None,
            "last_snapshot": None
        },
        "openphish": {
            "etag": None,
            "last_checked_at": None,
            "last_successful_fetch_at": None,
            "last_snapshot": None
        },
        "tranco": {
            "etag": None,
            "last_checked_at": None,
            "last_successful_fetch_at": None,
            "last_snapshot": None
        }
    }
}


# ==========================================
# 1. LOAD METADATA
# ==========================================

def load_metadata():
    """
    Load ingestion metadata from the JSON file.

    If the file does not exist, return a fresh copy
    of the default metadata structure.
    """

    if not INGESTION_METADATA_FILE.exists():
        return deepcopy(DEFAULT_METADATA)

    with open(INGESTION_METADATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# ==========================================
# 2. SAVE METADATA
# ==========================================

def save_metadata(metadata):
    """
    Save the updated ingestion metadata to the JSON file.
    """

    INGESTION_METADATA_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(INGESTION_METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)


# ==========================================
# 3. GET SOURCE METADATA
# ==========================================

def get_source_metadata(metadata, source):
    """
    Retrieve metadata belonging to a particular ingestion source.
    """

    if source not in metadata["sources"]:
        raise ValueError(f"Unknown ingestion source: {source}")

    return metadata["sources"][source]


# ==========================================
# 4. UPDATE SOURCE METADATA
# ==========================================

def update_source_metadata(metadata, source, updates):
    """
    Update selected metadata fields for a particular source.

    Existing fields not included in updates remain unchanged.
    """

    if source not in metadata["sources"]:
        raise ValueError(f"Unknown ingestion source: {source}")

    allowed_fields = set(metadata["sources"][source])

    invalid_fields = set(updates) - allowed_fields

    if invalid_fields:
        raise ValueError(
            f"Unknown metadata fields for {source}: {invalid_fields}"
        )

    metadata["sources"][source].update(updates)

    return metadata
