
from datetime import datetime, timezone
import json
import requests

from src.config import (
    PHISHTANK_FEED_URL,
    PHISHTANK_RAW_DIR,
    USER_AGENT,
    REQUEST_TIMEOUT
)


# ==========================================
# 1. CHECK FOR FEED UPDATES
# ==========================================

def check_phishtank_update(saved_etag=None):
    """
    Check whether the PhishTank feed has changed.

    Uses a conditional HEAD request when a previous ETag exists.
    """

    headers = {
        "User-Agent": USER_AGENT
    }

    if saved_etag:
        headers["If-None-Match"] = saved_etag

    response = requests.head(
        PHISHTANK_FEED_URL,
        headers=headers,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    return response


# ==========================================
# 2. FETCH PHISHTANK FEED
# ==========================================

def fetch_phishtank_feed():
    """
    Download the latest PhishTank feed.

    Returns:
        requests.Response: Complete HTTP response.
    """

    headers = {
        "User-Agent": USER_AGENT
    }

    response = requests.get(
        PHISHTANK_FEED_URL,
        headers=headers,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    return response


# ==========================================
# 3. VALIDATE PHISHTANK FEED
# ==========================================

def validate_phishtank_feed(response):
    """
    Validate the downloaded PhishTank JSON feed.

    Checks only:
        1. Whether the response contains valid JSON.
        2. Whether the top-level structure is a list.

    Returns:
        list: All records, unchanged.

    Raises:
        ValueError: If the JSON or feed structure is invalid.
    """

    try:
        records = response.json()

    except requests.exceptions.JSONDecodeError as error:
        raise ValueError(
            "PhishTank feed is not valid JSON."
        ) from error

    if not isinstance(records, list):
        raise ValueError(
            "Expected a list of records in the PhishTank feed."
        )

    print(f"Total records received: {len(records)}")

    return records


# ==========================================
# 4. SAVE RAW SNAPSHOT
# ==========================================

def save_raw_snapshot(response):
    """
    Save the original downloaded response as a timestamped JSON snapshot.

    Returns:
        Path: Location of the saved snapshot.
    """

    PHISHTANK_RAW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(timezone.utc).strftime(
    "%Y-%m-%d_%H-%M-%S-%f"
    )

    filename = f"phishtank_{timestamp}.json"

    file_path = PHISHTANK_RAW_DIR / filename

    file_path.write_bytes(response.content)

    return file_path


# ==========================================
# 5. RUN PHISHTANK INGESTION
# ==========================================

def run_phishtank_ingestion(saved_etag=None):
    """
    Execute the PhishTank fetch-check-save workflow.

    Returns:
        dict: Ingestion result for the central orchestrator.
    """

    # Check whether the feed has changed
    head_response = check_phishtank_update(saved_etag)

    if head_response.status_code == 304:
        return {
            "source": "phishtank",
            "status": "unchanged",
            "etag": saved_etag,
            "records": None,
            "snapshot_path": None
        }

    if head_response.status_code != 200:
        raise RuntimeError(
            f"Unexpected HTTP status from PhishTank: "
            f"{head_response.status_code}"
        )

    # Download the feed if it has changed
    response = fetch_phishtank_feed()

    # Validate the downloaded records
    records = validate_phishtank_feed(response)

    # Save the original response as a raw snapshot
    snapshot_path = save_raw_snapshot(response)

    return {
        "source": "phishtank",
        "status": "updated",
        "etag": response.headers.get("ETag"),
        "records": records,
        "snapshot_path": snapshot_path
    }
