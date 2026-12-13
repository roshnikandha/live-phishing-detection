from datetime import datetime, timezone

import requests

from src.config import (
    OPENPHISH_FEED_URL,
    OPENPHISH_RAW_DIR,
    USER_AGENT,
    REQUEST_TIMEOUT
)

# ==========================================
# 1. CHECK FOR FEED UPDATES
# ==========================================

def check_openphish_update(saved_etag=None):
    """
    Check whether the OpenPhish feed has changed.

    Uses a conditional HEAD request when a previous ETag exists.
    """

    headers = {
        "User-Agent": USER_AGENT
    }

    if saved_etag:
        headers["If-None-Match"] = saved_etag

    response = requests.head(
        OPENPHISH_FEED_URL,
        headers=headers,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    return response

# ==========================================
# 2. FETCH OPENPHISH FEED
# ==========================================

def fetch_openphish_feed():
    """
    Download the latest OpenPhish feed.

    Returns:
        requests.Response: Complete HTTP response.
    """

    headers = {
        "User-Agent": USER_AGENT
    }

    response = requests.get(
        OPENPHISH_FEED_URL,
        headers=headers,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    return response

# ==========================================
# 3. VALIDATE OPENPHISH FEED
# ==========================================

def validate_openphish_feed(response):
    """
    Validate the downloaded OpenPhish text feed.

    Checks:
        1. Whether the response contains non-empty text.
        2. Whether the feed contains URL entries.

    Returns:
        list: URL records from the feed.

    Raises:
        ValueError: If the feed is empty or has an invalid structure.
    """

    content = response.text

    if not content.strip():
        raise ValueError(
            "OpenPhish feed is empty."
        )

    records = content.splitlines()

    if not records:
        raise ValueError(
            "No records found in the OpenPhish feed."
        )

    print(f"Total records received: {len(records)}")

    return records

# ==========================================
# 4. SAVE RAW SNAPSHOT
# ==========================================

def save_openphish_snapshot(response):
    """
    Save the original downloaded OpenPhish response
    as a timestamped text snapshot.

    Returns:
        Path: Location of the saved snapshot.
    """

    OPENPHISH_RAW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y-%m-%d_%H-%M-%S-%f"
    )

    filename = f"openphish_{timestamp}.txt"

    file_path = OPENPHISH_RAW_DIR / filename

    file_path.write_bytes(response.content)

    return file_path

# ==========================================
# 5. RUN OPENPHISH INGESTION
# ==========================================

def run_openphish_ingestion(saved_etag=None):
    """
    Execute the OpenPhish fetch-check-save workflow.

    Returns:
        dict: Ingestion result for the central orchestrator.
    """

    # Check whether the feed has changed
    head_response = check_openphish_update(saved_etag)

    if head_response.status_code == 304:
        return {
            "source": "openphish",
            "status": "unchanged",
            "etag": saved_etag,
            "records": None,
            "snapshot_path": None
        }

    # Proceed only if the server reports an available feed
    if head_response.status_code != 200:
        raise RuntimeError(
            f"Unexpected HTTP status from OpenPhish: "
            f"{head_response.status_code}"
        )

    # Download the feed
    response = fetch_openphish_feed()

    # Validate the downloaded records
    records = validate_openphish_feed(response)

    # Save the original response as a raw snapshot
    snapshot_path = save_openphish_snapshot(response)

    return {
        "source": "openphish",
        "status": "updated",
        "etag": response.headers.get("ETag"),
        "records": records,
        "snapshot_path": snapshot_path
    }