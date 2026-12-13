from datetime import datetime, timezone
import csv
import io

import requests

from src.config import (
    TRANCO_LATEST_API_URL,
    TRANCO_RAW_DIR,
    USER_AGENT,
    REQUEST_TIMEOUT,
)


# ==========================================
# 1. FETCH LATEST TRANCO LIST METADATA
# ==========================================

def fetch_tranco_metadata():
    """
    Fetch metadata for the latest available Tranco list.

    Returns:
        dict: Metadata containing list ID and download URL.
    """

    headers = {
        "User-Agent": USER_AGENT
    }

    response = requests.get(
        TRANCO_LATEST_API_URL,
        headers=headers,
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    metadata = response.json()

    if not metadata.get("available"):
        raise ValueError(
            "The latest Tranco list is not available."
        )

    if not metadata.get("list_id"):
        raise ValueError(
            "Tranco metadata does not contain a list ID."
        )

    if not metadata.get("download"):
        raise ValueError(
            "Tranco metadata does not contain a download URL."
        )

    return metadata


# ==========================================
# 2. DOWNLOAD TRANCO CSV
# ==========================================

def fetch_tranco_list(download_url):
    """
    Download the Tranco CSV list.

    Returns:
        requests.Response: Downloaded CSV response.
    """

    headers = {
        "User-Agent": USER_AGENT
    }

    response = requests.get(
        download_url,
        headers=headers,
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    return response


# ==========================================
# 3. VALIDATE TRANCO CSV
# ==========================================

def validate_tranco_list(response):
    """
    Validate and parse the Tranco CSV.

    Expected format:
        rank,domain

    Example:
        1,google.com
        2,facebook.com

    Returns:
        list[dict]: Parsed rank and domain records.
    """

    content = response.content

    if not content.strip():
        raise ValueError(
            "Tranco list is empty."
        )

    try:
        decoded_content = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            "Tranco list is not valid UTF-8."
        ) from exc

    reader = csv.reader(
        io.StringIO(decoded_content)
    )

    records = []

    for row_number, row in enumerate(reader, start=1):

        if len(row) != 2:
            raise ValueError(
                f"Invalid Tranco CSV row at line {row_number}: "
                f"expected 2 columns, received {len(row)}."
            )

        rank_value = row[0].strip()
        domain = row[1].strip().lower()

        try:
            rank = int(rank_value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid rank at line {row_number}: "
                f"{rank_value}"
            ) from exc

        if rank <= 0:
            raise ValueError(
                f"Rank must be positive at line {row_number}."
            )

        if not domain:
            raise ValueError(
                f"Domain is empty at line {row_number}."
            )

        records.append({
            "rank": rank,
            "domain": domain,
        })

    if not records:
        raise ValueError(
            "No records found in the Tranco list."
        )

    print(
        f"Total Tranco records received: {len(records)}"
    )

    return records


# ==========================================
# 4. SAVE RAW SNAPSHOT
# ==========================================

def save_tranco_snapshot(response, list_id):
    """
    Save the original Tranco CSV as a timestamped snapshot.

    Returns:
        Path: Location of the saved snapshot.
    """

    TRANCO_RAW_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y-%m-%d_%H-%M-%S-%f"
    )

    filename = f"tranco_{list_id}_{timestamp}.csv"

    file_path = TRANCO_RAW_DIR / filename

    file_path.write_bytes(response.content)

    return file_path


# ==========================================
# 5. RUN TRANCO INGESTION
# ==========================================

def run_tranco_ingestion(saved_etag=None):
    """
    Execute the Tranco fetch-check-download-validate-save workflow.

    For Tranco, saved_etag represents the previously stored list ID.

    Returns:
        dict: Ingestion result for the central orchestrator.
    """

    # Fetch latest list metadata
    metadata = fetch_tranco_metadata()

    current_list_id = metadata["list_id"]

    # Check whether the list ID has changed
    if saved_etag == current_list_id:

        print(
            "Tranco list has not changed."
        )

        return {
            "source": "tranco",
            "status": "unchanged",
            "etag": current_list_id,
            "records": None,
            "snapshot_path": None,
        }

    # Download the list
    response = fetch_tranco_list(
        metadata["download"]
    )

    # Validate and parse the CSV
    records = validate_tranco_list(response)

    # Save original CSV snapshot
    snapshot_path = save_tranco_snapshot(
        response,
        current_list_id,
    )

    return {
        "source": "tranco",
        "status": "updated",
        "etag": current_list_id,
        "list_id": current_list_id,
        "download_url": metadata["download"],
        "records": records,
        "snapshot_path": snapshot_path,
    }