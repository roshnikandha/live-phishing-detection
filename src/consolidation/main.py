import csv
import json
import re
from datetime import datetime
from pathlib import Path

from numpy import record
import pandas as pd




from src.config import (
    PHISHTANK_RAW_DIR,
    OPENPHISH_RAW_DIR,
    TRANCO_RAW_DIR,
    PROCESSED_DATA_DIR,
    CONSOLIDATED_DATA_FILE,
)

# ---------------------------------------------------------
# 2. SNAPSHOT TIMESTAMP HANDLING
# ---------------------------------------------------------

def parse_snapshot_timestamp(filename: str) -> datetime:
    """
    Extract timestamp from snapshot filename.

    Supported examples:
    phishtank_2026-12-13_14-17-40-681708.json
    openphish_2026-12-13_14-17-40-834624.txt
    tranco_XNGVN_2026-12-13_14-52-12-783264.csv
    """

    match = re.search(
        r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(?:-\d{6})?)",
        filename,
    )

    if not match:
        raise ValueError(
            f"Could not extract timestamp from filename: {filename}"
        )

    timestamp_string = match.group(1)

    formats = [
        "%Y-%m-%d_%H-%M-%S-%f",
        "%Y-%m-%d_%H-%M-%S",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(timestamp_string, fmt)
        except ValueError:
            continue

    raise ValueError(
        f"Invalid timestamp format in filename: {filename}"
    )


def get_latest_snapshot(directory: Path, pattern: str) -> tuple[Path, datetime]:
    """
    Select the latest snapshot from a directory using its filename timestamp.
    """

    files = list(directory.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No files matching '{pattern}' found in {directory}"
        )

    files_with_timestamps = []

    for file_path in files:
        timestamp = parse_snapshot_timestamp(file_path.name)
        files_with_timestamps.append((file_path, timestamp))

    latest_file, latest_timestamp = max(
        files_with_timestamps,
        key=lambda item: item[1],
    )

    print(f"Selected latest snapshot: {latest_file.name}")

    return latest_file, latest_timestamp


# ---------------------------------------------------------
# 3. DOMAIN EXTRACTION
# ---------------------------------------------------------

def extract_domain(url: str) -> str | None:
    """
    Extract hostname/domain from a URL.
    """

    if not url:
        return None

    from urllib.parse import urlparse

    try:
        parsed_url = urlparse(url.strip())

        # Handle URLs without an explicit scheme.
        if not parsed_url.netloc:
            parsed_url = urlparse("//" + url.strip())

        domain = parsed_url.hostname

        if domain:
            return domain.lower().strip(".")

    except Exception:
        return None

    return None


# ---------------------------------------------------------
# 4. RECORD DEDUPLICATION
# ---------------------------------------------------------


def add_record(records: dict, record: dict) -> None:
    """
    Add a record while deduplicating by URL or domain.

    URL records are deduplicated by exact URL.
    Domain records are deduplicated by domain name.
    If a URL occurs in multiple feeds, source names are combined.
    """

    # Create the appropriate deduplication key.
    if record["record_type"] == "url":
        key = ("url", record["url"])
    else:
        key = ("domain", record["domain"])

    # If this is a new record, store it.
    if key not in records:
        records[key] = record
        return

    # If the record already exists, merge the information.
    existing_record = records[key]

    # Combine source names.
    existing_sources = set(existing_record["source"].split(";"))
    new_sources = set(record["source"].split(";"))

    combined_sources = existing_sources.union(new_sources)

    existing_record["source"] = ";".join(
        sorted(combined_sources)
    )

    # Verified PhishTank labels take precedence over feed-reported labels.
    status_priority = {
        "unverified": 0,
        "feed_reported": 1,
        "verified": 2,
    }

    if (
        status_priority.get(record["label_status"], 0)
        > status_priority.get(existing_record["label_status"], 0)
    ):
        existing_record["label_status"] = record["label_status"]

    # Keep the earliest snapshot timestamp for the deduplicated record.
    existing_timestamp = existing_record["ingestion_timestamp"]
    new_timestamp = record["ingestion_timestamp"]

    if new_timestamp < existing_timestamp:
        existing_record["ingestion_timestamp"] = new_timestamp



# ---------------------------------------------------------
# 5. PHISHTANK CONSOLIDATION
# ---------------------------------------------------------

def consolidate_phishtank(records: dict) -> None:
    """
    Read the latest PhishTank JSON snapshot.
    """

    file_path, snapshot_timestamp = get_latest_snapshot(
        PHISHTANK_RAW_DIR,
        "phishtank_*.json",
    )

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    timestamp_string = snapshot_timestamp.isoformat()

    for item in data:
        url = item.get("url")

        if not url:
            continue

        url = url.strip()
        domain = extract_domain(url)

        verified_value = str(
            item.get("verified", "")
        ).strip().lower()

        label_status = (
            "verified"
            if verified_value == "yes"
            else "feed_reported"
        )

        record = {
            "url": url,
            "domain": domain,
            "source": "phishtank",
            "label": "phishing",
            "label_status": label_status,
            "record_type": "url",
            "ingestion_timestamp": timestamp_string,
        }

        add_record(records, record)


# ---------------------------------------------------------
# 6. OPENPHISH CONSOLIDATION
# ---------------------------------------------------------

def consolidate_openphish(records: dict) -> None:
    """
    Read the latest OpenPhish text snapshot.
    """

    file_path, snapshot_timestamp = get_latest_snapshot(
        OPENPHISH_RAW_DIR,
        "openphish_*.txt",
    )

    timestamp_string = snapshot_timestamp.isoformat()

    with open(file_path, "r", encoding="utf-8") as file:
        urls = file.readlines()

    for line in urls:
        url = line.strip()

        if not url:
            continue

        domain = extract_domain(url)

        record = {
            "url": url,
            "domain": domain,
            "source": "openphish",
            "label": "phishing",
            "label_status": "feed_reported",
            "record_type": "url",
            "ingestion_timestamp": timestamp_string,
        }

        add_record(records, record)


# ---------------------------------------------------------
# 7. TRANCO CONSOLIDATION
# ---------------------------------------------------------

def consolidate_tranco(records: dict) -> None:
    """
    Read the latest Tranco CSV snapshot.

    Select the top 40,000 ranked domains, convert them into
    HTTPS root URLs, and exclude domains already present in
    the phishing dataset.

    Tranco labels remain benign_candidate and unverified.
    """

    file_path, snapshot_timestamp = get_latest_snapshot(
        TRANCO_RAW_DIR,
        "tranco_*.csv",
    )

    timestamp_string = snapshot_timestamp.isoformat()

    limit = 40_000
    selected_rank_count = 0
    added_count = 0
    skipped_count = 0

    # Collect domains already labeled as phishing.
    phishing_domains = {
        record["domain"].strip().lower()
        for record in records.values()
        if record["label"] == "phishing"
        and record["record_type"] == "url"
        and record["domain"]
    }

    with open(
        file_path,
        "r",
        encoding="utf-8",
        newline="",
    ) as file:

        reader = csv.reader(file)

        for row in reader:

            if selected_rank_count >= limit:
                break

            if len(row) < 2:
                continue

            rank = row[0].strip()
            domain = row[1].strip().lower()

            if not rank or not domain:
                continue

            # Count valid Tranco entries among the top 40,000.
            selected_rank_count += 1

            # Exclude domains already labeled as phishing.
            if domain in phishing_domains:
                skipped_count += 1
                continue

            url = f"https://{domain}/"

            record = {
                "url": url,
                "domain": domain,
                "source": "tranco",
                "label": "benign_candidate",
                "label_status": "unverified",
                "record_type": "url",
                "ingestion_timestamp": timestamp_string,
            }

            add_record(records, record)
            added_count += 1

    print(f"Top Tranco entries considered: {selected_rank_count}")
    print(f"Tranco URLs added: {added_count}")
    print(f"Tranco domains skipped: {skipped_count}")


# ---------------------------------------------------------
# 8. MAIN CONSOLIDATION PIPELINE
# ---------------------------------------------------------

def main() -> None:
    """
    Consolidate the latest PhishTank, OpenPhish, and Tranco snapshots.
    """

    print("\nStarting data consolidation...\n")

    records = {}

    consolidate_phishtank(records)
    consolidate_openphish(records)
    consolidate_tranco(records)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    dataframe = pd.DataFrame(
        records.values(),
        columns=[
            "url",
            "domain",
            "source",
            "label",
            "label_status",
            "record_type",
            "ingestion_timestamp",
        ],
    )

    dataframe.to_csv(
        CONSOLIDATED_DATA_FILE,
        index=False,
        encoding="utf-8",
    )

    print("\nConsolidation completed.")
    print(f"Output file: {CONSOLIDATED_DATA_FILE}")
    print(f"Total unique records: {len(dataframe)}")

    print("\nRecords by source:")
    print(dataframe["source"].value_counts())

    print("\nRecords by label:")
    print(dataframe["label"].value_counts())

    print("\nRecords by type:")
    print(dataframe["record_type"].value_counts())


if __name__ == "__main__":
    main()
