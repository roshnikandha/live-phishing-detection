
from datetime import datetime, timezone

from src.ingestion.metadata import (
    load_metadata,
    save_metadata,
    get_source_metadata,
    update_source_metadata,
)
from src.ingestion.phishtank import run_phishtank_ingestion
from src.ingestion.openphish import run_openphish_ingestion
from src.ingestion.tranco import run_tranco_ingestion

def _process_source(metadata, source, runner):
    """Run one source and update only that source's metadata."""

    source_metadata = get_source_metadata(metadata, source)
    saved_etag = source_metadata["etag"]

    print(f"\nStarting {source.title()} ingestion...\n")

    result = runner(saved_etag)
    current_time = datetime.now(timezone.utc).isoformat()

    if result["status"] == "unchanged":

        print(f"{source.title()} feed has not changed.")

        updates = {
            "last_checked_at": current_time
        }

    elif result["status"] == "updated":

        snapshot_path = result["snapshot_path"]
        records = result["records"]

        print(f"New {source.title()} feed downloaded successfully.")
        print(f"Records received: {len(records)}")
        print(f"Snapshot saved: {snapshot_path}")

        updates = {
            "etag": result["etag"],
            "last_checked_at": current_time,
            "last_successful_fetch_at": current_time,
            "last_snapshot": snapshot_path.name,
        }

    else:
        raise ValueError(
            f"Unknown ingestion status from {source}: "
            f"{result['status']}"
        )

    update_source_metadata(metadata, source, updates)

    return result


def main():
    """Run ingestion for all configured feeds and persist their metadata."""

    metadata = load_metadata()
    results = {}

    ingestion_runners = {
        "phishtank": run_phishtank_ingestion,
        "openphish": run_openphish_ingestion,
        "tranco": run_tranco_ingestion,
    }

    for source, runner in ingestion_runners.items():
        results[source] = _process_source(
            metadata,
            source,
            runner
        )

    save_metadata(metadata)

    print("\nAll configured ingestion processes completed.\n")

    return results


if __name__ == "__main__":
    main()
