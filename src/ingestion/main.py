
from datetime import datetime, timezone

from src.ingestion.metadata import (
    load_metadata,
    save_metadata,
    get_source_metadata,
    update_source_metadata
)

from src.ingestion.phishtank import run_phishtank_ingestion


# ==========================================
# 1. RUN PHISHTANK PIPELINE
# ==========================================

def main():

    print("\nStarting PhishTank ingestion...\n")

    # Load existing metadata
    metadata = load_metadata()

    # Retrieve previous PhishTank metadata
    phishtank_metadata = get_source_metadata(
        metadata,
        "phishtank"
    )

    # Get previously stored ETag
    saved_etag = phishtank_metadata["etag"]

    # Run PhishTank ingestion
    result = run_phishtank_ingestion(saved_etag)

    # Generate current UTC timestamp
    current_time = datetime.now(timezone.utc).isoformat()

    # ==========================================
    # 2. UPDATE METADATA BASED ON INGESTION STATUS
    # ==========================================

    if result["status"] == "unchanged":

        print("PhishTank feed has not changed.")

        updates = {
            "last_checked_at": current_time
        }

    elif result["status"] == "updated":

        print("New PhishTank feed downloaded successfully.")

        updates = {
            "etag": result["etag"],
            "last_checked_at": current_time,
            "last_successful_fetch_at": current_time,
            "last_snapshot": result["snapshot_path"].name
        }

        print(f"Records received: {len(result['records'])}")
        print(f"Snapshot saved: {result['snapshot_path']}")

    else:
        raise ValueError(
            f"Unknown ingestion status: {result['status']}"
        )

    # ==========================================
    # 3. SAVE UPDATED METADATA
    # ==========================================

    update_source_metadata(
        metadata,
        "phishtank",
        updates
    )

    save_metadata(metadata)

    print("\nPhishTank ingestion process completed.\n")


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
