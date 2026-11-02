import json
from pathlib import Path

from src.config import PHISHTANK_RAW_DIR

snapshots = sorted(PHISHTANK_RAW_DIR.glob("*.json"))

if not snapshots:
    print("No snapshots found!")
else:
    latest_snapshot = snapshots[-1]

    with open(latest_snapshot, "r", encoding="utf-8") as file:
        data = json.load(file)

    print("JSON validation successful!")
    print("File:", latest_snapshot.name)
    print("Total records:", len(data))
    print("First record:", data[0])