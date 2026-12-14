"""Adapters between existing ingestion results and campaign clustering."""
from __future__ import annotations

from src.clustering.campaign_manager import CampaignClusterer


def process_ingestion_results(
    ingestion_results: dict,
    clusterer: CampaignClusterer,
    url_field: str = "url",
) -> list[dict]:
    """Consume records returned by the existing ingestion orchestrator.

    The ingestion modules return ``status='updated'`` with ``records`` and
    ``status='unchanged'`` with ``records=None``. This adapter respects that
    contract and does not read or modify raw snapshot files.
    """
    output = []
    for source, result in ingestion_results.items():
        if result.get("status") != "updated" or not result.get("records"):
            continue
        source_results = clusterer.process_records(
            result["records"], url_field=url_field
        )
        for item in source_results:
            output.append({"source": source, **item})
    return output
