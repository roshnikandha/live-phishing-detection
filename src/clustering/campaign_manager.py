"""Campaign clustering coordinator and integration-facing API."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.clustering.batch_clustering import run_hdbscan
from src.clustering.feature_extraction import extract_url_features
from src.clustering.incremental_clustering import URLVectorizer
from src.clustering.novelty_detection import is_novel


class CampaignClusterer:
    """Group related phishing URLs and flag URLs unlike known campaigns.

    Typical integration::

        clusterer = CampaignClusterer()
        results = clusterer.process_records(records, url_field="url")
        batch = clusterer.batch_hdbscan()

    Records may be URL strings or dictionaries containing a URL field. Novel
    records can be forwarded to another module through ``drift_callback``.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.62,
        min_cluster_size: int = 3,
        min_samples: int | None = None,
        drift_callback: Callable[[dict], None] | None = None,
    ):
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1.")
        if min_cluster_size < 2:
            raise ValueError("min_cluster_size must be at least 2.")
        self.similarity_threshold = similarity_threshold
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.drift_callback = drift_callback
        self.vectorizer = URLVectorizer()
        self.observations: list[dict] = []
        self.clusters: dict[str, list[str]] = {}
        self.centroids: dict[str, np.ndarray] = {}
        self.novel_url_queue: list[dict] = []
        self._seen: dict[str, dict] = {}
        self._next_cluster_number = 1

    def add_url(self, url: str) -> dict:
        """Assign one URL to a known campaign or queue it as novel."""
        if url in self._seen:
            previous = self._seen[url]
            return {**previous, "message": "duplicate URL: existing result returned"}

        features = extract_url_features(url)
        vector = self.vectorizer.transform_features(features)
        best_cluster, best_similarity = self._best_cluster(vector)
        novel = is_novel(best_similarity, self.similarity_threshold)

        record = {
            "url": url,
            "domain": features["domain"],
            "features": features,
            "cluster_id": None if novel else best_cluster,
            "similarity": None if best_similarity is None else round(best_similarity, 6),
            "is_novel": novel,
        }
        self.observations.append({"url": url, "features": features, "vector": vector})

        if novel:
            self.novel_url_queue.append(record)
            record["message"] = "novel URL: queued for review/adaptation"
            if self.drift_callback is not None:
                self.drift_callback(dict(record))
        else:
            self._add_to_cluster(best_cluster, url, vector)
            record["message"] = "assigned to existing campaign"

        self._seen[url] = dict(record)
        return dict(record)

    def process_records(self, records: Iterable, url_field: str = "url") -> list[dict]:
        """Process source records from ingestion/master-data stages."""
        results = []
        for item in records:
            url = item if isinstance(item, str) else item.get(url_field)
            if not isinstance(url, str) or not url.strip():
                continue
            results.append(self.add_url(url.strip()))
        return results

    def _best_cluster(self, vector):
        if not self.centroids:
            return None, None
        ids = list(self.centroids)
        centroid_matrix = np.vstack([self.centroids[cid] for cid in ids])
        scores = cosine_similarity(vector, centroid_matrix)[0]
        best_index = int(np.argmax(scores))
        return ids[best_index], float(scores[best_index])

    def _add_to_cluster(self, cluster_id: str, url: str, vector) -> None:
        existing = self.clusters.setdefault(cluster_id, [])
        if url not in existing:
            existing.append(url)
        vectors = [item["vector"] for item in self.observations if item["url"] in existing]
        mean_vector = np.asarray(np.vstack([v.toarray()[0] for v in vectors]).mean(axis=0))
        norm = np.linalg.norm(mean_vector)
        self.centroids[cluster_id] = mean_vector / norm if norm else mean_vector

    def batch_hdbscan(self) -> dict:
        """Periodically recluster all observed URLs and refresh campaign state."""
        if not self.observations:
            return {"clusters": {}, "noise_urls": [], "processed_urls": 0}
        matrix = self.vectorizer.transform_urls([o["features"] for o in self.observations])
        labels = run_hdbscan(matrix, self.min_cluster_size, self.min_samples)

        previous_members = {cid: set(urls) for cid, urls in self.clusters.items()}
        label_members: dict[int, set[str]] = defaultdict(set)
        for observation, label in zip(self.observations, labels):
            if label >= 0:
                label_members[int(label)].add(observation["url"])

        new_clusters: dict[str, list[str]] = {}
        used_ids: set[str] = set()
        for label in sorted(label_members):
            members = label_members[label]
            best_id, best_overlap = None, 0
            for old_id, old_members in previous_members.items():
                if old_id in used_ids:
                    continue
                overlap = len(members & old_members)
                if overlap > best_overlap:
                    best_id, best_overlap = old_id, overlap
            if best_id is None:
                best_id = f"campaign_{self._next_cluster_number:04d}"
                self._next_cluster_number += 1
            used_ids.add(best_id)
            new_clusters[best_id] = sorted(members)

        noise_urls = [
            observation["url"]
            for observation, label in zip(self.observations, labels)
            if label < 0
        ]
        self.clusters = new_clusters
        self.centroids = {}
        for cluster_id, urls in self.clusters.items():
            self._rebuild_centroid(cluster_id, urls)

        noise_set = set(noise_urls)
        self.novel_url_queue = [self._seen[url] for url in noise_urls if url in self._seen]
        for observation, label in zip(self.observations, labels):
            url = observation["url"]
            result = self._seen[url]
            if label >= 0:
                cluster_id = next(cid for cid, members in self.clusters.items() if url in members)
                result.update(cluster_id=cluster_id, is_novel=False, message="assigned by batch HDBSCAN")
            else:
                result.update(cluster_id=None, is_novel=True, message="HDBSCAN noise: queued for review/adaptation")

        return {
            "clusters": {cid: list(urls) for cid, urls in self.clusters.items()},
            "noise_urls": sorted(noise_set),
            "processed_urls": len(self.observations),
        }

    def _rebuild_centroid(self, cluster_id: str, urls: list[str]) -> None:
        vectors = [o["vector"].toarray()[0] for o in self.observations if o["url"] in set(urls)]
        mean_vector = np.asarray(np.vstack(vectors).mean(axis=0))
        norm = np.linalg.norm(mean_vector)
        self.centroids[cluster_id] = mean_vector / norm if norm else mean_vector

    def campaign_summaries(self) -> dict:
        """Return compact summaries suitable for reports or downstream APIs."""
        summaries = {}
        for cluster_id, urls in self.clusters.items():
            domains = sorted({self._seen[url]["domain"] for url in urls})
            summaries[cluster_id] = {
                "url_count": len(urls),
                "domains": domains,
                "sample_urls": urls[:5],
            }
        return summaries

    def save(self, path: str | Path) -> Path:
        """Persist campaign membership and URLs; vectors are rebuilt on load."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "similarity_threshold": self.similarity_threshold,
            "min_cluster_size": self.min_cluster_size,
            "min_samples": self.min_samples,
            "observations": [o["url"] for o in self.observations],
            "clusters": self.clusters,
            "next_cluster_number": self._next_cluster_number,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path, drift_callback=None) -> "CampaignClusterer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        instance = cls(
            similarity_threshold=payload["similarity_threshold"],
            min_cluster_size=payload["min_cluster_size"],
            min_samples=payload.get("min_samples"),
            drift_callback=drift_callback,
        )
        for url in payload.get("observations", []):
            features = extract_url_features(url)
            vector = instance.vectorizer.transform_features(features)
            instance.observations.append({"url": url, "features": features, "vector": vector})
        instance.clusters = {k: list(v) for k, v in payload.get("clusters", {}).items()}
        instance._next_cluster_number = payload.get("next_cluster_number", 1)
        for cid, urls in instance.clusters.items():
            instance._rebuild_centroid(cid, urls)
        for observation in instance.observations:
            url = observation["url"]
            cid = next((key for key, members in instance.clusters.items() if url in members), None)
            result = {
                "url": url,
                "domain": observation["features"]["domain"],
                "features": observation["features"],
                "cluster_id": cid,
                "similarity": None,
                "is_novel": cid is None,
                "message": "restored from saved campaign state",
            }
            instance._seen[url] = result
            if cid is None:
                instance.novel_url_queue.append(result)
        return instance
