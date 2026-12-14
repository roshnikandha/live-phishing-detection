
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
    """Group related phishing URLs and detect unfamiliar campaigns."""

    def __init__(
        self,
        similarity_threshold: float = 0.62,
        min_cluster_size: int = 3,
        min_samples: int | None = None,
        drift_callback: Callable[[dict], None] | None = None,
        batch_cluster_interval: int = 50,
    ):
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1.")
        if min_cluster_size < 2:
            raise ValueError("min_cluster_size must be at least 2.")
        if batch_cluster_interval < 1:
            raise ValueError("batch_cluster_interval must be at least 1.")

        self.similarity_threshold = similarity_threshold
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.drift_callback = drift_callback
        self.batch_cluster_interval = batch_cluster_interval

        self.vectorizer = URLVectorizer()
        self.observations: list[dict] = []
        self.clusters: dict[str, list[str]] = {}
        self.centroids: dict[str, np.ndarray] = {}
        self.novel_url_queue: list[dict] = []
        self._seen: dict[str, dict] = {}
        self._next_cluster_number = 1
        self._new_urls_since_batch = 0

    def add_url(
        self,
        url: str,
        metadata: dict | None = None,
    ) -> dict:
        """Assign a URL to a campaign or queue it as novel.

        Original prediction metadata is preserved separately from
        the internal clustering representation.
        """
        url = url.strip()
        metadata = dict(metadata or {})

        if not url:
            raise ValueError("URL cannot be empty.")

        if url in self._seen:
            previous = dict(self._seen[url])
            previous.update(metadata)
            previous["url"] = url
            previous["message"] = "duplicate URL: existing result returned"

            # Keep the existing campaign assignment.
            for field in (
                "cluster_id",
                "similarity",
                "is_novel",
                "novelty_score",
                "is_new_campaign",
                "domain",
                "features",
            ):
                previous[field] = self._seen[url].get(field)

            return previous

        features = extract_url_features(url)
        vector = self.vectorizer.transform_features(features)

        best_cluster, best_similarity = self._best_cluster(vector)
        novel = is_novel(best_similarity, self.similarity_threshold)

        similarity = (
            None if best_similarity is None
            else round(best_similarity, 6)
        )

        record = {
            **metadata,
            "url": url,
            "domain": features["domain"],
            "features": features,
            "cluster_id": None if novel else best_cluster,
            "similarity": similarity,
            "is_novel": novel,
            "novelty_score": (
                None if similarity is None
                else round(1.0 - similarity, 6)
            ),
            "is_new_campaign": False,
        }

        self.observations.append({
            "url": url,
            "features": features,
            "vector": vector,
        })

        self._new_urls_since_batch += 1

        if novel:
            self.novel_url_queue.append(record)
            record["message"] = "novel URL: queued for batch clustering"

            if self.drift_callback is not None:
                self.drift_callback(dict(record))
        else:
            self._add_to_cluster(best_cluster, url, vector)
            record["message"] = "assigned to existing campaign"

        self._seen[url] = dict(record)

        # Run HDBSCAN automatically when the configured interval is reached.
        if (
            self._new_urls_since_batch >= self.batch_cluster_interval
            and len(self.observations) >= self.min_cluster_size
        ):
            self.batch_hdbscan()

        return dict(self._seen[url])

    
    def process_records(
        self,
        records: Iterable,
        url_field: str = "url",
    ) -> list[dict]:
        """Process URLs or complete source/prediction records."""
        if records is None:
            return []

        results = []

        for item in records:
            if isinstance(item, str):
                url = item
                metadata = {}
            elif isinstance(item, dict):
                url = item.get(url_field)
                metadata = dict(item)
            else:
                continue

            if not isinstance(url, str) or not url.strip():
                continue

            result = self.add_url(url.strip(), metadata=metadata)
            results.append(result)

        output = []

        for result in results:
            current = self._seen.get(result["url"], result)
            merged = dict(result)

            # Refresh clustering information after automatic HDBSCAN.
            for field in (
                "cluster_id",
                "similarity",
                "is_novel",
                "novelty_score",
                "is_new_campaign",
                "domain",
                "features",
                "message",
            ):
                if field in current:
                    merged[field] = current[field]

            output.append(merged)

        return output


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

        vectors = [
            item["vector"]
            for item in self.observations
            if item["url"] in existing
        ]

        mean_vector = np.asarray(
            np.vstack([v.toarray()[0] for v in vectors]).mean(axis=0)
        )
        norm = np.linalg.norm(mean_vector)
        self.centroids[cluster_id] = (
            mean_vector / norm if norm else mean_vector
        )

    def _similarity_to_cluster(self, url: str, cluster_id: str):
        """Calculate similarity against a specific campaign centroid."""
        centroid = self.centroids.get(cluster_id)

        if centroid is None:
            return None

        observation = next(
            (o for o in self.observations if o["url"] == url),
            None,
        )

        if observation is None:
            return None

        score = cosine_similarity(
            observation["vector"],
            centroid.reshape(1, -1),
        )[0][0]

        return round(float(score), 6)

    def batch_hdbscan(self) -> dict:
        """Recluster observations and refresh all campaign assignments."""
        if len(self.observations) < self.min_cluster_size:
            return {
                "clusters": {},
                "noise_urls": [],
                "processed_urls": len(self.observations),
                "new_campaign_ids": [],
            }

        matrix = self.vectorizer.transform_urls(
            [o["features"] for o in self.observations]
        )

        # Preserve the existing HDBSCAN algorithm.
        labels = run_hdbscan(
            matrix,
            self.min_cluster_size,
            self.min_samples,
        )

        previous_members = {
            cid: set(urls) for cid, urls in self.clusters.items()
        }

        label_members: dict[int, set[str]] = defaultdict(set)

        for observation, label in zip(self.observations, labels):
            if label >= 0:
                label_members[int(label)].add(observation["url"])

        new_clusters: dict[str, list[str]] = {}
        used_ids: set[str] = set()
        new_campaign_ids: list[str] = []

        # Reuse previous campaign IDs wherever possible.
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
                new_campaign_ids.append(best_id)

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

        new_campaign_set = set(new_campaign_ids)

        # Refresh every URL's result after batch clustering.
        self.novel_url_queue = []

        for observation, label in zip(self.observations, labels):
            url = observation["url"]
            result = self._seen[url]

            if label >= 0:
                cluster_id = next(
                    cid for cid, members in self.clusters.items()
                    if url in members
                )

                similarity = self._similarity_to_cluster(url, cluster_id)

                result.update({
                    "cluster_id": cluster_id,
                    "similarity": similarity,
                    "is_novel": False,
                    "novelty_score": (
                        None if similarity is None
                        else round(1.0 - similarity, 6)
                    ),
                    "is_new_campaign": cluster_id in new_campaign_set,
                    "message": "assigned by batch HDBSCAN",
                })
            else:
                best_cluster, best_similarity = self._best_cluster(
                    observation["vector"]
                )

                similarity = (
                    None if best_similarity is None
                    else round(best_similarity, 6)
                )

                result.update({
                    "cluster_id": None,
                    "similarity": similarity,
                    "is_novel": True,
                    "novelty_score": (
                        None if similarity is None
                        else round(1.0 - similarity, 6)
                    ),
                    "is_new_campaign": False,
                    "message": "HDBSCAN noise: unassigned",
                })

                self.novel_url_queue.append(dict(result))

        self._new_urls_since_batch = 0

        return {
            "clusters": {
                cid: list(urls)
                for cid, urls in self.clusters.items()
            },
            "noise_urls": sorted(noise_urls),
            "processed_urls": len(self.observations),
            "new_campaign_ids": new_campaign_ids,
        }

    def _rebuild_centroid(self, cluster_id: str, urls: list[str]) -> None:
        url_set = set(urls)

        vectors = [
            o["vector"].toarray()[0]
            for o in self.observations
            if o["url"] in url_set
        ]

        if not vectors:
            return

        mean_vector = np.asarray(np.vstack(vectors).mean(axis=0))
        norm = np.linalg.norm(mean_vector)

        self.centroids[cluster_id] = (
            mean_vector / norm if norm else mean_vector
        )

    def campaign_summaries(self) -> dict:
        """Return compact summaries suitable for downstream APIs."""
        summaries = {}

        for cluster_id, urls in self.clusters.items():
            domains = sorted({
                self._seen[url]["domain"]
                for url in urls
            })

            summaries[cluster_id] = {
                "url_count": len(urls),
                "domains": domains,
                "sample_urls": urls[:5],
            }

        return summaries

    def save(self, path: str | Path) -> Path:
        """Persist campaign membership and clustering configuration."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "similarity_threshold": self.similarity_threshold,
            "min_cluster_size": self.min_cluster_size,
            "min_samples": self.min_samples,
            "batch_cluster_interval": self.batch_cluster_interval,
            "new_urls_since_batch": self._new_urls_since_batch,
            "observations": [
                o["url"] for o in self.observations
            ],
            "clusters": self.clusters,
            "next_cluster_number": self._next_cluster_number,
        }

        target.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

        return target

    @classmethod
    def load(
        cls,
        path: str | Path,
        drift_callback=None,
    ) -> "CampaignClusterer":
        """Restore campaign state and rebuild URL vectors and centroids."""
        payload = json.loads(
            Path(path).read_text(encoding="utf-8")
        )

        instance = cls(
            similarity_threshold=payload["similarity_threshold"],
            min_cluster_size=payload["min_cluster_size"],
            min_samples=payload.get("min_samples"),
            drift_callback=drift_callback,
            batch_cluster_interval=payload.get(
                "batch_cluster_interval", 50
            ),
        )

        for url in payload.get("observations", []):
            features = extract_url_features(url)
            vector = instance.vectorizer.transform_features(features)

            instance.observations.append({
                "url": url,
                "features": features,
                "vector": vector,
            })

        instance.clusters = {
            k: list(v)
            for k, v in payload.get("clusters", {}).items()
        }

        instance._next_cluster_number = payload.get(
            "next_cluster_number", 1
        )

        instance._new_urls_since_batch = payload.get(
            "new_urls_since_batch", 0
        )

        for cid, urls in instance.clusters.items():
            instance._rebuild_centroid(cid, urls)

        for observation in instance.observations:
            url = observation["url"]

            cid = next(
                (
                    key for key, members in instance.clusters.items()
                    if url in members
                ),
                None,
            )

            similarity = (
                instance._similarity_to_cluster(url, cid)
                if cid is not None else None
            )

            result = {
                "url": url,
                "domain": observation["features"]["domain"],
                "features": observation["features"],
                "cluster_id": cid,
                "similarity": similarity,
                "is_novel": cid is None,
                "novelty_score": (
                    None if similarity is None
                    else round(1.0 - similarity, 6)
                ),
                "is_new_campaign": False,
                "message": "restored from saved campaign state",
            }

            instance._seen[url] = result

            if cid is None:
                instance.novel_url_queue.append(dict(result))

        return instance

