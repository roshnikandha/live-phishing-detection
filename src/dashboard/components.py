"""
Member 3 — Task 4: Integration Layer & Monitoring Cycle Orchestrator
Connects:
1. Saanvi's data pipeline (weekly_batch)
2. Model prediction (PhishingModelService)
3. Drift detection & selective retraining (Member 1)
4. Campaign clustering & novelty detection (Member 2)
5. Frozen vs Adaptive evaluation (Member 3)
6. Dashboard result persistence (Member 3)
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

# Ensure repo root is on Python path when launched via Streamlit
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluation.comparison import evaluate_models, save_weekly_results, load_weekly_results

DEFAULT_STORAGE_DIR = Path("data/monitoring_results")


def _load_real_drift_module():
    """Import Member 1's drift detection & retraining functions if available."""
    try:
        from src.drift import detector as drift_detector
        from src.drift import adaptive_trainer
        return drift_detector, adaptive_trainer
    except ImportError:
        return None, None


def _load_real_campaign_module():
    """Import Member 2's campaign feature extractor & service if available."""
    try:
        from src.campaigns import feature_extractor, campaign_service
        return feature_extractor, campaign_service
    except ImportError:
        return None, None


def _load_real_model_services():
    """Attempt to import the ML model teammate's PhishingModelService."""
    for module_path in ("src.models.service", "src.models.model_service", "src.models"):
        try:
            mod = __import__(module_path, fromlist=["PhishingModelService"])
            if hasattr(mod, "PhishingModelService"):
                svc_cls = getattr(mod, "PhishingModelService")
                return svc_cls(), svc_cls()
        except Exception:
            continue
    return None, None


def save_json_artifact(data: Any, filename: str, storage_dir: Path = DEFAULT_STORAGE_DIR) -> Path:
    storage_dir.mkdir(parents=True, exist_ok=True)
    path = storage_dir / filename
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    return path


def load_json_artifact(filename: str, storage_dir: Path = DEFAULT_STORAGE_DIR, default: Any = None):
    path = storage_dir / filename
    if not path.exists():
        return default if default is not None else []
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def run_monitoring_cycle(
    weekly_batch: pd.DataFrame,
    week_id: Optional[str] = None,
    frozen_model: Any = None,
    adaptive_model: Any = None,
    reference_embeddings: Optional[np.ndarray] = None,
    reference_confidence: float = 0.90,
    drift_threshold: float = 0.25,
    consecutive_windows: int = 2,
    storage_dir: Optional[Path] = None,
    drift_module: Any = None,
    adaptive_trainer_module: Any = None,
    campaign_feature_module: Any = None,
    campaign_service_module: Any = None,
) -> Dict[str, Any]:
    """
    Execute one full end-to-end monitoring cycle on a weekly_batch DataFrame.
    """
    out_dir = Path(storage_dir) if storage_dir is not None else DEFAULT_STORAGE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    required_cols = {"url", "source", "first_seen", "features"}
    missing = required_cols - set(weekly_batch.columns)
    if missing:
        raise ValueError(f"weekly_batch is missing required columns: {sorted(missing)}")

    if week_id is None:
        existing_history = load_weekly_results(out_dir / "weekly_results.json")
        week_id = f"Week {len(existing_history) + 1}"

    if frozen_model is None or adaptive_model is None:
        real_frozen, real_adaptive = _load_real_model_services()
        frozen_model = frozen_model or real_frozen
        adaptive_model = adaptive_model or real_adaptive
        if frozen_model is None or adaptive_model is None:
            raise RuntimeError(
                "PhishingModelService not found in src/models/. "
                "Please pass frozen_model and adaptive_model or ensure PhishingModelService is available."
            )

    if drift_module is None or adaptive_trainer_module is None:
        real_det, real_trainer = _load_real_drift_module()
        drift_module = drift_module or real_det
        adaptive_trainer_module = adaptive_trainer_module or real_trainer

    if campaign_feature_module is None or campaign_service_module is None:
        real_feat, real_camp = _load_real_campaign_module()
        campaign_feature_module = campaign_feature_module or real_feat
        campaign_service_module = campaign_service_module or real_camp

    urls = weekly_batch["url"].tolist()
    features = np.vstack(weekly_batch["features"].tolist())

    detailed_preds = adaptive_model.predict_with_details(urls, features)

    current_confidences = np.array([float(item["confidence"]) for item in detailed_preds], dtype=float)
    current_embeddings = np.array([item["fused_embedding"] for item in detailed_preds], dtype=float)

    if reference_embeddings is None:
        ref_path = out_dir / "reference_stats.npz"
        if ref_path.exists():
            saved_ref = np.load(ref_path)
            reference_embeddings = saved_ref["embeddings"]
            reference_confidence = float(saved_ref["confidence"])
        else:
            reference_embeddings = current_embeddings.copy()
            reference_confidence = float(np.mean(current_confidences))
            np.savez(ref_path, embeddings=reference_embeddings, confidence=reference_confidence)

    previous_history = load_weekly_results(out_dir / "weekly_results.json")
    prior_drift_scores = [float(r["drift_score"]) for r in previous_history]

    if drift_module is not None:
        latent_drift = float(drift_module.calculate_latent_drift(current_embeddings, reference_embeddings))
        confidence_drift = float(drift_module.calculate_confidence_drift(current_confidences, reference_confidence))
        drift_score = float(drift_module.calculate_drift_score(latent_drift, confidence_drift))
        all_scores = prior_drift_scores + [drift_score]
        drift_detected = bool(
            drift_module.is_drift_confirmed(
                all_scores,
                threshold=drift_threshold,
                consecutive_windows=consecutive_windows,
            )
        )
    else:
        cur_mean = np.mean(current_embeddings, axis=0)
        ref_mean = np.mean(reference_embeddings, axis=0)
        denom = float(np.linalg.norm(ref_mean)) + 1e-8
        latent_drift = float(np.linalg.norm(cur_mean - ref_mean) / denom)
        confidence_drift = float(abs(float(np.mean(current_confidences)) - reference_confidence))
        drift_score = float(0.5 * latent_drift + 0.5 * confidence_drift)
        all_scores = prior_drift_scores + [drift_score]
        recent = all_scores[-consecutive_windows:]
        drift_detected = len(recent) >= consecutive_windows and all(s > drift_threshold for s in recent)

    campaign_results: List[Dict[str, Any]] = []
    novel_samples = []

    for idx, row in weekly_batch.iterrows():
        url = row["url"]
        pred_item = detailed_preds[len(campaign_results)]
        if campaign_feature_module is not None and campaign_service_module is not None:
            camp_features = campaign_feature_module.extract_campaign_features(url)
            camp_out = campaign_service_module.process_new_url(url, camp_features)
        else:
            domain_part = url.split("//")[-1].split("/")[0]
            tld = domain_part.split(".")[-1] if "." in domain_part else "unknown"
            camp_out = {
                "url": url,
                "campaign_id": f"campaign_{tld}",
                "novelty_flag": pred_item["prediction"] == "phishing" and float(pred_item["confidence"]) < 0.75,
                "cluster_method": "incremental",
            }
        campaign_results.append(camp_out)
        if camp_out.get("novelty_flag"):
            novel_samples.append(row)

    retraining_triggered = False
    verified_batch = weekly_batch.dropna(subset=["label"]) if "label" in weekly_batch.columns else pd.DataFrame()
    if "label_verified" in verified_batch.columns:
        verified_batch = verified_batch[verified_batch["label_verified"] == True]

    if drift_detected and not verified_batch.empty:
        if adaptive_trainer_module is not None:
            adaptive_model = adaptive_trainer_module.trigger_adaptive_retraining(
                adaptive_model,
                verified_batch,
                novel_cluster_samples=novel_samples if novel_samples else None,
            )
            adaptive_trainer_module.update_reference_statistics(adaptive_model, verified_batch)
            retraining_triggered = True
        elif hasattr(adaptive_model, "selective_finetune"):
            adaptive_model.selective_finetune(verified_batch)
            retraining_triggered = True

        post_details = adaptive_model.predict_with_details(urls, features)
        post_embs = np.array([d["fused_embedding"] for d in post_details], dtype=float)
        post_conf = float(np.mean([float(d["confidence"]) for d in post_details]))
        np.savez(out_dir / "reference_stats.npz", embeddings=post_embs, confidence=post_conf)

    drift_output = {
        "latent_drift": round(latent_drift, 4),
        "confidence_drift": round(confidence_drift, 4),
        "drift_score": round(drift_score, 4),
        "drift_detected": drift_detected,
        "retraining_triggered": retraining_triggered,
    }

    eval_output = evaluate_models(frozen_model, adaptive_model, weekly_batch)

    phishing_count = sum(
        1 for item in detailed_preds
        if str(item["prediction"]).strip().lower() in {"phishing", "1", "true"}
    )
    unique_campaigns = {c["campaign_id"] for c in campaign_results if c.get("campaign_id")}
    novel_count = sum(1 for c in campaign_results if c.get("novelty_flag"))

    save_weekly_results(
        week_id=week_id,
        frozen_metrics=eval_output["frozen_metrics"],
        adaptive_metrics=eval_output["adaptive_metrics"],
        drift_score=drift_output["drift_score"],
        retraining_triggered=drift_output["retraining_triggered"],
        storage_path=out_dir / "weekly_results.json",
        extra_metadata={
            "latent_drift": drift_output["latent_drift"],
            "confidence_drift": drift_output["confidence_drift"],
            "drift_detected": drift_output["drift_detected"],
            "urls_scanned": int(len(weekly_batch)),
            "phishing_detected": int(phishing_count),
            "active_campaigns": int(len(unique_campaigns)),
            "novel_campaigns": int(novel_count if isinstance(novel_count, int) else len(novel_count)),
            "evaluated_samples": eval_output["evaluated_samples"],
        },
    )

    scan_records = []
    for i, (_, row) in enumerate(weekly_batch.iterrows()):
        scan_records.append({
            "week_id": week_id,
            "url": row["url"],
            "source": row["source"],
            "first_seen": str(row["first_seen"]),
            "prediction": detailed_preds[i]["prediction"],
            "confidence": round(float(detailed_preds[i]["confidence"]), 4),
            "campaign_id": campaign_results[i]["campaign_id"],
            "novelty_flag": bool(campaign_results[i]["novelty_flag"]),
            "cluster_method": campaign_results[i].get("cluster_method", "incremental"),
            "label": row["label"] if "label" in row and pd.notna(row["label"]) else "Unverified",
        })

    existing_scans = load_json_artifact("recent_scans.json", storage_dir=out_dir, default=[])
    combined_scans = (scan_records + existing_scans)[:500]
    save_json_artifact(combined_scans, "recent_scans.json", storage_dir=out_dir)

    existing_campaigns = load_json_artifact("campaign_results.json", storage_dir=out_dir, default=[])
    all_campaigns = existing_campaigns + [
        {**c, "week_id": week_id, "timestamp": datetime.now(timezone.utc).isoformat()}
        for c in campaign_results
    ]
    save_json_artifact(all_campaigns, "campaign_results.json", storage_dir=out_dir)

    return {
        "week_id": week_id,
        "drift": drift_output,
        "evaluation": eval_output,
        "campaigns": campaign_results,
        "recent_scans": scan_records,
    }
