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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Ensure repo root is on Python path when launched via Streamlit
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluation.comparison import (
    _filter_verified_batch,
    evaluate_models,
    load_weekly_results,
    save_weekly_results,
)
from src.evaluation.metrics import _normalize_labels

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


def _baseline_paths(storage_dir: Path, is_demo: bool) -> Tuple[Path, Path]:
    """Keep demo baseline artifacts isolated from production baseline artifacts."""
    prefix = "demo_reference" if is_demo else "reference"
    return storage_dir / f"{prefix}_stats.npz", storage_dir / f"{prefix}_meta.json"


def initialize_drift_baseline(
    embeddings: np.ndarray,
    confidences: np.ndarray,
    storage_dir: Path = DEFAULT_STORAGE_DIR,
    source: str = "live_initial_batch",
    is_demo: bool = False,
    week_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Explicitly persist drift reference statistics along with provenance metadata
    so demo baselines cannot be mistaken for production baselines.
    """
    storage_dir = Path(storage_dir)
    storage_dir.mkdir(parents=True, exist_ok=True)
    stats_path, meta_path = _baseline_paths(storage_dir, is_demo=is_demo)

    ref_embeddings = np.asarray(embeddings, dtype=float).copy()
    ref_confidence = float(np.mean(confidences))
    initialized_at = datetime.now(timezone.utc).isoformat()

    np.savez(stats_path, embeddings=ref_embeddings, confidence=ref_confidence)
    metadata: Dict[str, Any] = {
        "baseline_source": str(source),
        "is_demo": bool(is_demo),
        "mode": "demo" if is_demo else "live",
        "initialized_at": initialized_at,
        "sample_count": int(len(ref_embeddings)),
        "week_id": str(week_id) if week_id is not None else None,
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def get_strictly_verified_records(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return only rows with explicit label_verified=True and a valid binary label.
    Unverified rows, missing label_verified columns, and candidate labels are excluded.
    """
    verified = _filter_verified_batch(df)
    if verified.empty:
        return verified

    valid_mask: List[bool] = []
    for val in verified["label"]:
        try:
            _normalize_labels([val])
            valid_mask.append(True)
        except ValueError:
            valid_mask.append(False)

    return verified[pd.Series(valid_mask, index=verified.index, dtype=bool)].copy()


def _split_retrain_and_eval_batches(
    verified_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a verified batch into strictly disjoint retraining and held-out
    evaluation subsets when no external held-out evaluation batch is supplied.
    """
    if len(verified_df) < 4:
        return verified_df.copy(), verified_df.iloc[0:0].copy()

    binary_labels = _normalize_labels(verified_df["label"].tolist())
    temp = verified_df.copy()
    temp["_bin_label"] = binary_labels

    holdout_indices: List[Any] = []
    for _, group in temp.groupby("_bin_label", sort=False):
        if len(group) >= 2:
            n_holdout = max(1, int(round(len(group) * 0.3)))
            if len(group) - n_holdout >= 1:
                holdout_indices.extend(group.index[-n_holdout:].tolist())

    if not holdout_indices:
        return verified_df.copy(), verified_df.iloc[0:0].copy()

    holdout_df = verified_df.loc[holdout_indices].copy()
    holdout_urls = set(holdout_df["url"].tolist())
    retrain_df = verified_df[~verified_df["url"].isin(holdout_urls)].copy()
    holdout_df = holdout_df[~holdout_df["url"].isin(set(retrain_df["url"].tolist()))].copy()

    if retrain_df.empty or holdout_df.empty:
        return verified_df.copy(), verified_df.iloc[0:0].copy()

    return retrain_df, holdout_df


def run_monitoring_cycle(
    weekly_batch: pd.DataFrame,
    week_id: Optional[str] = None,
    frozen_model: Any = None,
    adaptive_model: Any = None,
    eval_batch: Optional[pd.DataFrame] = None,
    is_demo: Optional[bool] = None,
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
                "Live monitoring cannot fall back to a synthetic model; pass models explicitly or install PhishingModelService."
            )

    if is_demo is None:
        demo_mode = bool(
            getattr(frozen_model, "is_demo", False) or getattr(adaptive_model, "is_demo", False)
        )
    else:
        demo_mode = bool(is_demo)
    run_mode = "demo" if demo_mode else "live"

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

    baseline_initialized = False
    if reference_embeddings is not None:
        baseline_meta = {
            "baseline_source": "explicit_argument",
            "is_demo": demo_mode,
            "mode": run_mode,
            "initialized_at": None,
            "sample_count": int(len(reference_embeddings)),
            "week_id": str(week_id),
        }
    else:
        ref_path, meta_path = _baseline_paths(out_dir, is_demo=demo_mode)
        loaded_meta: Dict[str, Any] = {}
        if meta_path.exists():
            try:
                with meta_path.open("r", encoding="utf-8") as f:
                    loaded_meta = json.load(f)
            except json.JSONDecodeError:
                loaded_meta = {}

        if ref_path.exists() and (demo_mode or not loaded_meta.get("is_demo", False)):
            saved_ref = np.load(ref_path)
            reference_embeddings = saved_ref["embeddings"]
            reference_confidence = float(saved_ref["confidence"])
            baseline_meta = {
                "baseline_source": loaded_meta.get("baseline_source", "persisted_baseline"),
                "is_demo": bool(loaded_meta.get("is_demo", demo_mode)),
                "mode": run_mode,
                "initialized_at": loaded_meta.get("initialized_at"),
                "sample_count": int(loaded_meta.get("sample_count", len(reference_embeddings))),
                "week_id": loaded_meta.get("week_id"),
            }
        else:
            initial_source = "demo_synthetic_batch" if demo_mode else "live_initial_batch"
            baseline_meta = initialize_drift_baseline(
                embeddings=current_embeddings,
                confidences=current_confidences,
                storage_dir=out_dir,
                source=initial_source,
                is_demo=demo_mode,
                week_id=week_id,
            )
            reference_embeddings = current_embeddings.copy()
            reference_confidence = float(np.mean(current_confidences))
            baseline_initialized = True

    previous_history = load_weekly_results(out_dir / "weekly_results.json")
    prior_drift_scores = [
        float(r["drift_score"])
        for r in previous_history
        if bool(r.get("is_demo", False)) == demo_mode
    ]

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

    for _, row in weekly_batch.iterrows():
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

    # DASH-06: Only explicitly verified rows (label_verified=True, non-candidate) may trigger retraining
    retraining_triggered = False
    verified_batch = get_strictly_verified_records(weekly_batch)
    retrain_urls: set = set()
    internal_holdout_batch: Optional[pd.DataFrame] = None

    if drift_detected and not verified_batch.empty:
        if eval_batch is None:
            retrain_df, internal_holdout_batch = _split_retrain_and_eval_batches(verified_batch)
        else:
            retrain_df = verified_batch

        retrain_urls = set(retrain_df["url"].tolist())
        retrain_url_set = retrain_urls
        filtered_novel_samples = [
            row for row in novel_samples
            if row["url"] in retrain_url_set
        ]

        if adaptive_trainer_module is not None:
            adaptive_model = adaptive_trainer_module.trigger_adaptive_retraining(
                adaptive_model,
                retrain_df,
                novel_cluster_samples=filtered_novel_samples if filtered_novel_samples else None,
            )
            adaptive_trainer_module.update_reference_statistics(adaptive_model, retrain_df)
            retraining_triggered = True
        elif hasattr(adaptive_model, "selective_finetune"):
            adaptive_model.selective_finetune(retrain_df)
            retraining_triggered = True

        if retraining_triggered:
            post_details = adaptive_model.predict_with_details(urls, features)
            post_embs = np.array([d["fused_embedding"] for d in post_details], dtype=float)
            post_conf = float(np.mean([float(d["confidence"]) for d in post_details]))
            baseline_meta = initialize_drift_baseline(
                embeddings=post_embs,
                confidences=np.array([post_conf]),
                storage_dir=out_dir,
                source="post_retrain_update",
                is_demo=demo_mode,
                week_id=week_id,
            )

    drift_output = {
        "latent_drift": round(latent_drift, 4),
        "confidence_drift": round(confidence_drift, 4),
        "drift_score": round(drift_score, 4),
        "drift_detected": drift_detected,
        "retraining_triggered": retraining_triggered,
        "baseline_initialized": baseline_initialized,
        "baseline_source": baseline_meta["baseline_source"],
        "baseline_initialized_at": baseline_meta["initialized_at"],
    }

    # DASH-02: Never evaluate adaptive_model on the same rows used for retraining
    if eval_batch is not None:
        clean_eval = get_strictly_verified_records(eval_batch)
        if retraining_triggered and not clean_eval.empty:
            overlap = retrain_urls & set(clean_eval["url"].tolist())
            if overlap:
                raise ValueError(
                    f"eval_batch must be independent from retraining data; found {len(overlap)} overlapping URL(s)."
                )
        eval_output = evaluate_models(frozen_model, adaptive_model, clean_eval)
        eval_output["evaluation_split"] = "held_out_batch"
        eval_output["train_eval_disjoint"] = True
    elif retraining_triggered:
        if internal_holdout_batch is not None and not internal_holdout_batch.empty:
            eval_output = evaluate_models(frozen_model, adaptive_model, internal_holdout_batch)
            eval_output["evaluation_split"] = "held_out_split"
            eval_output["train_eval_disjoint"] = True
        else:
            empty_metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0}
            eval_output = {
                "frozen_metrics": empty_metrics.copy(),
                "adaptive_metrics": empty_metrics.copy(),
                "evaluated_samples": 0,
                "frozen_predictions": [],
                "adaptive_predictions": [],
                "evaluation_split": "skipped_no_held_out_data",
                "train_eval_disjoint": True,
            }
    else:
        eval_output = evaluate_models(frozen_model, adaptive_model, weekly_batch)
        eval_output["evaluation_split"] = "weekly_verified_no_retrain"
        eval_output["train_eval_disjoint"] = True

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
            "mode": run_mode,
            "is_demo": demo_mode,
            "latent_drift": drift_output["latent_drift"],
            "confidence_drift": drift_output["confidence_drift"],
            "drift_detected": drift_output["drift_detected"],
            "baseline_initialized": baseline_initialized,
            "baseline_source": baseline_meta["baseline_source"],
            "baseline_initialized_at": baseline_meta["initialized_at"],
            "evaluation_split": eval_output["evaluation_split"],
            "train_eval_disjoint": eval_output["train_eval_disjoint"],
            "urls_scanned": int(len(weekly_batch)),
            "phishing_detected": int(phishing_count),
            "active_campaigns": int(len(unique_campaigns)),
            "novel_campaigns": int(novel_count if isinstance(novel_count, int) else len(novel_count)),
            "evaluated_samples": eval_output["evaluated_samples"],
        },
    )

    scan_records = []
    for i, (_, row) in enumerate(weekly_batch.iterrows()):
        is_row_verified = (
            "label_verified" in weekly_batch.columns
            and isinstance(row["label_verified"], (bool, np.bool_))
            and bool(row["label_verified"])
        )
        scan_records.append({
            "week_id": week_id,
            "mode": run_mode,
            "is_demo": demo_mode,
            "url": row["url"],
            "source": row["source"],
            "first_seen": str(row["first_seen"]),
            "prediction": detailed_preds[i]["prediction"],
            "confidence": round(float(detailed_preds[i]["confidence"]), 4),
            "campaign_id": campaign_results[i]["campaign_id"],
            "novelty_flag": bool(campaign_results[i]["novelty_flag"]),
            "cluster_method": campaign_results[i].get("cluster_method", "incremental"),
            "label": row["label"] if "label" in row and pd.notna(row["label"]) else "Unverified",
            "label_verified": is_row_verified,
        })

    existing_scans = load_json_artifact("recent_scans.json", storage_dir=out_dir, default=[])
    combined_scans = (scan_records + existing_scans)[:500]
    save_json_artifact(combined_scans, "recent_scans.json", storage_dir=out_dir)

    existing_campaigns = load_json_artifact("campaign_results.json", storage_dir=out_dir, default=[])
    all_campaigns = existing_campaigns + [
        {
            **c,
            "week_id": week_id,
            "mode": run_mode,
            "is_demo": demo_mode,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        for c in campaign_results
    ]
    save_json_artifact(all_campaigns, "campaign_results.json", storage_dir=out_dir)

    return {
        "week_id": week_id,
        "mode": run_mode,
        "is_demo": demo_mode,
        "drift": drift_output,
        "evaluation": eval_output,
        "campaigns": campaign_results,
        "recent_scans": scan_records,
    }