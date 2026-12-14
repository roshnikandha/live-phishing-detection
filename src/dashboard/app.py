"""
Member 3 — Task 3: Main Streamlit Dashboard Entry Point
Run locally with: streamlit run src/dashboard/app.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Ensure repository root is importable
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dashboard.components import (
    DEFAULT_STORAGE_DIR,
    _load_real_model_services,
    get_strictly_verified_records,
    run_monitoring_cycle,
)
from src.dashboard.pages import overview, model_monitoring, campaigns

st.set_page_config(
    page_title="Adaptive Phishing URL Threat Monitor",
    page_icon="🛡️",
    layout="wide",
)


class _LocalTestModelAdapter:
    """
    Demo fallback RandomForest adapter used only when PhishingModelService
    is not yet available in src/models/. Explicitly flagged with is_demo = True.
    """

    def __init__(self, seed: int = 42, adaptive: bool = False):
        from sklearn.ensemble import RandomForestClassifier

        self.is_demo = True
        self.adaptive = adaptive
        rng = np.random.default_rng(seed)
        X_legit = rng.normal(loc=0.2, scale=0.35, size=(120, 35))
        X_phish = rng.normal(loc=0.75, scale=0.35, size=(120, 35))
        X_train = np.vstack([X_legit, X_phish])
        y_train = np.array([0] * 120 + [1] * 120)
        self.clf = RandomForestClassifier(n_estimators=25, random_state=seed)
        self.clf.fit(X_train, y_train)

    def predict(self, urls, features):
        preds = self.clf.predict(features)
        return ["phishing" if p == 1 else "legitimate" for p in preds]

    def predict_with_details(self, urls, features):
        probs = self.clf.predict_proba(features)
        preds = self.clf.predict(features)
        results = []
        for idx, url in enumerate(urls):
            pred_label = "phishing" if preds[idx] == 1 else "legitimate"
            conf = float(np.max(probs[idx]))
            emb = np.asarray(features[idx][:16], dtype=float).tolist()
            results.append({
                "url": url,
                "prediction": pred_label,
                "confidence": conf,
                "fused_embedding": emb,
            })
        return results

    def selective_finetune(self, verified_batch: pd.DataFrame):
        clean_batch = get_strictly_verified_records(verified_batch)
        if clean_batch.empty:
            return
        X_new = np.vstack(clean_batch["features"].tolist())
        y_new = [1 if str(v).lower() in {"phishing", "1", "true"} else 0 for v in clean_batch["label"]]
        if len(set(y_new)) >= 2:
            self.clf.fit(X_new, y_new)


def _generate_sample_weekly_batch(week_num: int, n_samples: int = 40) -> pd.DataFrame:
    """
    Create a synthetic demo batch matching the team's Integration Contract,
    including verified ground-truth records and unverified Tranco candidates.
    """
    rng = np.random.default_rng(100 + week_num)
    shift = 0.0 if week_num <= 2 else 0.45 * (week_num - 2)

    records = []
    for i in range(n_samples):
        if i >= n_samples - 4:
            feats = rng.normal(loc=0.22, scale=0.35, size=35)
            source = "Tranco"
            url = f"https://www.unverified-candidate-{week_num}-{i}.org/index"
            label = "benign_candidate"
            label_verified = False
        elif i % 2 == 0:
            feats = rng.normal(loc=0.75 + shift, scale=0.35, size=35)
            source = "PhishTank" if i % 4 == 0 else "OpenPhish"
            tld = "xyz" if week_num >= 3 else "tk"
            url = f"http://secure-login-verify-{week_num}-{i}.paypa1-alert.{tld}/auth/update.php"
            label = "phishing"
            label_verified = True
        else:
            feats = rng.normal(loc=0.20, scale=0.35, size=35)
            source = "Tranco"
            url = f"https://www.trusted-site-{i}.org/home"
            label = "legitimate"
            label_verified = True

        records.append({
            "url": url,
            "source": source,
            "first_seen": f"2026-12-{(week_num % 28) + 1:02d}T10:00:00Z",
            "label": label,
            "label_verified": label_verified,
            "features": feats.tolist(),
        })
    return pd.DataFrame(records)


def _get_models():
    if "frozen_model" not in st.session_state or "adaptive_model" not in st.session_state:
        real_frozen, real_adaptive = _load_real_model_services()
        if real_frozen is not None and real_adaptive is not None:
            st.session_state["frozen_model"] = real_frozen
            st.session_state["adaptive_model"] = real_adaptive
            st.session_state["using_real_model"] = True
        else:
            st.session_state["frozen_model"] = _LocalTestModelAdapter(seed=42, adaptive=False)
            st.session_state["adaptive_model"] = _LocalTestModelAdapter(seed=42, adaptive=True)
            st.session_state["using_real_model"] = False
    return st.session_state["frozen_model"], st.session_state["adaptive_model"]


def main():
    frozen_model, adaptive_model = _get_models()
    using_real_model = bool(st.session_state.get("using_real_model", False))

    with st.sidebar:
        st.header("Navigation")
        selected_page = st.radio(
            "Go to",
            options=["Overview", "Model Monitoring & Drift", "Campaigns & Novelty"],
        )

        st.divider()
        st.header("Pipeline Controls")

        if using_real_model:
            st.success("LIVE MODEL READY — Connected to `PhishingModelService`")
        else:
            st.warning(
                "DEMO MODE — Real `src/models` `PhishingModelService` not found; "
                "using synthetic RandomForest fallback."
            )

        if "cycle_count" not in st.session_state:
            st.session_state["cycle_count"] = 0

        if st.button("▶️ Run Demo Monitoring Cycle (Synthetic Batch)", use_container_width=True):
            st.session_state["cycle_count"] += 1
            wk = st.session_state["cycle_count"]
            sample_df = _generate_sample_weekly_batch(week_num=wk)
            result = run_monitoring_cycle(
                weekly_batch=sample_df,
                week_id=f"Week {wk}",
                frozen_model=frozen_model,
                adaptive_model=adaptive_model,
                is_demo=True,
                storage_dir=DEFAULT_STORAGE_DIR,
            )
            st.info(
                f"[DEMO] Completed {result['week_id']} | Drift: {result['drift']['drift_score']:.3f} | "
                f"Retrained: {result['drift']['retraining_triggered']} | "
                f"Eval Samples: {result['evaluation']['evaluated_samples']} "
                f"({result['evaluation']['evaluation_split']})"
            )

        if st.button("🗑️ Reset Stored Dashboard Data", use_container_width=True):
            artifact_names = (
                "weekly_results.json",
                "recent_scans.json",
                "campaign_results.json",
                "reference_stats.npz",
                "reference_meta.json",
                "demo_reference_stats.npz",
                "demo_reference_meta.json",
            )
            for fname in artifact_names:
                fpath = DEFAULT_STORAGE_DIR / fname
                if fpath.exists():
                    fpath.unlink()
            st.session_state["cycle_count"] = 0
            st.info("Cleared persisted monitoring results and baseline metadata.")
            st.rerun()

    if selected_page == "Overview":
        overview.render(DEFAULT_STORAGE_DIR)
    elif selected_page == "Model Monitoring & Drift":
        model_monitoring.render(DEFAULT_STORAGE_DIR)
    elif selected_page == "Campaigns & Novelty":
        campaigns.render(DEFAULT_STORAGE_DIR)


if __name__ == "__main__":
    main()
