
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.tfidf_model.service import PhishingModelService
from src.evaluation.comparison import load_weekly_results
from src.dashboard.components import load_json_artifact, DEFAULT_STORAGE_DIR


@st.cache_resource
def load_phishing_service():
    """Load and cache the TF-IDF phishing detection model."""
    return PhishingModelService()


def render_live_url_scan():
    """Render the live URL scanning interface."""
    st.subheader("🔍 Live URL Scan")
    st.caption(
        "Analyze a URL using the TF-IDF + Logistic Regression phishing detection model."
    )

    url = st.text_input(
        "Enter a URL to analyze",
        placeholder="https://example.com",
        key="live_url_scan_input",
    )

    if st.button("Analyze URL", type="primary", key="live_url_scan_button"):
        if not url.strip():
            st.warning("Please enter a URL.")
            return

        try:
            service = load_phishing_service()
            result = service.predict_with_details([url.strip()])[0]

            prediction = result["prediction"]
            confidence = result["confidence"]
            phishing_probability = result["phishing_probability"]
            benign_probability = result["benign_probability"]

            if prediction == "phishing":
                st.error("🚨 PHISHING URL DETECTED")
            else:
                st.success("✅ URL Classified as Legitimate")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Confidence",
                f"{confidence * 100:.2f}%",
            )
            col2.metric(
                "Phishing Probability",
                f"{phishing_probability * 100:.2f}%",
            )
            col3.metric(
                "Benign Probability",
                f"{benign_probability * 100:.2f}%",
            )

        except Exception as exc:
            st.error(f"Unable to analyze URL: {exc}")


def render(storage_dir: Path = DEFAULT_STORAGE_DIR):
    st.title("🛡️ Threat Monitoring Dashboard")
    st.caption(
        "Real-time overview of scanned URLs, phishing detections, drift status, and active campaigns."
    )

    # Live URL scanning section
    render_live_url_scan()
    st.divider()

    weekly_history = load_weekly_results(storage_dir / "weekly_results.json")
    recent_scans = load_json_artifact(
        "recent_scans.json",
        storage_dir=storage_dir,
        default=[],
    )

    if not weekly_history:
        st.info(
            "No monitoring cycles have been run yet. Use the **Run Monitoring Cycle** button "
            "in the sidebar on the main app page to execute a batch through the pipeline."
        )
        return

    latest = weekly_history[-1]

    total_urls_scanned = sum(
        int(w.get("urls_scanned", 0)) for w in weekly_history
    )
    total_phishing = sum(
        int(w.get("phishing_detected", 0)) for w in weekly_history
    )

    drift_detected = bool(latest.get("drift_detected", False))
    drift_label = "⚠️ Drift Detected" if drift_detected else "✅ Stable"
    active_campaigns = int(latest.get("active_campaigns", 0))

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "URLs Scanned (Total)",
        f"{total_urls_scanned:,}",
        f"+{latest.get('urls_scanned', 0)} latest",
    )
    col2.metric(
        "Phishing Detected",
        f"{total_phishing:,}",
        f"+{latest.get('phishing_detected', 0)} latest",
    )
    col3.metric(
        "Drift Status",
        drift_label,
        f"Score: {latest.get('drift_score', 0.0):.3f}",
    )
    col4.metric(
        "Active Campaigns",
        f"{active_campaigns}",
        f"{latest.get('novel_campaigns', 0)} novel alerts",
    )

    st.divider()

    st.subheader(f"Latest Cycle Snapshot — {latest['week_id']}")

    f_acc = latest["frozen_metrics"].get("accuracy", 0.0) * 100
    a_acc = latest["adaptive_metrics"].get("accuracy", 0.0) * 100
    delta = a_acc - f_acc

    c1, c2, c3 = st.columns(3)

    c1.metric("Frozen Model Accuracy", f"{f_acc:.2f}%")
    c2.metric(
        "Adaptive Model Accuracy",
        f"{a_acc:.2f}%",
        f"{delta:+.2f}%",
    )
    c3.metric(
        "Retraining Triggered",
        "Yes" if latest.get("retraining_triggered") else "No",
    )

    st.divider()

    st.subheader("Recent URL Scan Results")

    if recent_scans:
        scans_df = pd.DataFrame(recent_scans)

        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:
            pred_filter = st.multiselect(
                "Filter by Prediction",
                options=sorted(scans_df["prediction"].astype(str).unique()),
                default=sorted(scans_df["prediction"].astype(str).unique()),
            )

        with filter_col2:
            novel_only = st.checkbox(
                "Show Novel Campaign URLs Only",
                value=False,
            )

        filtered = scans_df[
            scans_df["prediction"].astype(str).isin(pred_filter)
        ]

        if novel_only:
            filtered = filtered[filtered["novelty_flag"] == True]

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.warning("No URL scan records found yet.")


if __name__ == "__main__":
    st.set_page_config(
        page_title="Overview — Threat Monitoring",
        layout="wide",
    )
    render()
