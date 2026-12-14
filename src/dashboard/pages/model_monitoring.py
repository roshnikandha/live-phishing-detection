"""
Member 3 — Dashboard Page 2: Model Monitoring & Drift Tracking
Displays Frozen vs Adaptive comparison charts, metric breakdown,
drift score timeline, and drift/retraining event history.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluation.comparison import load_weekly_results
from src.dashboard.components import DEFAULT_STORAGE_DIR


def render(storage_dir: Path = DEFAULT_STORAGE_DIR):
    st.title("📈 Model Monitoring & Drift Analytics")
    st.caption("Track Frozen vs Adaptive model performance and concept drift over time.")

    weekly_history = load_weekly_results(storage_dir / "weekly_results.json")
    if not weekly_history:
        st.info("No evaluation history found yet. Run at least one monitoring cycle first.")
        return

    rows = []
    for entry in weekly_history:
        rows.append({
            "week_id": entry["week_id"],
            "timestamp": entry.get("timestamp", ""),
            "frozen_accuracy": entry["frozen_metrics"].get("accuracy", 0.0),
            "adaptive_accuracy": entry["adaptive_metrics"].get("accuracy", 0.0),
            "frozen_precision": entry["frozen_metrics"].get("precision", 0.0),
            "adaptive_precision": entry["adaptive_metrics"].get("precision", 0.0),
            "frozen_recall": entry["frozen_metrics"].get("recall", 0.0),
            "adaptive_recall": entry["adaptive_metrics"].get("recall", 0.0),
            "frozen_f1": entry["frozen_metrics"].get("f1_score", 0.0),
            "adaptive_f1": entry["adaptive_metrics"].get("f1_score", 0.0),
            "latent_drift": entry.get("latent_drift", 0.0),
            "confidence_drift": entry.get("confidence_drift", 0.0),
            "drift_score": entry.get("drift_score", 0.0),
            "drift_detected": bool(entry.get("drift_detected", False)),
            "retraining_triggered": bool(entry.get("retraining_triggered", False)),
        })
    df = pd.DataFrame(rows)

    # 1. Frozen vs Adaptive Performance Line Chart
    st.subheader("Frozen vs Adaptive Model Performance Over Time")
    metric_choice = st.selectbox(
        "Select metric to plot over weeks:",
        options=["accuracy", "f1", "precision", "recall"],
        format_func=lambda m: {"accuracy": "Accuracy", "f1": "F1-Score", "precision": "Precision", "recall": "Recall"}[m],
    )

    fig_perf = go.Figure()
    fig_perf.add_trace(go.Scatter(
        x=df["week_id"], y=df[f"frozen_{metric_choice}"],
        mode="lines+markers", name="Frozen Baseline Model",
        line=dict(color="#e76f51", width=3, dash="dash"),
    ))
    fig_perf.add_trace(go.Scatter(
        x=df["week_id"], y=df[f"adaptive_{metric_choice}"],
        mode="lines+markers", name="Adaptive Model",
        line=dict(color="#2a9d8f", width=3),
    ))
    fig_perf.update_layout(
        yaxis=dict(range=[0, 1.05], title=metric_choice.upper()),
        xaxis_title="Monitoring Window",
        hovermode="x unified",
        height=380,
    )
    st.plotly_chart(fig_perf, use_container_width=True)

    # 2. Accuracy / Precision / Recall / F1 Comparison Bar Chart
    st.subheader("Accuracy / Precision / Recall / F1 Comparison")
    selected_week = st.selectbox("Inspect metrics for week:", options=df["week_id"].tolist(), index=len(df) - 1)
    week_row = df[df["week_id"] == selected_week].iloc[0]

    bar_df = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"] * 2,
        "Score": [
            week_row["frozen_accuracy"], week_row["frozen_precision"],
            week_row["frozen_recall"], week_row["frozen_f1"],
            week_row["adaptive_accuracy"], week_row["adaptive_precision"],
            week_row["adaptive_recall"], week_row["adaptive_f1"],
        ],
        "Model": ["Frozen"] * 4 + ["Adaptive"] * 4,
    })
    fig_bar = px.bar(
        bar_df, x="Metric", y="Score", color="Model", barmode="group",
        text_auto=".3f", color_discrete_map={"Frozen": "#e76f51", "Adaptive": "#2a9d8f"},
    )
    fig_bar.update_layout(yaxis=dict(range=[0, 1.1]), height=360)
    st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # 3. Drift Score Timeline
    st.subheader("Drift Score Timeline")
    fig_drift = go.Figure()
    fig_drift.add_trace(go.Scatter(
        x=df["week_id"], y=df["drift_score"],
        mode="lines+markers", name="Combined Drift Score",
        line=dict(color="#264653", width=3),
    ))
    fig_drift.add_trace(go.Scatter(
        x=df["week_id"], y=df["latent_drift"],
        mode="lines+markers", name="Latent Drift",
        line=dict(color="#457b9d", width=2, dash="dot"),
    ))
    fig_drift.add_trace(go.Scatter(
        x=df["week_id"], y=df["confidence_drift"],
        mode="lines+markers", name="Confidence Drift",
        line=dict(color="#f4a261", width=2, dash="dot"),
    ))
    fig_drift.add_hline(y=0.25, line_dash="dash", line_color="red", annotation_text="Drift Threshold (0.25)")
    fig_drift.update_layout(xaxis_title="Monitoring Window", yaxis_title="Drift Score", height=360)
    st.plotly_chart(fig_drift, use_container_width=True)

    # 4. Drift Alert & Retraining Event History
    st.subheader("Drift Alert & Retraining Event History")
    event_df = df[[
        "week_id", "timestamp", "latent_drift", "confidence_drift",
        "drift_score", "drift_detected", "retraining_triggered"
    ]].copy()
    event_df.columns = [
        "Week", "Timestamp", "Latent Drift", "Confidence Drift",
        "Drift Score", "Drift Alert", "Retraining Triggered"
    ]
    st.dataframe(event_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Model Monitoring & Drift", layout="wide")
    render()
