"""
Member 3 — Dashboard Page 3: Phishing Campaigns & Novelty Alerts
Displays clustered phishing campaigns, campaign distribution charts,
and novel campaign URLs flagged for adaptive retraining.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dashboard.components import load_json_artifact, DEFAULT_STORAGE_DIR


def render(storage_dir: Path = DEFAULT_STORAGE_DIR):
    st.title("🎯 Phishing Campaigns & Novelty Alerts")
    st.caption("Track recurring phishing infrastructure clusters and newly emerging campaign patterns.")

    campaign_records = load_json_artifact("campaign_results.json", storage_dir=storage_dir, default=[])
    if not campaign_records:
        st.info("No campaign clustering data found yet. Run a monitoring cycle from the sidebar first.")
        return

    df = pd.DataFrame(campaign_records)
    if "novelty_flag" not in df.columns:
        df["novelty_flag"] = False
    df["novelty_flag"] = df["novelty_flag"].astype(bool)

    total_urls = len(df)
    unique_campaigns = df["campaign_id"].nunique() if "campaign_id" in df.columns else 0
    novel_df = df[df["novelty_flag"] == True]
    novel_count = len(novel_df)

    c1, c2, c3 = st.columns(3)
    c1.metric("URLs Clustered", f"{total_urls:,}")
    c2.metric("Active Campaigns", f"{unique_campaigns}")
    c3.metric("Novelty Alerts Flagged", f"{novel_count}")

    st.divider()

    if "campaign_id" in df.columns:
        st.subheader("URLs per Phishing Campaign")
        counts = (
            df.groupby("campaign_id", as_index=False)
            .agg(
                url_count=("url", "count"),
                novel_alerts=("novelty_flag", "sum"),
            )
            .sort_values("url_count", ascending=False)
        )

        fig = px.bar(
            counts,
            x="campaign_id",
            y="url_count",
            color="novel_alerts",
            text_auto=True,
            labels={
                "campaign_id": "Campaign ID",
                "url_count": "Detected URLs",
                "novel_alerts": "Novel Alerts",
            },
            color_continuous_scale="Tealgrn",
        )
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("🚨 Novelty Alerts (Flagged for Retraining)")
    if not novel_df.empty:
        display_cols = [c for c in ["week_id", "url", "campaign_id", "cluster_method", "timestamp"] if c in novel_df.columns]
        st.dataframe(novel_df[display_cols], use_container_width=True, hide_index=True)
    else:
        st.success("No novel campaign anomalies flagged in the recorded windows.")

    st.divider()

    st.subheader("All Campaign Assignments")
    all_cols = [c for c in ["week_id", "url", "campaign_id", "novelty_flag", "cluster_method", "timestamp"] if c in df.columns]
    st.dataframe(df[all_cols], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Campaigns & Novelty", layout="wide")
    render()
