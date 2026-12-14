import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dashboard.components import (
    DEFAULT_STORAGE_DIR,
    load_json_artifact,
    run_monitoring_cycle,
    _load_real_model_services,
)
from src.evaluation.comparison import load_weekly_results

DEMO_STORAGE_DIR = DEFAULT_STORAGE_DIR / "demo"

st.set_page_config(
    page_title="Adaptive Phishing URL Threat Monitor",
    page_icon="🛡️",
    layout="wide",
)


class _DemoModelAdapter:
    """Isolated fallback adapter used strictly in Demo Mode."""

    def __init__(self, seed: int = 42, adaptive: bool = False):
        from sklearn.ensemble import RandomForestClassifier

        self.adaptive = adaptive
        rng = np.random.default_rng(seed)
        X_legit = rng.normal(loc=0.20, scale=0.35, size=(120, 35))
        X_phish = rng.normal(loc=0.75, scale=0.35, size=(120, 35))
        self.X_base = np.vstack([X_legit, X_phish])
        self.y_base = np.array([0] * 120 + [1] * 120)
        self.clf = RandomForestClassifier(n_estimators=25, random_state=seed)
        self.clf.fit(self.X_base, self.y_base)

    def predict(self, urls, features):
        preds = self.clf.predict(features)
        return ["phishing" if p == 1 else "legitimate" for p in preds]

    def predict_with_details(self, urls, features):
        probs = self.clf.predict_proba(features)
        preds = self.clf.predict(features)
        out = []
        for i, url in enumerate(urls):
            phish_prob = float(probs[i][1]) if probs.shape[1] > 1 else float(probs[i][0])
            pred_label = "phishing" if preds[i] == 1 else "legitimate"
            conf = float(np.max(probs[i]))
            out.append({
                "url": url,
                "prediction": pred_label,
                "phishing_probability": round(phish_prob, 4),
                "confidence": round(conf, 4),
                "fused_embedding": np.asarray(features[i][:16], dtype=float).tolist(),
            })
        return out

    def selective_finetune(self, verified_batch: pd.DataFrame):
        if verified_batch.empty:
            return
        X_new = np.vstack(verified_batch["features"].tolist())
        y_new = np.array([
            1 if str(v).strip().lower() in {"phishing", "1", "true"} else 0
            for v in verified_batch["label"]
        ])
        if len(set(y_new)) >= 2:
            self.clf.fit(np.vstack([self.X_base, X_new]), np.concatenate([self.y_base, y_new]))


def _seed_demo_data(storage_dir: Path):
    """Populate isolated demo storage once; never touches Live Mode storage."""
    storage_dir.mkdir(parents=True, exist_ok=True)
    weekly_file = storage_dir / "weekly_results.json"
    if weekly_file.exists():
        return

    windows = [
        ("Oct 26", 0.932, 0.932, 0.082, 0.041, 0.062, False, False, False),
        ("Nov 02", 0.928, 0.930, 0.095, 0.048, 0.072, False, False, False),
        ("Nov 09", 0.915, 0.922, 0.140, 0.075, 0.108, False, False, False),
        ("Nov 16", 0.812, 0.865, 0.342, 0.215, 0.279, True, False, False),
        ("Nov 23", 0.774, 0.926, 0.388, 0.240, 0.314, True, True, True),
        ("Nov 30", 0.751, 0.938, 0.310, 0.165, 0.238, False, False, False),
        ("Dec 07", 0.736, 0.945, 0.365, 0.220, 0.293, True, True, True),
        ("Dec 14", 0.727, 0.952, 0.295, 0.150, 0.223, False, False, False),
    ]

    weekly_rows = []
    for dt, f_acc, a_acc, lat_d, conf_d, d_score, d_det, sus_d, retr in windows:
        weekly_rows.append({
            "week_id": dt,
            "timestamp": f"2026-{dt} 10:00:00",
            "frozen_metrics": {
                "accuracy": f_acc,
                "precision": round(f_acc - 0.012, 4),
                "recall": round(f_acc - 0.018, 4),
                "f1_score": round(f_acc - 0.015, 4),
            },
            "adaptive_metrics": {
                "accuracy": a_acc,
                "precision": round(a_acc - 0.006, 4),
                "recall": round(a_acc - 0.008, 4),
                "f1_score": round(a_acc - 0.007, 4),
            },
            "latent_drift": lat_d,
            "confidence_drift": conf_d,
            "drift_score": d_score,
            "drift_detected": d_det,
            "sustained_drift": sus_d,
            "trigger_retraining": retr,
            "retraining_triggered": retr,
            "urls_scanned": 48,
            "phishing_detected": 24,
            "active_campaigns": 4,
            "novel_campaigns": 3 if d_det else 1,
            "evaluated_samples": 48,
        })

    sample_urls = [
        ("Dec 14", "http://secure-login-verify-804.paypa1-alert.xyz/auth/update.php", "PhishTank", "phishing", 0.974, 0.974, "campaign_01", True, 0.86),
        ("Dec 14", "https://www.reuters.com/technology/cybersecurity/report-19", "Tranco", "legitimate", 0.009, 0.991, "benign_pool", False, 0.04),
        ("Dec 14", "https://microsoft-365-session-check-412.top/sso/login", "OpenPhish", "phishing", 0.962, 0.962, "campaign_02", True, 0.81),
        ("Dec 14", "https://docs.python.org/3/library/pathlib.html", "Tranco", "legitimate", 0.005, 0.995, "benign_pool", False, 0.02),
        ("Dec 14", "http://dhl-express-parcel-customs-902.xyz/track/confirm", "PhishTank", "phishing", 0.948, 0.948, "campaign_01", True, 0.79),
        ("Dec 14", "https://github.com/trending/python?since=daily", "Tranco", "legitimate", 0.011, 0.989, "benign_pool", False, 0.05),
        ("Dec 07", "https://hdfc-netbanking-kyc-update-331.top/verify/otp", "OpenPhish", "phishing", 0.955, 0.955, "campaign_03", False, 0.34),
        ("Dec 07", "https://stackoverflow.com/questions/7841209/pandas", "Tranco", "legitimate", 0.007, 0.993, "benign_pool", False, 0.03),
        ("Nov 30", "http://appleid-security-locked-774.net/support/unlock", "PhishTank", "phishing", 0.931, 0.931, "campaign_04", False, 0.28),
        ("Nov 23", "https://www.cloudflare.com/learning/security/threats/", "Tranco", "legitimate", 0.010, 0.990, "benign_pool", False, 0.04),
    ]

    scans = [
        {
            "window": w,
            "url": u,
            "source": s,
            "first_seen": f"2026-{w}T09:15:00Z",
            "prediction": p,
            "phishing_probability": prob,
            "confidence": conf,
            "cluster_id": cid,
            "is_new_campaign": nov,
            "novelty_score": nscore,
        }
        for w, u, s, p, prob, conf, cid, nov, nscore in sample_urls
    ]

    campaigns = [
        {
            "window": w,
            "url": u,
            "source": s,
            "cluster_id": cid,
            "is_new_campaign": nov,
            "novelty_score": nscore,
            "first_detected": f"2026-{w} 09:15:00",
        }
        for w, u, s, p, _, _, cid, nov, nscore in sample_urls
        if p == "phishing"
    ]

    weekly_file.write_text(json.dumps(weekly_rows, indent=2), encoding="utf-8")
    (storage_dir / "recent_scans.json").write_text(json.dumps(scans, indent=2), encoding="utf-8")
    (storage_dir / "campaign_results.json").write_text(json.dumps(campaigns, indent=2), encoding="utf-8")
    np.savez(storage_dir / "reference_stats.npz", embeddings=np.full((20, 16), 0.5), confidence=0.91)


def _normalize_scans_df(recent_scans: list) -> pd.DataFrame:
    """Normalize field names across components.py outputs and the shared data contract."""
    df = pd.DataFrame(recent_scans)
    if "cluster_id" not in df.columns and "campaign_id" in df.columns:
        df["cluster_id"] = df["campaign_id"]
    if "is_new_campaign" not in df.columns and "novelty_flag" in df.columns:
        df["is_new_campaign"] = df["novelty_flag"]
    if "phishing_probability" not in df.columns:
        df["phishing_probability"] = df.apply(
            lambda r: r.get("confidence", 0.5)
            if str(r.get("prediction", "")).lower() == "phishing"
            else round(1.0 - float(r.get("confidence", 0.5)), 4),
            axis=1,
        )
    if "novelty_score" not in df.columns:
        df["novelty_score"] = df.get("is_new_campaign", False).apply(lambda x: 0.82 if bool(x) else 0.15)
    if "window" not in df.columns and "week_id" in df.columns:
        df["window"] = df["week_id"]
    return df


def _normalize_campaigns_df(campaign_records: list) -> pd.DataFrame:
    df = pd.DataFrame(campaign_records)
    if "cluster_id" not in df.columns and "campaign_id" in df.columns:
        df["cluster_id"] = df["campaign_id"]
    if "is_new_campaign" not in df.columns and "novelty_flag" in df.columns:
        df["is_new_campaign"] = df["novelty_flag"]
    if "novelty_score" not in df.columns:
        df["novelty_score"] = df.get("is_new_campaign", False).apply(lambda x: 0.82 if bool(x) else 0.15)
    if "first_detected" not in df.columns and "timestamp" in df.columns:
        df["first_detected"] = df["timestamp"]
    if "source" not in df.columns:
        df["source"] = "PhishTank / OpenPhish"
    df["is_new_campaign"] = df.get("is_new_campaign", pd.Series(False, index=df.index)).astype(bool)
    return df


def _make_demo_batch(n_samples: int = 36) -> pd.DataFrame:
    rng = np.random.default_rng(int(datetime.now().timestamp()) % 10000)
    now_str = datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for i in range(n_samples):
        is_phish = i % 2 == 0
        if is_phish:
            feats = rng.normal(loc=0.18, scale=0.32, size=35)
            feats[16:] = rng.normal(loc=1.15, scale=0.30, size=19)
            url = f"http://secure-verify-{i}.paypa1-alert.xyz/auth/login.php"
            src, lbl = ("PhishTank" if i % 4 == 0 else "OpenPhish"), "phishing"
        else:
            feats = rng.normal(loc=0.20, scale=0.35, size=35)
            url = f"https://www.trusted-portal-{i}.org/home"
            src, lbl = "Tranco", "legitimate"
        rows.append({
            "url": url,
            "source": src,
            "first_seen": now_str,
            "label": lbl,
            "label_verified": True,
            "features": feats.tolist(),
        })
    return pd.DataFrame(rows)


def main():
    real_frozen, real_adaptive = _load_real_model_services()
    real_service_ready = real_frozen is not None and real_adaptive is not None

    with st.sidebar:
        st.header("Data Source & Mode")
        mode = st.radio(
            "Execution Mode",
            options=["Live Mode (Real Pipeline)", "Demo Mode (Simulated Replay)"],
            index=0 if real_service_ready else 1,
        )
        is_demo = mode.startswith("Demo")

        st.divider()
        st.header("Pipeline Controls")

        if not is_demo:
            if real_service_ready:
                st.success("Live Service: PhishingModelService connected")
                if st.button("Run Live Scan", use_container_width=True):
                    with st.spinner("Fetching live feeds and running inference..."):
                        from live_pipeline import run_live_pipeline
                        res = run_live_pipeline()
                    st.success("Live scan completed")
                    st.rerun()
            else:
                st.error("Live Service Unavailable: `PhishingModelService` not found in `src/models/`.")
        else:
            st.warning("Demo Mode: Displaying isolated simulated replay data.")
            if st.button("▶️ Run Simulated Demo Cycle", use_container_width=True):
                if "demo_frozen" not in st.session_state:
                    st.session_state["demo_frozen"] = _DemoModelAdapter(seed=42, adaptive=False)
                    st.session_state["demo_adaptive"] = _DemoModelAdapter(seed=42, adaptive=True)
                batch_df = _make_demo_batch()
                label_now = datetime.now().strftime("%b %d (%H:%M)")
                res = run_monitoring_cycle(
                    weekly_batch=batch_df,
                    week_id=label_now,
                    frozen_model=st.session_state["demo_frozen"],
                    adaptive_model=st.session_state["demo_adaptive"],
                    storage_dir=DEMO_STORAGE_DIR,
                )
                st.success(f"Demo cycle {res['week_id']} completed | Drift: {res['drift']['drift_score']:.3f}")

            if st.button("🔄 Reset Demo Data", use_container_width=True):
                for fname in ("weekly_results.json", "recent_scans.json", "campaign_results.json", "reference_stats.npz"):
                    p = DEMO_STORAGE_DIR / fname
                    if p.exists():
                        p.unlink()
                st.rerun()

    if is_demo:
        active_dir = DEMO_STORAGE_DIR
        _seed_demo_data(active_dir)
    else:
        active_dir = DEFAULT_STORAGE_DIR

    weekly_history = load_weekly_results(active_dir / "weekly_results.json")
    recent_scans = load_json_artifact("recent_scans.json", storage_dir=active_dir, default=[])
    campaign_records = load_json_artifact("campaign_results.json", storage_dir=active_dir, default=[])

    st.title("🛡️ Adaptive Phishing URL Threat Monitor")
    if is_demo:
        st.info("**DEMO MODE** — Showing simulated replay metrics (`data/monitoring_results/demo/`). Switch to **Live Mode** in the sidebar once real pipeline outputs are generated.")
    else:
        st.caption("LIVE MODE — Connected to real ingestion, model inference, clustering, and drift outputs.")

    if not weekly_history and not recent_scans:
        st.error(
            "No live pipeline results found in `data/monitoring_results/`. "
            "Run the end-to-end ingestion/inference/clustering pipeline first, or switch to **Demo Mode** in the sidebar to inspect UI components."
        )
        return

    latest = weekly_history[-1] if weekly_history else {}
    scans_df = _normalize_scans_df(recent_scans) if recent_scans else pd.DataFrame()

    total_urls = sum(int(w.get("urls_scanned", 0)) for w in weekly_history) if weekly_history else len(scans_df)
    phish_urls = sum(int(w.get("phishing_detected", 0)) for w in weekly_history) if weekly_history else (
        int((scans_df["prediction"].astype(str).str.lower() == "phishing").sum()) if not scans_df.empty else 0
    )
    benign_urls = max(0, total_urls - phish_urls)
    active_campaigns = int(latest.get("active_campaigns", 0))
    last_cycle_time = latest.get("timestamp", latest.get("week_id", "N/A"))
    ingestion_status = "Healthy (Synced)" if weekly_history else "Pending"

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total URLs Scanned", f"{total_urls:,}")
    k2.metric("Phishing Detections", f"{phish_urls:,}")
    k3.metric("Benign / Legitimate", f"{benign_urls:,}")
    k4.metric("Active Campaigns", f"{active_campaigns}")
    k5.metric("Ingestion Status", ingestion_status, f"Last: {last_cycle_time}")

    tab_overview, tab_monitoring, tab_campaigns = st.tabs([
        "🛡️ Overview & Live Scans",
        "📈 Model Monitoring & Drift",
        "🎯 Campaigns & Novelty",
    ])

    # ---------------- TAB 1: OVERVIEW ----------------
    with tab_overview:
        col_left, col_right = st.columns([1, 1])

        with col_left:
            st.subheader("Source Distribution")
            if not scans_df.empty and "source" in scans_df.columns:
                src_counts = scans_df["source"].value_counts().reset_index()
                src_counts.columns = ["Source", "URL Count"]
                fig_src = px.pie(src_counts, names="Source", values="URL Count", hole=0.45)
                fig_src.update_layout(height=300, margin=dict(t=20, b=20))
                st.plotly_chart(fig_src, use_container_width=True, key="chart_source_dist")
            else:
                st.info("No source distribution records available.")

        with col_right:
            st.subheader(f"Latest Cycle Snapshot — {latest.get('week_id', 'Latest')}")
            f_acc = latest.get("frozen_metrics", {}).get("accuracy", 0.0) * 100
            a_acc = latest.get("adaptive_metrics", {}).get("accuracy", 0.0) * 100
            drift_txt = "⚠️ Drift Detected" if latest.get("drift_detected") else "✅ Stable"
            st.metric("Frozen Baseline Accuracy", f"{f_acc:.2f}%")
            st.metric("Adaptive Model Accuracy", f"{a_acc:.2f}%", f"{a_acc - f_acc:+.2f}%")
            st.metric("Drift Status", drift_txt, f"Score: {latest.get('drift_score', 0.0):.3f}")

        st.divider()
        st.subheader("URL Inspection Table")
        if not scans_df.empty:
            f1, f2, f3, f4 = st.columns(4)
            with f1:
                classes = sorted(scans_df["prediction"].astype(str).unique())
                sel_class = st.multiselect("Class (Prediction)", options=classes, default=classes, key="flt_class")
            with f2:
                sources = sorted(scans_df["source"].astype(str).unique()) if "source" in scans_df.columns else []
                sel_source = st.multiselect("Source", options=sources, default=sources, key="flt_source")
            with f3:
                camps = sorted(scans_df["cluster_id"].astype(str).unique()) if "cluster_id" in scans_df.columns else []
                sel_camp = st.multiselect("Campaign (Cluster ID)", options=camps, default=camps, key="flt_camp")
            with f4:
                novel_only = st.checkbox("Novelty Only (New Campaigns)", value=False, key="flt_novel")

            filtered = scans_df[scans_df["prediction"].astype(str).isin(sel_class)]
            if sel_source and "source" in filtered.columns:
                filtered = filtered[filtered["source"].astype(str).isin(sel_source)]
            if sel_camp and "cluster_id" in filtered.columns:
                filtered = filtered[filtered["cluster_id"].astype(str).isin(sel_camp)]
            if novel_only and "is_new_campaign" in filtered.columns:
                filtered = filtered[filtered["is_new_campaign"].astype(bool) == True]

            display_cols = [
                c for c in [
                    "window", "url", "source", "prediction", "phishing_probability",
                    "confidence", "cluster_id", "is_new_campaign", "novelty_score", "first_seen"
                ]
                if c in filtered.columns
            ]
            st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)

    # ---------------- TAB 2: MODEL MONITORING & DRIFT ----------------
    with tab_monitoring:
        if not scans_df.empty:
            st.subheader("Confidence & Phishing Probability Distributions")
            d1, d2 = st.columns(2)
            with d1:
                if "phishing_probability" in scans_df.columns:
                    fig_prob = px.histogram(
                        scans_df, x="phishing_probability", color="prediction", nbins=20,
                        title="Phishing Probability Distribution",
                        color_discrete_map={"phishing": "#e76f51", "legitimate": "#2a9d8f", "benign": "#2a9d8f"},
                    )
                    fig_prob.update_layout(height=300)
                    st.plotly_chart(fig_prob, use_container_width=True, key="chart_prob_dist")
            with d2:
                if "confidence" in scans_df.columns:
                    fig_conf = px.histogram(
                        scans_df, x="confidence", color="prediction", nbins=20,
                        title="Model Confidence Distribution",
                        color_discrete_map={"phishing": "#e76f51", "legitimate": "#2a9d8f", "benign": "#2a9d8f"},
                    )
                    fig_conf.update_layout(height=300)
                    st.plotly_chart(fig_conf, use_container_width=True, key="chart_conf_dist")

        if weekly_history:
            df = pd.DataFrame([
                {
                    "window": e["week_id"],
                    "timestamp": e.get("timestamp", ""),
                    "frozen_accuracy": e.get("frozen_metrics", {}).get("accuracy", 0.0),
                    "adaptive_accuracy": e.get("adaptive_metrics", {}).get("accuracy", 0.0),
                    "frozen_f1": e.get("frozen_metrics", {}).get("f1_score", 0.0),
                    "adaptive_f1": e.get("adaptive_metrics", {}).get("f1_score", 0.0),
                    "latent_drift": e.get("latent_drift", 0.0),
                    "confidence_drift": e.get("confidence_drift", 0.0),
                    "drift_score": e.get("drift_score", 0.0),
                    "drift_detected": bool(e.get("drift_detected", False)),
                    "sustained_drift": bool(e.get("sustained_drift", e.get("retraining_triggered", False))),
                    "trigger_retraining": bool(e.get("trigger_retraining", e.get("retraining_triggered", False))),
                }
                for e in weekly_history
            ])

            st.subheader("Frozen vs Adaptive Accuracy Over Time")
            fig_perf = go.Figure()
            fig_perf.add_trace(go.Scatter(
                x=df["window"], y=df["frozen_accuracy"], mode="lines+markers",
                name="Frozen Baseline", line=dict(color="#e76f51", width=3, dash="dash"),
            ))
            fig_perf.add_trace(go.Scatter(
                x=df["window"], y=df["adaptive_accuracy"], mode="lines+markers",
                name="Adaptive Model", line=dict(color="#2a9d8f", width=3),
            ))
            fig_perf.update_layout(yaxis=dict(range=[0.4, 1.05], title="Accuracy"), height=330, hovermode="x unified")
            st.plotly_chart(fig_perf, use_container_width=True, key="chart_perf")

            st.subheader("Latent, Confidence & Overall Drift Timeline")
            fig_drift = go.Figure()
            fig_drift.add_trace(go.Scatter(x=df["window"], y=df["drift_score"], mode="lines+markers", name="Overall Drift Score", line=dict(color="#264653", width=3)))
            fig_drift.add_trace(go.Scatter(x=df["window"], y=df["latent_drift"], mode="lines+markers", name="Latent Drift", line=dict(color="#457b9d", width=2, dash="dot")))
            fig_drift.add_trace(go.Scatter(x=df["window"], y=df["confidence_drift"], mode="lines+markers", name="Confidence Drift", line=dict(color="#f4a261", width=2, dash="dot")))
            fig_drift.add_hline(y=0.25, line_dash="dash", line_color="red", annotation_text="Threshold (0.25)")
            fig_drift.update_layout(height=330, yaxis_title="Drift Score")
            st.plotly_chart(fig_drift, use_container_width=True, key="chart_drift")

            st.subheader("Drift Status, Sustained Drift & Retraining Alert History")
            ev_df = df[[
                "window", "timestamp", "latent_drift", "confidence_drift",
                "drift_score", "drift_detected", "sustained_drift", "trigger_retraining"
            ]].copy()
            ev_df.columns = [
                "Window", "Timestamp", "Latent Drift", "Confidence Drift",
                "Overall Drift", "Drift Detected", "Sustained Drift", "Trigger Retraining"
            ]
            st.dataframe(ev_df, use_container_width=True, hide_index=True)

    # ---------------- TAB 3: CAMPAIGNS & NOVELTY ----------------
    with tab_campaigns:
        if not campaign_records:
            st.info("No campaign clustering records found.")
        else:
            cdf = _normalize_campaigns_df(campaign_records)
            novel_df = cdf[cdf["is_new_campaign"] == True]

            c1, c2, c3 = st.columns(3)
            c1.metric("URLs Clustered", f"{len(cdf):,}")
            c2.metric("Active Campaigns", f"{cdf['cluster_id'].nunique() if 'cluster_id' in cdf.columns else 0}")
            c3.metric("New Campaigns / Novel Alerts", f"{len(novel_df):,}")

            if "cluster_id" in cdf.columns:
                st.subheader("Campaign IDs & Cluster Sizes")
                summary_df = (
                    cdf.groupby("cluster_id", as_index=False)
                    .agg(
                        campaign_size=("url", "count"),
                        new_campaign_flags=("is_new_campaign", "sum"),
                        max_novelty_score=("novelty_score", "max"),
                        first_detected=("first_detected", "min"),
                        sources=("source", lambda s: ", ".join(sorted(set(s.astype(str))))),
                    )
                    .sort_values("campaign_size", ascending=False)
                )
                fig_c = px.bar(
                    summary_df, x="cluster_id", y="campaign_size", color="max_novelty_score", text_auto=True,
                    labels={"cluster_id": "Campaign ID", "campaign_size": "Cluster Size", "max_novelty_score": "Novelty Score"},
                    color_continuous_scale="Tealgrn",
                )
                fig_c.update_layout(height=330)
                st.plotly_chart(fig_c, use_container_width=True, key="chart_camp")

                st.subheader("Campaign Summary Table")
                st.dataframe(summary_df, use_container_width=True, hide_index=True)

            st.subheader("🚨 New Campaigns & Novelty Alerts")
            if not novel_df.empty:
                d_cols = [c for c in ["cluster_id", "url", "source", "novelty_score", "is_new_campaign", "first_detected"] if c in novel_df.columns]
                st.dataframe(novel_df[d_cols], use_container_width=True, hide_index=True)
            else:
                st.success("No novel campaign outliers flagged.")


if __name__ == "__main__":
    main()
