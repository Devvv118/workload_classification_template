"""
ui/pages/3_Forecast.py  —  Capacity & performance forecasting
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timezone, timedelta

st.set_page_config(page_title="Forecast · IO Platform", page_icon="📈", layout="wide")
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@400;500&display=swap');
  html,[class*="css"]{font-family:'Inter',sans-serif}
  .section-header{font-size:.7rem;font-weight:600;letter-spacing:.12em;text-transform:uppercase;color:#4B5563;border-bottom:1px solid #1F2937;padding-bottom:.4rem;margin-bottom:1rem}
  .metric-card{background:#111827;border:1px solid #1F2937;border-radius:10px;padding:1rem 1.4rem}
  .metric-label{font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;color:#6B7280;margin-bottom:.2rem}
  .metric-value{font-size:1.8rem;font-weight:700;color:#F9FAFB;font-family:'JetBrains Mono',monospace}
  div[data-testid="stSidebar"]{background:#0D1117 !important}
</style>
""", unsafe_allow_html=True)

st.markdown("## 📈 Capacity & Performance Forecast")
st.markdown("<div class='section-header'>72-hour horizon · per-volume analysis</div>", unsafe_allow_html=True)

# ── Controls ──────────────────────────────────────────────────────────────────
col_ctrl, col_scenario = st.columns([2, 1])
with col_ctrl:
    volume_id   = st.text_input("Volume ID", value="vol-0042")
    horizon_h   = st.slider("Forecast horizon (hours)", 12, 168, 72, step=12)
with col_scenario:
    st.markdown("<br>", unsafe_allow_html=True)
    scenario = st.selectbox("Generate scenario", [
        "Steady Growth", "Rapid Fill", "Bursty Workload", "Healthy / Stable",
    ])

# ── Generate synthetic history ────────────────────────────────────────────────
def make_history(scenario: str, n: int = 120) -> pd.DataFrame:
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    t = [base + timedelta(hours=i) for i in range(n)]

    if scenario == "Rapid Fill":
        util = np.clip(50 + np.arange(n) * 0.4 + np.random.normal(0, 1.5, n), 0, 100)
        tp   = 800 + np.random.normal(0, 40, n)
        lat  = 1500 + np.arange(n) * 20 + np.random.normal(0, 100, n)
    elif scenario == "Bursty Workload":
        util = 60 + 20*np.sin(np.arange(n)*0.3) + np.random.normal(0, 3, n)
        tp   = 400 + 200*np.abs(np.sin(np.arange(n)*0.3)) + np.random.normal(0, 30, n)
        lat  = 1000 + 3000*np.abs(np.sin(np.arange(n)*0.3)) + np.random.normal(0, 200, n)
    elif scenario == "Healthy / Stable":
        util = 45 + np.random.normal(0, 2, n)
        tp   = 150 + np.random.normal(0, 15, n)
        lat  = 450 + np.random.normal(0, 30, n)
    else:  # Steady Growth
        util = np.clip(40 + np.arange(n) * 0.25 + np.random.normal(0, 2, n), 0, 100)
        tp   = 200 + np.random.normal(0, 20, n)
        lat  = 800 + np.arange(n) * 5 + np.random.normal(0, 50, n)

    return pd.DataFrame({
        "timestamp_utc":  [ts.isoformat() for ts in t],
        "disk_util_pct":  np.clip(util, 0, 100),
        "throughput_mbps":np.clip(tp, 10, 3000),
        "latency_us":     np.clip(lat, 200, 20000),
        "iops":           np.random.randint(5000, 30000, n).astype(float),
    })

history_df = make_history(scenario)

# ── Run forecaster ─────────────────────────────────────────────────────────────
from ml.forecasting.forecaster import ForecastingPipeline
pipeline = ForecastingPipeline(horizon_hours=horizon_h, slo_p99_us=5000.0)
result   = pipeline.run(volume_id, history_df)

cap  = result["capacity_forecast"]
bw   = result["bandwidth_forecast"]
lat  = result["latency_risk_forecast"]

# ── KPI row ───────────────────────────────────────────────────────────────────
WARN_COLORS = {"OK": "#10B981", "WARNING": "#F59E0B", "CRITICAL": "#EF4444"}
RISK_COLORS = {"LOW": "#10B981", "MEDIUM": "#A5B4FC", "HIGH": "#F59E0B", "CRITICAL": "#EF4444"}

k1, k2, k3, k4 = st.columns(4)

def kpi_card(col, label, value, sub="", color="#F9FAFB"):
    col.markdown(f"""
    <div class='metric-card'>
      <div class='metric-label'>{label}</div>
      <div class='metric-value' style='color:{color}'>{value}</div>
      <div style='font-size:.75rem;color:#6B7280;margin-top:.2rem'>{sub}</div>
    </div>""", unsafe_allow_html=True)

dtf_val   = f"{cap.days_to_fill:.0f}d" if cap.days_to_fill else "∞"
dtf_color = WARN_COLORS.get(cap.warning_level, "#F9FAFB")
kpi_card(k1, "Days to Fill",      dtf_val,            cap.warning_level,   dtf_color)
kpi_card(k2, "Current Util",      f"{cap.current_util_pct:.1f}%",
         f"Trend: {cap.trend_slope_pct_per_day:+.3f}%/day")
kpi_card(k3, "p99 Bandwidth",     f"{bw.p99_mbps:.0f} MB/s",  f"p50: {bw.p50_mbps:.0f} · p95: {bw.p95_mbps:.0f}")
kpi_card(k4, "Latency Risk",      lat.risk_level,
         f"SLO breach prob: {lat.slo_breach_probability:.0%}",
         RISK_COLORS.get(lat.risk_level, "#F9FAFB"))

st.markdown("<br>", unsafe_allow_html=True)

# ── Utilization time series + forecast ────────────────────────────────────────
chart_left, chart_right = st.columns(2)

with chart_left:
    st.markdown("<div class='section-header'>Utilization Trend + Forecast</div>", unsafe_allow_html=True)
    ts = pd.to_datetime(history_df["timestamp_utc"], utc=True)
    util_vals = history_df["disk_util_pct"].values

    # Project forward
    slope = cap.trend_slope_pct_per_day / 24
    future_hours = np.arange(1, horizon_h + 1)
    future_ts  = [ts.iloc[-1] + timedelta(hours=int(h)) for h in future_hours]
    future_util = np.clip(util_vals[-1] + slope * future_hours, 0, 100)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ts, y=util_vals, name="Historical",
        line=dict(color="#00D4FF", width=2),
        fill="tozeroy", fillcolor="rgba(0,212,255,0.05)",
    ))
    fig.add_trace(go.Scatter(
        x=future_ts, y=future_util, name="Forecast",
        line=dict(color="#F59E0B", width=2, dash="dot"),
        fill="tozeroy", fillcolor="rgba(245,158,11,0.05)",
    ))
    fig.add_hline(y=85, line_dash="dash", line_color="rgba(239,68,68,0.33)",
                  annotation_text="Critical (85%)", annotation_font_color="#EF4444")
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#9CA3AF", height=300,
        yaxis=dict(range=[0, 105], gridcolor="#1F2937", ticksuffix="%"),
        xaxis=dict(gridcolor="#1F2937"),
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig, use_container_width=True)

with chart_right:
    st.markdown("<div class='section-header'>Latency Trend</div>", unsafe_allow_html=True)
    lat_vals = history_df["latency_us"].values
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=ts, y=lat_vals, name="p99 Latency",
        line=dict(color="#8B5CF6", width=2),
        fill="tozeroy", fillcolor="rgba(139,92,246,0.05)",
    ))
    fig2.add_hline(y=5000, line_dash="dash", line_color="rgba(239,68,68,0.33)",
                   annotation_text="SLO (5,000 µs)", annotation_font_color="#EF4444")
    fig2.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#9CA3AF", height=300,
        yaxis=dict(gridcolor="#1F2937", ticksuffix=" µs"),
        xaxis=dict(gridcolor="#1F2937"),
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig2, use_container_width=True)

# ── Bandwidth quantile bars ────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Bandwidth Demand Forecast</div>", unsafe_allow_html=True)
bw_fig = go.Figure(go.Bar(
    x=["p50 (median)", "p95", "p99 (peak forecast)"],
    y=[bw.p50_mbps, bw.p95_mbps, bw.p99_mbps],
    marker_color=["#10B981", "#F59E0B", "#EF4444"],
    text=[f"{v:.0f} MB/s" for v in [bw.p50_mbps, bw.p95_mbps, bw.p99_mbps]],
    textposition="outside",
))
bw_fig.update_layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font_color="#9CA3AF", height=240,
    yaxis=dict(gridcolor="#1F2937", ticksuffix=" MB/s"),
    margin=dict(l=0, r=0, t=10, b=0),
    showlegend=False,
)
st.plotly_chart(bw_fig, use_container_width=True)

# ── Forecast summary table ────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Forecast Summary</div>", unsafe_allow_html=True)
summary_rows = {
    "Volume ID":                volume_id,
    "Forecast Horizon":         f"{horizon_h} hours",
    "Current Utilization":      f"{cap.current_util_pct:.1f}%",
    "Growth Rate":              f"{cap.trend_slope_pct_per_day:+.3f}% / day",
    "Days to Fill":             f"{cap.days_to_fill:.0f}" if cap.days_to_fill else "N/A (stable/declining)",
    "Fill Date Estimate":       cap.fill_date_estimate[:10] if cap.fill_date_estimate else "—",
    "Forecast Confidence":      f"{cap.confidence:.0%}",
    "Capacity Warning Level":   cap.warning_level,
    "p99 Bandwidth (forecast)": f"{bw.p99_mbps:.0f} MB/s",
    "Current p99 Latency":      f"{lat.current_p99_us:.0f} µs",
    "Forecast p99 Latency":     f"{lat.forecast_p99_us:.0f} µs",
    "SLO Breach Probability":   f"{lat.slo_breach_probability:.0%}",
    "Latency Risk Level":       lat.risk_level,
}
st.dataframe(
    pd.DataFrame(summary_rows.items(), columns=["Metric", "Value"]),
    hide_index=True, use_container_width=True,
)
