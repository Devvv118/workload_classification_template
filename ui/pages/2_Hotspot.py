"""
ui/pages/2_Hotspot.py  —  Hotspot detection page
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="Hotspot · IO Platform", page_icon="🔥", layout="wide")

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@400;500&display=swap');
  html,[class*="css"]{font-family:'Inter',sans-serif}
  .section-header{font-size:.7rem;font-weight:600;letter-spacing:.12em;text-transform:uppercase;color:#4B5563;border-bottom:1px solid #1F2937;padding-bottom:.4rem;margin-bottom:1rem}
  div[data-testid="stSidebar"]{background:#0D1117 !important}
</style>
""", unsafe_allow_html=True)

st.markdown("## 🔥 Hotspot Detection")
st.markdown("<div class='section-header'>Rule-based fast path + Isolation Forest ML scoring</div>", unsafe_allow_html=True)

col_form, col_result = st.columns([1, 1], gap="large")

with col_form:
    st.markdown("<div class='section-header'>Volume Metrics</div>", unsafe_allow_html=True)

    # Quick scenario buttons
    st.markdown("**Scenarios**")
    sc1, sc2, sc3 = st.columns(3)
    scenario = None
    if sc1.button("Normal"):    scenario = "normal"
    if sc2.button("Warning"):   scenario = "warning"
    if sc3.button("Critical"):  scenario = "critical"

    defaults = {
        "normal":   dict(util=55.0, lat=800.0,  tp=200.0,  iops=12000, qd=8),
        "warning":  dict(util=83.0, lat=6000.0, tp=500.0,  iops=18000, qd=20),
        "critical": dict(util=96.5, lat=16000.0,tp=1100.0, iops=52000, qd=60),
        None:       dict(util=55.0, lat=800.0,  tp=200.0,  iops=12000, qd=8),
    }
    d = defaults[scenario]

    disk_util    = st.slider("Disk Utilization %",  0.0, 100.0, float(d["util"]),  step=0.5)
    latency_us   = st.slider("Latency (µs)",        50,  20000, int(d["lat"]),      step=100)
    throughput   = st.slider("Throughput (MB/s)",   0,   1500,  int(d["tp"]),       step=10)
    iops         = st.slider("IOPS",                0,   70000, int(d["iops"]),     step=500)
    queue_depth  = st.slider("Queue Depth",         1,   64,    int(d["qd"]))
    read_ratio   = st.slider("Read Ratio",          0.0, 1.0,   0.6,        step=0.01)
    block_size_kb= st.select_slider("Block Size (KB)", [4,8,16,32,64,128,256,512,1024], value=8)

with col_result:
    st.markdown("<div class='section-header'>Detection Result</div>", unsafe_allow_html=True)

    from ml.hotspot_detection.detector import RuleBasedHotspotDetector, HotspotDetector, HotspotSeverity

    metric = dict(
        volume_id="ui-vol-001", node_id="node-01",
        disk_util_pct=disk_util, latency_us=latency_us,
        throughput_mbps=throughput, iops=iops,
        queue_depth=queue_depth, read_ratio=read_ratio,
        block_size_kb=block_size_kb,
    )

    # Compute derived features
    from feature_engineering.features import prepare_feature_vector
    feats = prepare_feature_vector(metric)
    metric.update(feats)

    detector = HotspotDetector()

    # Try loading ML model
    hotspot_model = Path("models/hotspot_detector_latest.pkl")
    if hotspot_model.exists():
        try:
            detector.load_ml(str(hotspot_model))
        except Exception:
            pass

    event = detector.detect(metric)

    SEVERITY_CONFIG = {
        None:       dict(color="#10B981", bg="#052e16", label="NO HOTSPOT",  icon="✅", gauge_val=5),
        "LOW":      dict(color="#10B981", bg="#052e16", label="LOW",         icon="🟢", gauge_val=20),
        "MEDIUM":   dict(color="#A5B4FC", bg="#1e1b4b", label="MEDIUM",      icon="🔵", gauge_val=45),
        "HIGH":     dict(color="#FCD34D", bg="#451a03", label="HIGH",        icon="🟡", gauge_val=72),
        "CRITICAL": dict(color="#FCA5A5", bg="#450a0a", label="CRITICAL",    icon="🔴", gauge_val=95),
    }

    sev_key  = event.severity if event else None
    cfg      = SEVERITY_CONFIG.get(sev_key, SEVERITY_CONFIG[None])

    # Gauge
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=cfg["gauge_val"],
        number={"suffix": "", "font": {"size": 0}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#4B5563", "tickfont": {"color": "#4B5563"}},
            "bar": {"color": cfg["color"], "thickness": 0.3},
            "bgcolor": "#111827",
            "bordercolor": "#1F2937",
            "steps": [
                {"range": [0,  25],  "color": "#052e16"},
                {"range": [25, 50],  "color": "#1e1b4b"},
                {"range": [50, 75],  "color": "#451a03"},
                {"range": [75, 100], "color": "#450a0a"},
            ],
            "threshold": {"line": {"color": cfg["color"], "width": 4}, "value": cfg["gauge_val"]},
        },
        domain={"x": [0, 1], "y": [0, 1]},
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#9CA3AF", height=220,
        margin=dict(l=20, r=20, t=20, b=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Severity banner
    st.markdown(f"""
    <div style='background:{cfg["bg"]};border:1px solid {cfg["color"]}44;border-left:4px solid {cfg["color"]};
         border-radius:8px;padding:1rem 1.2rem;margin-bottom:1rem;text-align:center'>
      <div style='font-size:2rem'>{cfg["icon"]}</div>
      <div style='font-size:1.4rem;font-weight:700;color:{cfg["color"]};
           font-family:"JetBrains Mono",monospace;letter-spacing:.05em'>{cfg["label"]}</div>
      {f'<div style="font-size:.8rem;color:#9CA3AF;margin-top:.3rem">Rule: <code>{event.rule_triggered}</code></div>' if event and event.rule_triggered else ""}
    </div>""", unsafe_allow_html=True)

    # Detail metrics
    m1, m2 = st.columns(2)
    anomaly_score = event.anomaly_score if event else 0.0
    impact        = event.estimated_impact_pct if event else 0.0

    m1.metric("Anomaly Score (ML)", f"{anomaly_score:.3f}",
              delta="Above threshold" if anomaly_score > 0.65 else "Normal range",
              delta_color="inverse" if anomaly_score > 0.65 else "normal")
    m2.metric("Est. Neighbour Impact", f"{impact:.1f}%",
              delta="Affecting co-located volumes" if impact > 10 else "Minimal",
              delta_color="inverse" if impact > 10 else "normal")

    if event:
        st.markdown("<div class='section-header' style='margin-top:1rem'>Recommended Action</div>", unsafe_allow_html=True)
        actions = {
            "CRITICAL": "🚨 **Immediate rebalance** — move volume to less-loaded node. Trigger decision engine.",
            "HIGH":     "⚠️ **Rebalance or apply QoS** — reduce throughput allocation for this volume.",
            "MEDIUM":   "🔵 **Apply QoS throttle** — monitor for escalation.",
        }
        rec = actions.get(event.severity, "👁️ Continue monitoring.")
        st.info(rec)

# ── Threshold reference ────────────────────────────────────────────────────────
st.markdown("<br><div class='section-header'>Detection Thresholds</div>", unsafe_allow_html=True)
thresh_data = {
    "Threshold":          ["High Utilization", "Critical Utilization", "High Latency", "Critical Latency", "Throughput Saturation"],
    "Value":              ["≥ 85%", "≥ 95%", "≥ 8,000 µs", "≥ 15,000 µs", "≥ 1,100 MB/s"],
    "Severity":           ["MEDIUM", "CRITICAL", "MEDIUM", "CRITICAL", "MEDIUM"],
    "Detection Method":   ["Rule", "Rule", "Rule", "Rule", "Rule"],
}
df_thresh = pd.DataFrame(thresh_data)
st.dataframe(df_thresh, hide_index=True, use_container_width=True)
