"""
ui/Home.py  —  IO Workload Platform Dashboard
Entry point: streamlit run ui/Home.py

Run from repo root so platform imports resolve:
    cd /path/to/io-workload-platform
    streamlit run ui/Home.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timezone, timedelta
import time

st.set_page_config(
    page_title="IO Workload Platform",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Shared CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Inter:wght@400;500;600&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  code, .metric-value            { font-family: 'JetBrains Mono', monospace; }

  .metric-card {
    background: #111827;
    border: 1px solid #1F2937;
    border-radius: 10px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 0.5rem;
  }
  .metric-label {
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #6B7280;
    margin-bottom: 0.25rem;
  }
  .metric-value {
    font-size: 1.9rem;
    font-weight: 700;
    color: #F9FAFB;
    line-height: 1;
  }
  .metric-delta-good { color: #10B981; font-size: 0.8rem; }
  .metric-delta-bad  { color: #EF4444; font-size: 0.8rem; }
  .metric-delta-warn { color: #F59E0B; font-size: 0.8rem; }

  .badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    font-family: 'JetBrains Mono', monospace;
  }
  .badge-ok       { background:#052e16; color:#34D399; border:1px solid #065F46; }
  .badge-warn     { background:#451a03; color:#FCD34D; border:1px solid #78350F; }
  .badge-critical { background:#450a0a; color:#FCA5A5; border:1px solid #7F1D1D; }
  .badge-medium   { background:#1e1b4b; color:#A5B4FC; border:1px solid #3730A3; }

  .section-header {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #4B5563;
    border-bottom: 1px solid #1F2937;
    padding-bottom: 0.4rem;
    margin-bottom: 1rem;
  }
  div[data-testid="stSidebar"] { background: #0D1117 !important; }
  .stButton > button {
    background: #00D4FF22;
    border: 1px solid #00D4FF55;
    color: #00D4FF;
    border-radius: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
  }
  .stButton > button:hover { background: #00D4FF33; border-color: #00D4FF; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar nav ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚡ IO Workload Platform")
    st.markdown("<div style='color:#4B5563;font-size:0.75rem;margin-bottom:1.5rem;'>ML-Driven Storage Control Plane</div>", unsafe_allow_html=True)

    st.markdown("**Navigation**")
    st.page_link("Home.py",                   label="🏠 Overview",           )
    st.page_link("pages/1_Classify.py",        label="🔍 Classify Workload",  )
    st.page_link("pages/2_Hotspot.py",         label="🔥 Hotspot Detection",  )
    st.page_link("pages/3_Forecast.py",        label="📈 Capacity Forecast",  )
    st.page_link("pages/4_Rebalancer.py",      label="⚖️  Rebalancer",        )
    st.page_link("pages/5_Pipeline.py",        label="🚀 Run Pipeline",       )
    st.page_link("pages/6_Data_Explorer.py",   label="📊 Data Explorer",      )

    st.divider()
    st.markdown("<div class='metric-label'>System Status</div>", unsafe_allow_html=True)
    try:
        import redis as _redis
        r = _redis.Redis(host="localhost", port=6379, socket_connect_timeout=1)
        r.ping()
        st.markdown("<span class='badge badge-ok'>● Redis ONLINE</span>", unsafe_allow_html=True)
    except Exception:
        st.markdown("<span class='badge badge-warn'>● Redis OFFLINE</span>", unsafe_allow_html=True)

    from pathlib import Path
    model_exists = (Path("models") / "workload_classifier_latest.pkl").exists()
    if model_exists:
        st.markdown("<span class='badge badge-ok'>● Model LOADED</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span class='badge badge-warn'>● Model NOT TRAINED</span>", unsafe_allow_html=True)

    kafka_ok = False
    try:
        from confluent_kafka.admin import AdminClient
        a = AdminClient({"bootstrap.servers": "localhost:9092",
                         "socket.timeout.ms": 1000})
        a.list_topics(timeout=1)
        kafka_ok = True
    except Exception:
        pass
    if kafka_ok:
        st.markdown("<span class='badge badge-ok'>● Kafka ONLINE</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span class='badge badge-warn'>● Kafka OFFLINE</span>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)


# ── Page body ──────────────────────────────────────────────────────────────────
st.markdown("## Overview")
st.markdown("<div class='section-header'>Live cluster snapshot · refreshes every 5s</div>", unsafe_allow_html=True)

# Simulate / load cluster snapshot
def generate_cluster_snapshot():
    """Generate a synthetic cluster snapshot for demo purposes."""
    np.random.seed(int(time.time()) // 5)   # changes every 5s
    nodes = []
    workload_classes = ["DB_OLTP", "VM", "Backup", "AI_Training", "AI_Inference"]
    for i in range(6):
        tier = ["NVMe-LL", "NVMe-HT", "SAS"][i % 3]
        util = np.random.uniform(30, 95)
        nodes.append({
            "node": f"node-{i+1:02d}",
            "tier": tier,
            "util_pct": round(util, 1),
            "iops": int(np.random.uniform(5000, 55000)),
            "throughput_mbps": round(np.random.uniform(50, 1200), 1),
            "latency_us": round(np.random.uniform(300, 9000), 0),
            "dominant_workload": np.random.choice(workload_classes),
            "volumes": np.random.randint(3, 20),
        })
    return pd.DataFrame(nodes)

df_nodes = generate_cluster_snapshot()
n_hotspots = int((df_nodes["util_pct"] > 85).sum())
avg_util    = df_nodes["util_pct"].mean()
max_latency = df_nodes["latency_us"].max()
total_iops  = df_nodes["iops"].sum()

# ── KPI row ────────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)

def kpi(col, label, value, delta=None, delta_type="good"):
    delta_html = ""
    if delta:
        cls = f"metric-delta-{delta_type}"
        delta_html = f"<div class='{cls}'>{delta}</div>"
    col.markdown(f"""
    <div class='metric-card'>
      <div class='metric-label'>{label}</div>
      <div class='metric-value'>{value}</div>
      {delta_html}
    </div>""", unsafe_allow_html=True)

kpi(k1, "Active Nodes",   f"{len(df_nodes)}")
kpi(k2, "Avg Utilization", f"{avg_util:.1f}%",
    delta="▲ 2.1% vs 1h ago" if avg_util > 70 else "▼ stable",
    delta_type="bad" if avg_util > 80 else "good")
kpi(k3, "Active Hotspots", str(n_hotspots),
    delta="Critical" if n_hotspots > 1 else "None critical",
    delta_type="bad" if n_hotspots > 1 else "good")
kpi(k4, "Cluster IOPS",   f"{total_iops/1000:.0f}k",
    delta="↑ throughput healthy", delta_type="good")

st.markdown("<br>", unsafe_allow_html=True)

# ── Node utilization bar chart ─────────────────────────────────────────────────
col_left, col_right = st.columns([3, 2])

with col_left:
    st.markdown("<div class='section-header'>Node Utilization</div>", unsafe_allow_html=True)
    colors = ["#EF4444" if u > 85 else "#F59E0B" if u > 70 else "#10B981"
              for u in df_nodes["util_pct"]]
    fig = go.Figure(go.Bar(
        x=df_nodes["node"],
        y=df_nodes["util_pct"],
        marker_color=colors,
        text=[f"{u:.0f}%" for u in df_nodes["util_pct"]],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Util: %{y:.1f}%<extra></extra>",
    ))
    fig.add_hline(y=85, line_dash="dash", line_color="rgba(239,68,68,0.33)",
                  annotation_text="Critical threshold (85%)")
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#9CA3AF", height=280,
        yaxis=dict(range=[0, 105], gridcolor="#1F2937", ticksuffix="%"),
        xaxis=dict(gridcolor="#1F2937"),
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.markdown("<div class='section-header'>Workload Mix</div>", unsafe_allow_html=True)
    wl_counts = df_nodes["dominant_workload"].value_counts()
    colors_pie = ["#00D4FF", "#10B981", "#F59E0B", "#8B5CF6", "#EF4444"]
    fig2 = go.Figure(go.Pie(
        labels=wl_counts.index,
        values=wl_counts.values,
        hole=0.55,
        marker_colors=colors_pie[:len(wl_counts)],
        textinfo="label+percent",
        textfont_size=11,
    ))
    fig2.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#9CA3AF", height=280,
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
    )
    st.plotly_chart(fig2, use_container_width=True)

# ── Node table ────────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Node Detail</div>", unsafe_allow_html=True)

def badge_util(u):
    if u > 85: return f"<span class='badge badge-critical'>{u:.0f}%</span>"
    if u > 70: return f"<span class='badge badge-warn'>{u:.0f}%</span>"
    return f"<span class='badge badge-ok'>{u:.0f}%</span>"

def badge_wl(w):
    colors = {"DB_OLTP":"badge-ok","VM":"badge-medium","Backup":"badge-warn",
               "AI_Training":"badge-critical","AI_Inference":"badge-ok"}
    cls = colors.get(w, "badge-medium")
    return f"<span class='badge {cls}'>{w}</span>"

rows = ""
for _, r in df_nodes.iterrows():
    rows += f"""<tr>
      <td style='padding:8px 12px;font-family:monospace;color:#E2E8F0'>{r['node']}</td>
      <td style='padding:8px 12px;color:#9CA3AF'>{r['tier']}</td>
      <td style='padding:8px 12px'>{badge_util(r['util_pct'])}</td>
      <td style='padding:8px 12px;font-family:monospace;color:#E2E8F0'>{r['iops']:,}</td>
      <td style='padding:8px 12px;font-family:monospace;color:#E2E8F0'>{r['throughput_mbps']:.0f} MB/s</td>
      <td style='padding:8px 12px;font-family:monospace;color:#E2E8F0'>{r['latency_us']:.0f} µs</td>
      <td style='padding:8px 12px'>{badge_wl(r['dominant_workload'])}</td>
      <td style='padding:8px 12px;color:#6B7280;text-align:center'>{r['volumes']}</td>
    </tr>"""

st.markdown(f"""
<table style='width:100%;border-collapse:collapse;background:#111827;border-radius:10px;overflow:hidden;border:1px solid #1F2937'>
  <thead>
    <tr style='border-bottom:1px solid #1F2937'>
      <th style='padding:10px 12px;text-align:left;font-size:0.7rem;letter-spacing:0.1em;text-transform:uppercase;color:#4B5563'>Node</th>
      <th style='padding:10px 12px;text-align:left;font-size:0.7rem;letter-spacing:0.1em;text-transform:uppercase;color:#4B5563'>Tier</th>
      <th style='padding:10px 12px;text-align:left;font-size:0.7rem;letter-spacing:0.1em;text-transform:uppercase;color:#4B5563'>Utilization</th>
      <th style='padding:10px 12px;text-align:left;font-size:0.7rem;letter-spacing:0.1em;text-transform:uppercase;color:#4B5563'>IOPS</th>
      <th style='padding:10px 12px;text-align:left;font-size:0.7rem;letter-spacing:0.1em;text-transform:uppercase;color:#4B5563'>Throughput</th>
      <th style='padding:10px 12px;text-align:left;font-size:0.7rem;letter-spacing:0.1em;text-transform:uppercase;color:#4B5563'>Latency</th>
      <th style='padding:10px 12px;text-align:left;font-size:0.7rem;letter-spacing:0.1em;text-transform:uppercase;color:#4B5563'>Workload</th>
      <th style='padding:10px 12px;text-align:center;font-size:0.7rem;letter-spacing:0.1em;text-transform:uppercase;color:#4B5563'>Volumes</th>
    </tr>
  </thead>
  <tbody>{rows}</tbody>
</table>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
if st.button("🔄 Refresh"):
    st.rerun()
st.caption(f"Last updated: {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')} · Auto-refreshes on button click")
