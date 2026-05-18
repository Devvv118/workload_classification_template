"""
ui/pages/1_Classify.py  —  Interactive workload classification
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="Classify · IO Platform", page_icon="🔍", layout="wide")

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@400;500;600&display=swap');
  html,[class*="css"]{font-family:'Inter',sans-serif}
  .metric-card{background:#111827;border:1px solid #1F2937;border-radius:10px;padding:1rem 1.4rem;margin-bottom:.5rem}
  .metric-label{font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;color:#6B7280;margin-bottom:.2rem}
  .metric-value{font-size:1.7rem;font-weight:700;color:#F9FAFB;font-family:'JetBrains Mono',monospace}
  .section-header{font-size:.7rem;font-weight:600;letter-spacing:.12em;text-transform:uppercase;color:#4B5563;border-bottom:1px solid #1F2937;padding-bottom:.4rem;margin-bottom:1rem}
  .preset-btn button{background:#111827 !important;border:1px solid #1F2937 !important;color:#9CA3AF !important;font-size:.75rem !important;border-radius:6px !important;padding:.3rem .7rem !important}
  .preset-btn button:hover{border-color:#00D4FF55 !important;color:#00D4FF !important}
  div[data-testid="stSidebar"]{background:#0D1117 !important}
</style>
""", unsafe_allow_html=True)

st.markdown("## 🔍 Workload Classifier")
st.markdown("<div class='section-header'>Enter per-volume metrics to classify the workload type</div>", unsafe_allow_html=True)

# ── Presets ───────────────────────────────────────────────────────────────────
PRESETS = {
    "DB_OLTP":      dict(iops=45000, throughput_mbps=180, latency_us=420,  read_ratio=0.75, block_size_kb=4,   queue_depth=24, disk_util_pct=68),
    "VM":           dict(iops=11000, throughput_mbps=130, latency_us=1200, read_ratio=0.55, block_size_kb=32,  queue_depth=12, disk_util_pct=52),
    "Backup":       dict(iops=900,   throughput_mbps=950, latency_us=7500, read_ratio=0.05, block_size_kb=512, queue_depth=4,  disk_util_pct=88),
    "AI_Training":  dict(iops=5500,  throughput_mbps=2100,latency_us=3200, read_ratio=0.92, block_size_kb=512, queue_depth=48, disk_util_pct=91),
    "AI_Inference": dict(iops=28000, throughput_mbps=380, latency_us=650,  read_ratio=0.88, block_size_kb=8,   queue_depth=8,  disk_util_pct=61),
}

if "preset_vals" not in st.session_state:
    st.session_state.preset_vals = PRESETS["DB_OLTP"].copy()

st.markdown("**Quick presets**")
cols = st.columns(5)
for i, (name, vals) in enumerate(PRESETS.items()):
    with cols[i]:
        if st.button(name, key=f"preset_{name}"):
            st.session_state.preset_vals = vals.copy()
            st.rerun()

st.markdown("<br>", unsafe_allow_html=True)

# ── Input sliders ─────────────────────────────────────────────────────────────
pv = st.session_state.preset_vals
col_in, col_out = st.columns([1, 1], gap="large")

with col_in:
    st.markdown("<div class='section-header'>Volume Metrics</div>", unsafe_allow_html=True)
    iops           = st.slider("IOPS",               0, 70000, pv["iops"],           step=500)
    throughput_mbps= st.slider("Throughput (MB/s)",  0, 3000,  pv["throughput_mbps"],step=10)
    latency_us     = st.slider("Latency (µs)",       50,15000, pv["latency_us"],      step=50)
    read_ratio     = st.slider("Read Ratio",         0.0, 1.0, pv["read_ratio"],      step=0.01, format="%.2f")
    block_size_kb  = st.select_slider("Block Size (KB)", options=[4,8,16,32,64,128,256,512,1024], value=pv["block_size_kb"])
    queue_depth    = st.slider("Queue Depth",        1, 64,    pv["queue_depth"])
    disk_util_pct  = st.slider("Disk Utilization %", 0, 100,   pv["disk_util_pct"])

# ── Classify ──────────────────────────────────────────────────────────────────
with col_out:
    st.markdown("<div class='section-header'>Classification Result</div>", unsafe_allow_html=True)

    raw = dict(iops=iops, throughput_mbps=throughput_mbps, latency_us=latency_us,
               read_ratio=read_ratio, block_size_kb=block_size_kb,
               queue_depth=queue_depth, disk_util_pct=disk_util_pct)

    result = None
    model_path = Path("models/workload_classifier_latest.pkl")

    if model_path.exists():
        try:
            import joblib
            from feature_engineering.features import prepare_feature_vector
            bundle   = joblib.load(model_path)
            model    = bundle["model"]
            le       = bundle["label_encoder"]
            feat_names = bundle["feature_names"]
            feats    = prepare_feature_vector(raw)
            X        = np.array([[feats.get(f, 0.0) for f in feat_names]])
            proba    = model.predict_proba(X)[0]
            classes  = le.classes_
            pred_idx = int(np.argmax(proba))
            result   = {"class": classes[pred_idx], "confidence": float(proba[pred_idx]),
                        "probs": dict(zip(classes, proba.tolist()))}
        except Exception as e:
            st.error(f"Model error: {e}")
    else:
        # Demo mode: rule-based approximation
        from feature_engineering.features import prepare_feature_vector
        feats = prepare_feature_vector(raw)
        tp_per_iops = feats.get("throughput_per_iops", 0)
        if throughput_mbps > 800 and read_ratio < 0.3:
            cls, conf = "Backup", 0.91
        elif throughput_mbps > 1200 and read_ratio > 0.8:
            cls, conf = "AI_Training", 0.88
        elif iops > 25000 and latency_us < 800 and read_ratio > 0.7:
            cls, conf = "DB_OLTP", 0.87
        elif iops > 15000 and latency_us < 1200:
            cls, conf = "AI_Inference", 0.83
        else:
            cls, conf = "VM", 0.79
        classes = ["DB_OLTP","VM","Backup","AI_Training","AI_Inference"]
        remainder = (1 - conf) / (len(classes) - 1)
        probs = {c: remainder for c in classes}
        probs[cls] = conf
        result = {"class": cls, "confidence": conf, "probs": probs}
        st.info("ℹ️ Model not found — showing rule-based demo. Run **Pipeline → Train** first.")

    if result:
        CLASS_COLORS = {
            "DB_OLTP":      "#00D4FF",
            "VM":           "#10B981",
            "Backup":       "#F59E0B",
            "AI_Training":  "#8B5CF6",
            "AI_Inference": "#EC4899",
        }
        CLASS_ICONS = {
            "DB_OLTP":"🗄️","VM":"💻","Backup":"🗃️","AI_Training":"🧠","AI_Inference":"⚡"
        }
        c  = result["class"]
        co = CLASS_COLORS.get(c, "#00D4FF")
        ic = CLASS_ICONS.get(c, "📦")

        st.markdown(f"""
        <div style='background:#111827;border:2px solid {co}33;border-left:4px solid {co};
             border-radius:10px;padding:1.5rem;margin-bottom:1rem'>
          <div style='font-size:.72rem;letter-spacing:.1em;text-transform:uppercase;
               color:#6B7280;margin-bottom:.5rem'>Predicted Class</div>
          <div style='font-size:2.4rem;font-weight:700;color:{co};
               font-family:"JetBrains Mono",monospace'>{ic} {c}</div>
          <div style='font-size:.85rem;color:#9CA3AF;margin-top:.4rem'>
               Confidence: <strong style='color:{co}'>{result["confidence"]*100:.1f}%</strong></div>
        </div>""", unsafe_allow_html=True)

        # Probability bars
        st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)
        probs_sorted = sorted(result["probs"].items(), key=lambda x: -x[1])
        for cls_name, prob in probs_sorted:
            bar_color = CLASS_COLORS.get(cls_name, "#4B5563")
            pct = prob * 100
            st.markdown(f"""
            <div style='margin-bottom:.6rem'>
              <div style='display:flex;justify-content:space-between;margin-bottom:3px'>
                <span style='font-size:.8rem;color:#D1D5DB'>{CLASS_ICONS.get(cls_name,"")} {cls_name}</span>
                <span style='font-size:.8rem;font-family:"JetBrains Mono";color:{bar_color}'>{pct:.1f}%</span>
              </div>
              <div style='background:#1F2937;border-radius:4px;height:8px;overflow:hidden'>
                <div style='width:{pct}%;background:{bar_color};height:100%;
                     border-radius:4px;transition:width .3s'></div>
              </div>
            </div>""", unsafe_allow_html=True)

        # Derived features callout
        st.markdown("<br><div class='section-header'>Derived Features</div>", unsafe_allow_html=True)
        from feature_engineering.features import prepare_feature_vector, DERIVED_FEATURES
        feats = prepare_feature_vector(raw)
        d1, d2, d3 = st.columns(3)
        for col_w, feat in zip([d1,d2,d3,d1,d2,d3], DERIVED_FEATURES):
            val = feats.get(feat, 0)
            col_w.metric(feat.replace("_"," ").title(), f"{val:.2f}")
