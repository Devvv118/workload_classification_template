"""
ui/pages/5_Pipeline.py  —  Run pipeline steps from the UI
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
import subprocess
import time
from pathlib import Path

st.set_page_config(page_title="Pipeline · IO Platform", page_icon="🚀", layout="wide")
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@400;500&display=swap');
  html,[class*="css"]{font-family:'Inter',sans-serif}
  .section-header{font-size:.7rem;font-weight:600;letter-spacing:.12em;text-transform:uppercase;color:#4B5563;border-bottom:1px solid #1F2937;padding-bottom:.4rem;margin-bottom:1rem}
  .step-card{background:#111827;border:1px solid #1F2937;border-radius:10px;padding:1.2rem 1.4rem;margin-bottom:.8rem}
  .step-title{font-size:1rem;font-weight:600;color:#F9FAFB;margin-bottom:.3rem}
  .step-desc{font-size:.82rem;color:#6B7280}
  div[data-testid="stSidebar"]{background:#0D1117 !important}
  .stTextArea textarea{font-family:'JetBrains Mono',monospace !important;font-size:.78rem !important;background:#0D1117 !important;color:#10B981 !important}
</style>
""", unsafe_allow_html=True)

st.markdown("## 🚀 Pipeline Runner")
st.markdown("<div class='section-header'>Run training, evaluation, and backfill steps</div>", unsafe_allow_html=True)

DATA_PATH   = "data/sample/io_workload_data_sample.csv"
MODEL_DIR   = "models"
OFFLINE_DIR = "data/offline_store"

# ── Status cards ──────────────────────────────────────────────────────────────
c1, c2, c3 = st.columns(3)

def status_badge(exists: bool, label_ok: str, label_no: str):
    if exists:
        return f"<span style='color:#10B981;font-size:.8rem'>✅ {label_ok}</span>"
    return f"<span style='color:#F59E0B;font-size:.8rem'>⚠️ {label_no}</span>"

data_ok    = Path(DATA_PATH).exists()
model_ok   = (Path(MODEL_DIR) / "workload_classifier_latest.pkl").exists()
offline_ok = any(Path(OFFLINE_DIR).rglob("*.parquet")) if Path(OFFLINE_DIR).exists() else False

c1.markdown(f"""<div class='step-card'>
  <div class='step-title'>Sample Data</div>
  {status_badge(data_ok, "Found", "Missing")}
  <div class='step-desc' style='margin-top:.3rem'>{DATA_PATH}</div>
</div>""", unsafe_allow_html=True)

c2.markdown(f"""<div class='step-card'>
  <div class='step-title'>Trained Model</div>
  {status_badge(model_ok, "Classifier ready", "Not trained yet")}
  <div class='step-desc' style='margin-top:.3rem'>{MODEL_DIR}/workload_classifier_latest.pkl</div>
</div>""", unsafe_allow_html=True)

c3.markdown(f"""<div class='step-card'>
  <div class='step-title'>Offline Feature Store</div>
  {status_badge(offline_ok, "Has data", "Empty")}
  <div class='step-desc' style='margin-top:.3rem'>{OFFLINE_DIR}/features/</div>
</div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Helper to run a command and stream output ──────────────────────────────────
def run_cmd(cmd: list[str], log_area) -> bool:
    log_area.code("$ " + " ".join(cmd), language="bash")
    buf = ""
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        output_box = log_area.empty()
        for line in proc.stdout:
            buf += line
            output_box.code(buf[-4000:], language="bash")   # show last 4k chars
        proc.wait()
        return proc.returncode == 0
    except FileNotFoundError as e:
        log_area.error(f"Command not found: {e}")
        return False

# ── Step 1: Backfill ───────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Step 1 · Feature Engineering Backfill</div>", unsafe_allow_html=True)
st.markdown("""
Reads the sample CSV, computes derived + rolling features, and writes partitioned
Parquet files to the offline feature store.
""")
if st.button("▶ Run Backfill", key="btn_backfill"):
    with st.spinner("Running backfill…"):
        log = st.empty()
        ok = run_cmd([
            sys.executable, "-m", "feature_engineering.batch.backfill",
            "--input", DATA_PATH,
            "--output", OFFLINE_DIR,
            "--log-level", "INFO",
        ], log)
    if ok:
        st.success("✅ Backfill complete — offline store updated.")
    else:
        st.error("❌ Backfill failed. Check logs above.")

st.divider()

# ── Step 2: Train ──────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Step 2 · Train Workload Classifier</div>", unsafe_allow_html=True)
st.markdown("Trains an XGBoost classifier on the sample data and exports to ONNX + sklearn pkl.")

t_col1, t_col2 = st.columns(2)
tune_hp   = t_col1.checkbox("Enable hyperparameter tuning", value=False,
                             help="Adds Optuna search (~50 trials). Slower but better.")
mlflow_uri = t_col2.text_input("MLflow URI", value="http://localhost:5000")

if st.button("▶ Train Classifier", key="btn_train"):
    if not data_ok:
        st.error(f"Sample data not found at {DATA_PATH}")
    else:
        with st.spinner("Training… (may take 30-90s)"):
            log = st.empty()
            env = os.environ.copy()
            env["MLFLOW_TRACKING_URI"] = mlflow_uri
            # Patch tuning flag via a temp config
            import yaml, tempfile, shutil
            with open("config/ml/classification.yaml") as f:
                cfg = yaml.safe_load(f)
            cfg["tuning"]["enabled"] = tune_hp
            tmp_cfg = tempfile.NamedTemporaryFile(suffix=".yaml", delete=False, mode="w")
            yaml.dump(cfg, tmp_cfg)
            tmp_cfg.close()

            ok = run_cmd([
                sys.executable, "-m", "ml.classification.train",
                "--config", tmp_cfg.name,
                "--data",   DATA_PATH,
                "--output-dir", MODEL_DIR,
                "--mlflow-uri", mlflow_uri,
            ], log)
            Path(tmp_cfg.name).unlink(missing_ok=True)

        if ok:
            st.success("✅ Model trained and saved to models/")
            st.rerun()
        else:
            st.error("❌ Training failed. Check logs above.")

st.divider()

# ── Step 3: Evaluate ───────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Step 3 · Evaluate Classifier</div>", unsafe_allow_html=True)
st.markdown("Runs the evaluation script, computes per-class metrics, SHAP importance, and outputs a JSON report.")

if st.button("▶ Evaluate Model", key="btn_eval"):
    if not model_ok:
        st.error("No trained model found. Run Step 2 first.")
    else:
        with st.spinner("Evaluating…"):
            log = st.empty()
            ok = run_cmd([
                sys.executable, "-m", "ml.classification.evaluate",
                "--model",  f"{MODEL_DIR}/workload_classifier_latest.pkl",
                "--data",   DATA_PATH,
                "--output", "reports/eval_latest.json",
            ], log)
        if ok:
            st.success("✅ Evaluation complete.")
            # Display report summary
            import json
            rpath = Path("reports/eval_latest.json")
            if rpath.exists():
                report = json.loads(rpath.read_text())
                m = report.get("metrics", {})
                rm1, rm2, rm3 = st.columns(3)
                rm1.metric("F1 (macro)",         f"{m.get('f1_macro',0)*100:.2f}%")
                rm2.metric("Precision (macro)",   f"{m.get('precision_macro',0)*100:.2f}%")
                rm3.metric("Recall (macro)",      f"{m.get('recall_macro',0)*100:.2f}%")
                gate = report.get("gate_passed", False)
                if gate:
                    st.success("🎯 Success criteria met (≥ 95% precision/recall/F1)")
                else:
                    st.warning("⚠️ Model below success criteria threshold")
        else:
            st.error("❌ Evaluation failed.")

st.divider()

# ── Step 4: Train hotspot detector ────────────────────────────────────────────
st.markdown("<div class='section-header'>Step 4 · Train Hotspot Detector (Isolation Forest)</div>", unsafe_allow_html=True)
st.markdown("Fits the unsupervised anomaly detector on the full sample dataset.")

contamination = st.slider("Contamination (expected anomaly fraction)", 0.01, 0.20, 0.05, step=0.01)

if st.button("▶ Train Hotspot Detector", key="btn_hotspot"):
    if not data_ok:
        st.error(f"Sample data not found at {DATA_PATH}")
    else:
        with st.spinner("Training Isolation Forest…"):
            try:
                import pandas as pd
                from feature_engineering.features import compute_derived_features
                from ml.hotspot_detection.detector import IsolationForestDetector

                df = pd.read_csv(DATA_PATH)
                df = compute_derived_features(df)

                iso = IsolationForestDetector(contamination=contamination)
                iso.fit(df)

                Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
                iso.save(f"{MODEL_DIR}/hotspot_detector_latest.pkl")
                st.success(f"✅ Hotspot detector saved to {MODEL_DIR}/hotspot_detector_latest.pkl")
            except Exception as e:
                st.error(f"❌ Failed: {e}")

st.divider()

# ── Step 5: Full offline run ───────────────────────────────────────────────────
st.markdown("<div class='section-header'>All Steps · Run Full Offline Pipeline</div>", unsafe_allow_html=True)
st.markdown("Runs backfill → train → evaluate → hotspot → forecast → decision engine demo in sequence.")

if st.button("🚀 Run Full Pipeline", key="btn_full", type="primary"):
    with st.spinner("Running full pipeline…"):
        log = st.empty()
        ok = run_cmd([
            sys.executable, "scripts/run_pipeline.py",
            "--mode", "offline",
            "--data", DATA_PATH,
            "--mlflow-uri", mlflow_uri,
        ], log)
    if ok:
        st.success("✅ Full pipeline complete!")
        st.rerun()
    else:
        st.error("❌ Pipeline failed. Check logs.")
