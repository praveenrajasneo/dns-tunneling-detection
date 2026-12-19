"""
DNS Tunneling Detection Dashboard — Streamlit UI
Run: streamlit run dashboard.py
"""

import os
import sys
import time
import json
import logging
import tempfile
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from pipeline import DetectionPipeline, DNSRecord
from classifiers import load_meta, models_exist

logging.basicConfig(level=logging.WARNING)

# ─── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="DNS Tunnel Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
  .high-risk  { background:#ff4b4b22; border-left:4px solid #ff4b4b; padding:6px 12px; border-radius:4px; }
  .med-risk   { background:#ffa50022; border-left:4px solid #ffa500; padding:6px 12px; border-radius:4px; }
  .low-risk   { background:#00c85222; border-left:4px solid #00c852; padding:6px 12px; border-radius:4px; }
  .benign     { background:#0088ff22; border-left:4px solid #0088ff; padding:6px 12px; border-radius:4px; }
  .metric-box { background:#1e2130; border-radius:8px; padding:16px; text-align:center; }
  .metric-num { font-size:2.5rem; font-weight:700; margin:0; }
  .metric-lbl { font-size:0.85rem; color:#aaa; margin:0; }
</style>
""", unsafe_allow_html=True)

# ─── Load pipeline (cached) ────────────────────────────────────
@st.cache_resource(show_spinner="Loading detection models…")
def get_pipeline(fusion_threshold: float = 0.75, use_lstm: bool = True):
    return DetectionPipeline(fusion_threshold=fusion_threshold, use_lstm=use_lstm)

# ─── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuration")

    fusion_thr = st.slider("Fusion threshold", 0.40, 0.95, 0.75, 0.05,
                           help="Probability score above which a query is HIGH RISK")
    use_lstm   = st.checkbox("Use LSTM classifier", value=True)
    st.divider()

    if not models_exist():
        st.error("⚠️ No trained models found.\nRun `python train.py` first.")
    else:
        meta = load_meta()
        st.success("✅ Models loaded")
        if meta:
            st.caption(f"Trained on: **{meta.get('dataset', 'unknown')}**")
            st.caption(f"Train samples: **{meta.get('n_train', '?')}**")
            if meta.get("rf_metrics"):
                m = meta["rf_metrics"]
                st.metric("RF Accuracy", f"{m.get('accuracy', 0)*100:.1f}%")
                st.metric("RF FPR", f"{m.get('fpr', 0)*100:.2f}%")

    st.divider()
    st.caption("DNS Tunneling Detector v1.0")
    st.caption("Synthetic experiment | RF + LSTM")

# ─── Main area ─────────────────────────────────────────────────
st.title("🔍 DNS Tunneling Detection Dashboard")

pipeline = get_pipeline(fusion_thr, use_lstm)

tabs = st.tabs(["🔬 Single Query", "📁 Batch Analysis", "📊 Results", "ℹ️ About", "Synthetic experiment", "Captured-data experiment"])

with tabs[5]:
    st.subheader("Captured-data feature benchmark")
    baseline_search = os.path.join(os.path.dirname(__file__), "output", "baseline_improvements", "pooled_results.csv")
    if os.path.isfile(baseline_search):
        with st.expander("Exploratory entropy, rule and Isolation Forest variants"):
            st.dataframe(pd.read_csv(baseline_search), use_container_width=True)
            st.caption("Single-row and 20-row contextual variants are different methods. Archive-category labels, repeated feature patterns and reuse of observed capture folds limit conclusions. These are benign-category FPR readings, not CDN FPR.")
    search_path = os.path.join(os.path.dirname(__file__), "output", "context_search", "pooled_results.csv")
    if os.path.isfile(search_path):
        with st.expander("Further context-model search: no primary fusion improvement"):
            st.dataframe(pd.read_csv(search_path), use_container_width=True)
            st.caption("Exploratory reuse of the same observed capture folds. Candidate models, weights and cutoffs selected using validation captures only. The original fixed fusion retains lower FPR at equal accuracy.")
    calibrated_path = os.path.join(os.path.dirname(__file__), "output", "calibrated_validation", "pooled_results.csv")
    if os.path.isfile(calibrated_path):
        with st.expander("Exploratory calibration and matched-context comparison"):
            st.dataframe(pd.read_csv(calibrated_path), use_container_width=True)
            st.caption("Thresholds selected on validation captures only. This extension reuses the observed subset and is not a fresh independent test. Context RF sees summaries of the same 20 rows as LSTM.")
            st.caption("Calibrated fusion: 99.82% accuracy / 0.20% benign-category FPR; fixed fusion: 99.80% / 0.17%. The accuracy change is one decision among 6,000.")
    validation_dir = os.path.join(os.path.dirname(__file__), "output", "real_validation")
    validation_metrics = os.path.join(validation_dir, "pooled_results.csv")
    if os.path.isfile(validation_metrics):
        st.markdown("**Five capture-held-out folds: 6,000 out-of-fold window endpoints**")
        validation_results = pd.read_csv(validation_metrics)
        st.dataframe(validation_results, use_container_width=True)
        st.caption("Same 120,000-row captured-data subset; 12 native numeric features. Labels are assigned from archive categories, not independently verified packet truth.")
        fusion = validation_results[validation_results.method.eq('RF+LSTM fusion')]
        if not fusion.empty:
            row = fusion.iloc[0]
            st.caption(f"Fusion produced {int(row.fp)} false positives and {int(row.fn)} false negatives. "
                       f"FPR uses {int(row.tn + row.fp):,} benign-category windows. "
                       "Repeated feature patterns limit generalization.")
        st.download_button("Download five-fold validation results", validation_results.to_csv(index=False),
                           file_name="five_fold_captured_data_results.csv", mime="text/csv")
        validation_chart = os.path.join(validation_dir, "validation_results.png")
        if os.path.isfile(validation_chart):
            st.image(validation_chart)
        st.divider()
        st.markdown("**Earlier single-split benchmark**")
    real_dir = os.path.join(os.path.dirname(__file__), "output", "real_experiment")
    real_metrics = os.path.join(real_dir, "common_endpoint_results.csv")
    if os.path.isfile(real_metrics):
        with open(os.path.join(real_dir, "manifest.json"), encoding="utf-8") as stream:
            real_meta = json.load(stream)
        st.caption(real_meta["dataset"])
        st.caption(f"120,000 selected rows | 86,400 fitting / 9,600 validation / 24,000 test rows | {real_meta['n_test_endpoints']:,} test windows")
        real_results = pd.read_csv(real_metrics)
        st.dataframe(real_results, use_container_width=True)
        st.warning("Preliminary archive-category classification using 12 supplied features. These CSVs cannot reproduce the paper's full seven-feature pipeline; labels are inferred from archive categories.")
        st.caption(f"Repeated fitting/test feature patterns: {real_meta['fit_vs_test_shared_feature_rows']:,} of 24,000 test rows. Independent CDN FPR is unmeasured.")
        st.download_button("Download captured-data results", real_results.to_csv(index=False),
                           file_name="captured_data_results.csv", mime="text/csv")
        real_chart = os.path.join(real_dir, "real_results.png")
        if os.path.isfile(real_chart):
            st.image(real_chart)
        st.caption("Experiment models are separate from deployed models used in Single Query and Batch Analysis.")
    else:
        st.info("No completed captured-data benchmark is available.")

with tabs[4]:
    st.subheader("Measured synthetic experiment")
    experiment_dir = os.path.join(os.path.dirname(__file__), "output", "paper_experiment")
    manifest_path = os.path.join(experiment_dir, "manifest.json")
    metrics_path = os.path.join(experiment_dir, "measured_results.csv")
    if os.path.isfile(manifest_path) and os.path.isfile(metrics_path):
        with open(manifest_path, encoding="utf-8") as stream:
            experiment = json.load(stream)
        st.caption(f"Source: {experiment['source']} | {experiment['n_total']:,} queries | "
                   f"{experiment['n_train']:,} train / {experiment['n_test']:,} test")
        measured = pd.read_csv(metrics_path)
        st.dataframe(measured, use_container_width=True)
        st.download_button("Download measured results", measured.to_csv(index=False),
                           file_name="synthetic_measured_results.csv", mime="text/csv")
        st.info("Generated query windows have no real source sessions. These scores do not establish performance on CIC-Bell-DNS-2021 or real low-rate attacks.")
        st.caption("Single-query and batch tabs use the deployed models listed in the sidebar; experiment models are saved separately.")
    else:
        st.info("Run python paper_experiment.py --synthetic to generate measured results.")

# ═══════════════════════════════════════════════════════════════
# Tab 1 — Single Query
# ═══════════════════════════════════════════════════════════════
with tabs[0]:
    st.subheader("Analyse a Single DNS Query")

    col1, col2 = st.columns([3, 1])
    with col1:
        domain_input = st.text_input(
            "DNS Query (FQDN)",
            placeholder="e.g. aHR0cHM6Ly9leGFtcGxlLmNvbQ.evil.com",
        )
    with col2:
        src_ip = st.text_input("Source IP", value="192.168.1.100")

    col3, col4 = st.columns(2)
    with col3:
        resp_len = st.number_input("Response length (bytes)", 0, 65535, 0)

    if st.button("🚀 Analyse", type="primary", disabled=not domain_input):
        record = DNSRecord(
            domain=domain_input.strip(),
            src_ip=src_ip,
            response_len=int(resp_len),
        )
        with st.spinner("Analysing…"):
            result = pipeline.process_query(record)

        # Risk badge
        label = result.label
        if label == "HIGH RISK":
            st.markdown(f'<div class="high-risk"><b>🚨 {label}</b> — Confidence: {result.fused_score:.4f}</div>', unsafe_allow_html=True)
        elif label == "MEDIUM RISK":
            st.markdown(f'<div class="med-risk"><b>⚠️ {label}</b> — Confidence: {result.fused_score:.4f}</div>', unsafe_allow_html=True)
        elif label == "BENIGN":
            st.markdown(f'<div class="benign"><b>✅ {label}</b> — Domain is whitelisted</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="low-risk"><b>✔️ {label}</b> — Confidence: {result.fused_score:.4f}</div>', unsafe_allow_html=True)

        st.markdown(f"*Processing time: {result.processing_ms:.2f} ms*")

        # Features
        if not result.whitelisted and result.features:
            st.subheader("Feature Values")
            feats = result.features
            feat_col1, feat_col2 = st.columns(2)
            items = list(feats.items())
            mid = len(items) // 2
            with feat_col1:
                for k, v in items[:mid]:
                    st.metric(k.replace("_", " ").title(), v)
            with feat_col2:
                for k, v in items[mid:]:
                    st.metric(k.replace("_", " ").title(), v)

        # Rule reasons
        if result.rule_reasons:
            st.subheader(f"Triggered Rules ({result.rule_score}/7)")
            for reason in result.rule_reasons:
                st.warning(f"• {reason}")
        elif not result.whitelisted:
            st.info("No rules triggered (score 0/7)")

        # Probability breakdown
        if not result.whitelisted and result.p_rf > 0:
            st.subheader("Classifier Probabilities")
            pcol1, pcol2, pcol3 = st.columns(3)
            with pcol1:
                st.metric("Random Forest P(tunnel)", f"{result.p_rf:.4f}")
            with pcol2:
                st.metric("LSTM P(tunnel)", f"{result.p_lstm:.4f}")
            with pcol3:
                st.metric("Fused Score", f"{result.fused_score:.4f}")

# ═══════════════════════════════════════════════════════════════
# Tab 2 — Batch Analysis
# ═══════════════════════════════════════════════════════════════
with tabs[1]:
    st.subheader("Batch Analysis")
    mode = st.radio("Input type", ["CSV file", "PCAP file", "Paste domains"])

    results = []

    if mode == "CSV file":
        uploaded = st.file_uploader(
            "Upload CSV (must have a 'domain' column)", type=["csv"])
        if uploaded and st.button("▶ Run Detection", type="primary"):
            with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name
            with st.spinner(f"Processing {uploaded.name}…"):
                results = pipeline.process_csv(tmp_path)
            os.unlink(tmp_path)
            st.session_state["batch_results"] = results

    elif mode == "PCAP file":
        uploaded = st.file_uploader("Upload PCAP file", type=["pcap", "pcapng"])
        if uploaded and st.button("▶ Run Detection", type="primary"):
            with tempfile.NamedTemporaryFile(suffix=".pcap", delete=False) as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name
            with st.spinner(f"Processing {uploaded.name}…"):
                try:
                    results = pipeline.process_pcap(tmp_path)
                except RuntimeError as e:
                    st.error(str(e))
            os.unlink(tmp_path)
            st.session_state["batch_results"] = results

    else:  # Paste domains
        pasted = st.text_area("Paste domains (one per line)")
        if pasted and st.button("▶ Run Detection", type="primary"):
            domains = [d.strip() for d in pasted.strip().split("\n") if d.strip()]
            progress = st.progress(0)
            for i, domain in enumerate(domains):
                record = DNSRecord(domain=domain)
                results.append(pipeline.process_query(record))
                progress.progress((i + 1) / len(domains))
            progress.empty()
            st.session_state["batch_results"] = results

    # Show quick stats
    batch_res = st.session_state.get("batch_results", [])
    if batch_res:
        total = len(batch_res)
        high  = sum(1 for r in batch_res if r.label == "HIGH RISK")
        med   = sum(1 for r in batch_res if r.label == "MEDIUM RISK")
        low   = sum(1 for r in batch_res if r.label == "LOW RISK")
        benign= sum(1 for r in batch_res if r.label == "BENIGN")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total", total)
        c2.metric("🚨 HIGH", high, delta=f"{high/total*100:.1f}%", delta_color="inverse")
        c3.metric("⚠️ MEDIUM", med)
        c4.metric("✔️ LOW", low)
        c5.metric("✅ BENIGN", benign)

        if high > 0:
            st.error(f"⚠️ {high} HIGH RISK queries detected!")
        elif med > 0:
            st.warning(f"{med} MEDIUM RISK queries detected.")
        else:
            st.success("No high-risk tunneling detected.")

        st.info("Go to the **Results** tab to see full details and export.")

# ═══════════════════════════════════════════════════════════════
# Tab 3 — Results
# ═══════════════════════════════════════════════════════════════
with tabs[2]:
    batch_res = st.session_state.get("batch_results", [])

    if not batch_res:
        st.info("Run a batch analysis first (Batch Analysis tab).")
    else:
        df = pipeline.results_to_dataframe(batch_res)

        # Filter controls
        fcol1, fcol2 = st.columns(2)
        with fcol1:
            label_filter = st.multiselect(
                "Filter by risk level",
                options=["HIGH RISK", "MEDIUM RISK", "LOW RISK", "BENIGN"],
                default=["HIGH RISK", "MEDIUM RISK"],
            )
        with fcol2:
            min_score = st.slider("Min fused score", 0.0, 1.0, 0.0, 0.05)

        filtered = df[
            (df["label"].isin(label_filter)) &
            (df["fused_score"] >= min_score)
        ]

        st.dataframe(
            filtered.sort_values("fused_score", ascending=False),
            use_container_width=True,
            height=400,
        )
        st.caption(f"Showing {len(filtered)} / {len(df)} queries")

        # Charts
        if len(df) > 0:
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                st.subheader("Risk Distribution")
                label_counts = df["label"].value_counts()
                st.bar_chart(label_counts)

            with chart_col2:
                st.subheader("Fused Score Distribution")
                hist_data = df[df["label"] != "BENIGN"]["fused_score"]
                if len(hist_data) > 0:
                    st.bar_chart(hist_data.value_counts(bins=20, sort=False))

        # Export
        st.subheader("Export")
        ecol1, ecol2 = st.columns(2)
        with ecol1:
            csv_bytes = filtered.to_csv(index=False).encode()
            st.download_button(
                "📥 Download CSV",
                data=csv_bytes,
                file_name=f"dns_detections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )
        with ecol2:
            json_bytes = filtered.to_json(orient="records", indent=2).encode()
            st.download_button(
                "📥 Download JSON",
                data=json_bytes,
                file_name=f"dns_detections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
            )

# ═══════════════════════════════════════════════════════════════
# Tab 4 — About
# ═══════════════════════════════════════════════════════════════
with tabs[3]:
    st.subheader("About This System")
    st.markdown("""
**DNS Tunneling Detection System** — Enhanced Statistical and ML-Based Traffic Feature Analysis

### Detection Pipeline
1. **CDN-Aware Whitelist Filtering** — Eliminates false positives from Akamai, Cloudflare, AWS CloudFront, and 50+ CDN providers
2. **7-Feature Extraction** — Query length, Shannon entropy, subdomain depth, N-gram deviation, digit ratio, temporal behavior, response-size ratio
3. **Rule-Based Pre-Screening** — Multi-threshold scoring (escalates queries with ≥2 triggered conditions)
4. **Dual ML Classification** — Random Forest (150 trees) + LSTM (2-layer, 64 units, 20-query window)
5. **Weighted Decision Fusion** — 0.6×RF + 0.4×LSTM with configurable threshold

### Features
| ID | Feature | Normal Range | Tunneling Range |
|----|---------|-------------|----------------|
| f1 | Query Length | 15–30 chars | >50 chars |
| f2 | Shannon Entropy | 2.0–3.5 bits | >4.5 bits |
| f3 | Subdomain Depth | 2–4 labels | >5 labels |
| f4 | N-gram Deviation | <5 (χ²) | >15 (χ²) |
| f5 | Digit Ratio | <15% | >40% |
| f6 | Temporal Score | Low | Elevated |
| f7 | Response Size Ratio | 1–4× | >8× |

### Detected Tools
- **iodine** — IPv4-over-DNS tunneling
- **DNScat2** — stealth mode (1-2 qpm)  
- **dns2tcp** — multi-label base64 encoding
- **Generic** — high-entropy encoded payloads

### References
- Bilge et al. (2011) — EXPOSURE passive DNS analysis
- Aiello et al. (2015) — payload length + frequency analysis
- Sheridan & Bhatt (2015) — Shannon entropy detection
- Buczak & Guven (2016) — RF for IDS
- Nadler et al. (2019) — low-rate exfiltration detection
    """)
