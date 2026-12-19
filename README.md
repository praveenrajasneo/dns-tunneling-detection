# DNS Tunneling Detection System

## Windows application — DNS Tunnel Observatory

The project implements the offline benchmark and packet-level prototype described
in **Capture-Held-Out Evaluation of Random Forest and LSTM Models for DNS
Tunneling Detection**. The benchmark uses CIC-Bell-DNS-EXF-2021 stateless CSVs.
The Windows application uses seven engineered features for DNS queries.

### Desktop installer

Run this in PowerShell to download and run the Windows installer from GitHub.

```powershell
irm https://raw.githubusercontent.com/praveenrajasneo/dns-tunneling-detection/main/install-desktop.ps1 | iex
```

Build `dist/DNS-Tunnel-Observatory-Setup.exe` with `.\build_windows.ps1`. The
installer uses Python 3.10–3.12 from PATH and installs dependencies into the app's
private virtual environment. It creates a **DNS Tunnel Observatory** shortcut
in the Windows Start menu. Use `-IncludeLocalModels` when building a private
installer containing the trained models from this workspace.

The desktop launcher opens **Live monitor**. Select an adapter or keep **System default**,
and press **Start monitoring**. Use **Stop monitoring** when finished. **Exit app**
in the Windows notification area closes the dashboard server and ends capture.
Npcap and adapter capture permission are required on Windows.

```powershell
# 01 Install dependencies into .venv and open the dashboard
.\setup.ps1
# 02 Train using labeled seven-feature data (see Setup in the dashboard)
.\.venv\Scripts\python.exe train.py --dataset data\training.csv
# 03 Open the application again
.\launch.ps1
# 04 Optional passive capture, while the dashboard is open
.\.venv\Scripts\python.exe app.py monitor
```

Use Python 3.10–3.12. Npcap and capture permissions are needed for Windows live
capture. Normal dashboard analysis does not require administrator access.
`setup.ps1 -RFOnly` installs an explicitly reduced mode without TensorFlow.
Training without `--dataset` creates a synthetic demonstration, not CIC evidence.
The source distribution contains no trained models; setup opens the app with
clear readiness information and training commands.

Start in **Analyze traffic** to check a single domain, paste a list, or upload a
CSV or packet capture. **Findings** lets you search and export results, **Live monitor**
starts and stops passive monitoring, and **Setup** shows model status and training commands.
The primary benchmark is available in **Research**. The detailed research dashboard
is also available with `streamlit run research_dashboard.py`.
The current application entry points are at the repository root. The original
prototype is retained under `src/`.

### GitHub distribution

```powershell
# Prepare a local source ZIP (does not publish)
python build_release.py
# With a working GitHub login, publish to a NEW chosen repository
.\publish.ps1 -Repository YOUR-ACCOUNT/YOUR-REPOSITORY -Public
```

Publishing creates a separate Git checkout inside `dist/source` and uploads only
the prepared source files and selected measured tables. Models, datasets, packet
captures, logs, personal documents and payload folders are excluded. The
publisher requires a new repository and never overwrites the reference project.
After publication, `dist/INSTALL_COMMAND.txt` contains the concrete download
command in the requested form:

```powershell
irm https://raw.githubusercontent.com/YOUR-ACCOUNT/YOUR-REPOSITORY/main/install.ps1 | iex
```

This is a command template until the chosen public repository is published.
For the source installer, save it locally and run
`.\install.ps1 -Repository YOUR-ACCOUNT/YOUR-REPOSITORY`. Use a fresh install
directory for repeat installs; existing model/log directories are preserved.
The installer downloads source, creates an environment, installs packages, checks
readiness and launches the UI. It does not change system DNS or firewall settings.

See [IMPLEMENTATION.md](IMPLEMENTATION.md) for the paper mapping, verified changes
and remaining validation work.

## Paper experiment

### Five-fold capture-held-out benchmark

The main experiment uses 120,000 rows from 18 CIC-Bell-DNS-EXF-2021 captures,
evenly split by archive category. Beneath each held-out fold, the largest
remaining capture per class is used for validation. All seven methods use the
same 6,000 held-out endpoints from non-overlapping 20-row windows. The two Random
Forest methods use the final row or per-feature mean and standard deviation over
the whole window. Fusion combines the single-row RF and windowed LSTM with
weights 0.6 and 0.4 and a fixed 0.75 cutoff. See the
[measured results and pattern audits](output/real_validation/ACTUAL_RESULTS.md).

```bash
python validate_real.py
python report_validation.py
```

The default input is the local `output/real_experiment/selected_120000.csv`.
Use `--archives-dir PATH_TO_ARCHIVES` on the validator to reconstruct that
subset from `Attacks.zip`, `Attacks (1).zip`, `Benign.zip`, `Benign (1).zip` and
`Benign (2).zip`. The validator saves archive and subset hashes. To write a new
run separately, pass `--output PATH_TO_RUN` to both commands. To use a different
copy of the fixed subset, pass `--subset PATH_TO_CSV` to both commands.

### Earlier and exploratory comparisons

Focused baseline searches are recorded in
[baseline improvements](output/baseline_improvements/BASELINE_RESULTS.md).
Single-row accuracy improves but false-positive rates remain high. New,
explicitly named 20-row context variants achieve 99.28% / 0.93% FPR for learned
four-feature rules and 98.85% / 2.03% for Isolation Forest. These are exploratory
method changes, not replacements for the paper's original baseline definitions.
Run `python improve_baselines.py`, then `python report_baselines.py` to reproduce.

A further six-candidate context-RF search and validation-selected three-model
ensemble did not improve the primary fusion result. Tuned context RF achieved
99.75% accuracy / 0.30% benign-category FPR; the additional ensemble achieved
99.80% / 0.27%, versus fixed fusion's 99.80% / 0.17%. These exploratory outcomes
are retained in [further results](output/context_search/FURTHER_RESULTS.md).
Reproduce with `python optimize_context.py`. Additional searches on this observed
subset do not establish new independent evidence.

An exploratory methodology check compares validation-selected thresholds.
Calibrated fusion reaches 99.82% with 0.20% FPR,
compared with fixed fusion's 99.80% / 0.17%. This reuses the observed subset;
it is not a new independent validation. See
[methodology findings](output/calibrated_validation/METHODOLOGY_IMPROVEMENTS.md).

```bash
python calibrate_real.py
python report_calibration.py
```

The following single-split experiment is retained as an earlier comparison.

The downloaded CIC-Bell-DNS-EXF-2021 archives were used for a 120,000-row
benchmark with capture-file holdout. The CSVs provide 12 usable numeric features;
they do not contain the inputs needed to reproduce the paper's seven features.
Classes come from attack/benign archive categories, not verified packet labels.
See [captured-data report](output/real_experiment/REAL_DATA_REPORT.md).

```bash
python real_experiment.py --archives-dir C:/Users/rajpr/Downloads
python report_real.py
```

Fusion achieved 99.83% accuracy on 1,200 non-overlapping test window endpoints.
95.74% of test rows share numeric feature patterns with fitting rows despite
holding out capture files. Interpret this as a preliminary feature benchmark,
not independent proof of real-world tunneling detection. Results appear in the
dashboard's Captured-data experiment tab. Experiment models use a different
feature schema and are saved separately from the deployed seven-feature models.

### Offline validation of the seven-feature detector

See the [measured PCAP, CDN and passive live results](output/SEVEN_FEATURE_VALIDATION.md).

```powershell
python validate_pcap.py --pcap capture.pcap
python validate_pcap.py --pcap labeled.pcap --labels labels.csv
```

Replay reports query counts, pairing coverage, verdicts, inference modes, scoring
latency and offline replay time. Scoring latency excludes packet parsing, response
waiting and model loading. Use only an independently labeled capture for accuracy
and false-positive measurements. The labels CSV has `query_index,domain,label`
columns. Indices are zero-based positions in DNS query order as shown by
`detect.py --pcap labeled.pcap --output query_order.csv`. Use `0` for benign and
`1` for tunneling. Partial labels are supported. Every query contributes traffic
context, and the confusion matrix counts labeled queries only. HIGH RISK is the
positive verdict. Include `--no-lstm` for an RF-only run and `--output report.json`
to save the summary to a new file.

Use `cohort=cdn` on independently verified benign CDN rows to report their false
positives separately. Add `--compare-whitelist` to replay the same capture
with and without the bypass, each with fresh temporal and model sequence state.
`--limit-queries` can bound a run to a chronological prefix.

```powershell
python validate_live.py --interface Wi-Fi --seconds 120 --output output/live_validation.json
```

Live validation needs permission to open the chosen capture adapter. It writes
aggregate port-53 packet and query counts, scoring latency, packet-to-verdict
latency, process CPU, peak resident memory and inference mode counts. The
packet-to-verdict measurement includes response pairing and its timeout.

The temporal profiler reads `DNS_TEMPORAL_WIN` (default 60 seconds),
`DNS_BURST_LIMIT` (10 queries) and `DNS_REGULARITY_LIMIT` (0.05, the cutoff for
the squared coefficient of variation of inter-query times). Keep the defaults
when reproducing the detector's default configuration.

### Synthetic benchmark (separate experiment)

See [PAPER_ALIGNMENT.md](PAPER_ALIGNMENT.md) for requirements, verified results and missing evidence.

```bash
# Verified synthetic demonstration: exactly 120,000 rows, 96,000/24,000 split
python paper_experiment.py --synthetic --skip-lstm
# Full synthetic RF + LSTM training, measured report and paper replacement text
python paper_experiment.py --synthetic
python report_synthetic.py
# Original traffic features required for research reproduction (includes LSTM)
python paper_experiment.py --dataset data/original_features.csv --cdn data/cdn_features.csv
```

Outputs go to `output/paper_experiment`, preserving existing deployed models.
Paper numbers are stored separately in `paper_reference_ONLY.csv`; actual scores
are in `measured_results.csv`. Synthetic data is not the CIC dataset.

The completed synthetic run achieved 100% RF, LSTM and fusion accuracy. See
`output/paper_experiment/SYNTHETIC_REPORT.md` for measured results and limitations.
The synthetic generator creates easy lexical patterns; these scores do not
establish performance on real traffic. The original paper PDF is unchanged;
replacement manuscript text is supplied in the report.

---

## Project Structure

```
dns_tunnel_detector/
├── features.py        # 7-feature extraction (entropy, n-gram, depth, …)
├── whitelist.py       # CDN-aware whitelist preprocessor
├── rules.py           # Rule-based multi-threshold pre-screening
├── classifiers.py     # Random Forest + LSTM + decision fusion
├── dataset.py         # Dataset loader (CIC-Bell-DNS-2021 + synthetic)
├── pipeline.py        # Full 5-stage detection pipeline
├── train.py           # Training script (CLI)
├── detect.py          # Detection CLI
├── dashboard.py       # Streamlit web dashboard
├── requirements.txt
├── models/            # Saved models (created by train.py)
│   ├── random_forest.pkl
│   ├── scaler.pkl
│   ├── lstm_model.keras
│   └── meta.json
└── data/              # Datasets
    └── synthetic_dataset.csv  (generated automatically)
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the models

```bash
# Using synthetic data (no external dataset needed)
python train.py

# Using CIC-Bell-DNS-2021 dataset (if you have it)
python train.py --dataset /path/to/cic_bell_dns_2021.csv

# Options
python train.py --n 40000          # more synthetic samples
python train.py --epochs 30        # more LSTM epochs
python train.py --skip-lstm        # RF-only (faster, no TensorFlow needed)
```

### 3. Detect — Single Domain

```bash
python detect.py --domain "aHR0cHM6Ly9leGFtcGxlLmNvbQ.evil.com" -v
python detect.py --domain "google.com"
```

### 4. Detect — CSV File

```bash
# CSV must have a 'domain' column
python detect.py --csv queries.csv --output results.csv
python detect.py --csv queries.csv --only-risks --verbose
```

### 5. Detect — PCAP File

```bash
python detect.py --pcap capture.pcap --output results.csv
python detect.py --pcap traffic.pcapng --threshold 0.65
```

### 6. Live Capture

```bash
# Requires root/admin privileges
sudo python detect.py --live --interface eth0
sudo python detect.py --live --interface eth0 --only-risks
```

### 7. Web Dashboard

```bash
streamlit run dashboard.py
# Open http://localhost:8501
```

---

## Detection Pipeline

```
DNS Traffic Input
      │
      ▼
[Stage 1] CDN Whitelist Check ──→ BENIGN (whitelisted)
      │
      ▼
[Stage 2] 7-Feature Extraction
   f1: Query Length      f2: Shannon Entropy
   f3: Subdomain Depth   f4: N-gram Deviation
   f5: Digit Ratio       f6: Temporal Score
   f7: Response Size Ratio
      │
      ▼
[Stage 3] Rule-Based Scoring (0–7)
      │ score ≥ 2?
      ▼
[Stage 4] Dual ML Classification
   ├── Random Forest (150 trees) → P₁
   └── LSTM (2-layer, 20-query window) → P₂
      │
      ▼
[Stage 5] Weighted Fusion: 0.6×P₁ + 0.4×P₂
      │
      ├── score ≥ 0.75 → HIGH RISK 🚨
      ├── score ≥ 0.35 → MEDIUM RISK ⚠️
      └── score < 0.35 → LOW RISK ✔️
```

---

## Feature Reference

| ID | Feature | Normal | Tunneling |
|----|---------|--------|-----------|
| f1 | Query Length (chars) | 15–30 | >50 |
| f2 | Shannon Entropy (bits) | 2.0–3.5 | >4.5 |
| f3 | Subdomain Depth (labels) | 2–4 | >5 |
| f4 | N-gram χ² Deviation | <5 | >15 |
| f5 | Digit Ratio | <15% | >40% |
| f6 | Temporal Burst Score | Low | >0.5 |
| f7 | Response/Query Size Ratio | 1–4× | >8× |

---

## CLI Reference

```
python train.py
  --dataset PATH     CSV dataset path (auto-detects CIC or generic format)
  --n INT            Synthetic samples if no dataset (default: 120000)
  --epochs INT       LSTM epochs (default: 20)
  --n-estimators INT RF trees (default: 150)
  --skip-lstm        Train RF only
  --test-size FLOAT  Train/test split (default: 0.2)

python detect.py
  --domain FQDN      Single domain
  --csv PATH         CSV with 'domain' column
  --pcap PATH        PCAP/PCAPNG file
  --live             Live network capture
  --interface NAME   Network interface (for --live)
  --threshold FLOAT  Fusion threshold (default: 0.75)
  --no-lstm          RF-only mode
  --output PATH      Save results CSV
  --output-json PATH Save results JSON
  --whitelist PATH   Custom whitelist (one domain/line)
  --verbose/-v       Verbose output
  --only-risks       Show only HIGH/MEDIUM risks
```

---

## CIC-Bell-DNS-2021 Dataset

Download from: https://www.unb.ca/cic/datasets/dns.html

Expected CSV format:
- Column `dns.qry.name` or `domain` — FQDN
- Column `Label` or `label` — 0=normal, 1=tunnel

```bash
python train.py --dataset CIC-Bell-DNS-EXP1-MERGED.csv --epochs 30 --n-estimators 200
```

---

## Requirements

- Python 3.10+
- scikit-learn ≥ 1.3
- TensorFlow ≥ 2.13 (optional — for LSTM)
- Scapy ≥ 2.5 (optional — for PCAP/live capture)
- Streamlit ≥ 1.30 (for dashboard)

Install without TensorFlow (RF-only mode):
```bash
pip install numpy pandas scikit-learn streamlit scapy
python train.py --skip-lstm
```

---

## Future Work

- DNS-over-HTTPS (DoH) tunneling via TLS fingerprinting
- SIEM integration (Splunk / ELK)
- Adversarial robustness (GAN-based evasion testing)
- Online learning / incremental model updates
- IPv6 / AAAA record tunneling analysis
