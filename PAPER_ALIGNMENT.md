# Paper alignment

This project follows *Capture-Held-Out Evaluation of Random Forest and LSTM
Models for DNS Tunneling Detection*.

| Paper section | Project entry point and evidence |
| --- | --- |
| III–V, packet-level design | `app.py` and `detect.py` run the seven-feature detector. See [implementation details](IMPLEMENTATION.md). |
| VI.A–C, classifier comparison | `validate_real.py` evaluates the seven Table IV methods on the same capture-held-out endpoints. `report_validation.py` generates the pooled metrics, confusion counts, fold variation and feature-pattern audit. See [measured results](output/real_validation/ACTUAL_RESULTS.md). |
| VI.D, synthetic feature importance | `paper_experiment.py --synthetic` and `report_synthetic.py` regenerate the seven-feature synthetic experiment. See the [synthetic report](output/paper_experiment/SYNTHETIC_REPORT.md). |
| VI.E, prototype measurements | `validate_pcap.py` and `validate_live.py` measure offline replay and passive capture. See the [recorded PCAP, CDN and live results](output/SEVEN_FEATURE_VALIDATION.md). |

## Reproduce the primary benchmark

```bash
python validate_real.py
python report_validation.py
```

Use `--archives-dir PATH_TO_ARCHIVES` on the validator to reconstruct the
120,000-row sample from the five source archives listed in the [README](README.md).
Use the same `--output PATH_TO_RUN` on both commands to save a separate run.
The manifest records the subset SHA-256, model settings and feature schema.
The fold audit records capture assignments. Per-fold models and predictions
and the pooled out-of-fold predictions are saved with the metrics.

Each capture is held out once. Each model is evaluated on the same 6,000
endpoints from 20-row windows. The windowed Random Forest uses 12 means and
12 population standard deviations from the fold-scaled features. Fusion uses
the single-row RF probability and the LSTM probability at weights 0.6 and 0.4,
with a fixed cutoff of 0.75. The benchmark uses archive-category labels and its
FPR denominator is 3,000 benign-category windows.

The earlier holdout split provides the paper's 95.7% repeated-row observation.
The five-fold pattern audit measures repeated rows and exact ordered windows
against the respective fitting captures. Repeated vectors and archive-level
labels limit conclusions about unseen traffic. The PCAP scenarios, CDN cohorts
and brief passive observation provide supplementary prototype evidence.
