"""Generate report/figures from the captured-data experiment, without altering scores."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    out = Path(__file__).resolve().parent/"output"/"real_experiment"
    m = json.loads((out/"manifest.json").read_text())
    rows = pd.read_csv(out/"common_endpoint_results.csv")
    inventory = pd.read_csv(out/"source_inventory.csv")
    selected = pd.read_csv(out/"selected_120000.csv")
    selected.groupby(["partition","label","capture"]).size().rename("rows").to_csv(out/"sample_allocation.csv")
    history=json.loads((out/"training_history.json").read_text())
    fig, axes=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    axes[0].barh(rows.Method,rows.Accuracy,color="#276e98")
    axes[0].set(xlim=(0,110),xlabel="Accuracy (%)",title="Captured-data CSV benchmark: 1,200 endpoints")
    for i,acc in enumerate(rows.Accuracy): axes[0].text(acc+1,i,f"{acc:.2f}",va="center")
    epochs=np.arange(1,len(history["loss"])+1)
    axes[1].plot(epochs,history["loss"],label="Train")
    axes[1].plot(epochs,history["val_loss"],label="Validation")
    axes[1].set(xlabel="Epoch",ylabel="Binary cross-entropy",title="LSTM measured training")
    axes[1].legend()
    fig.savefig(out/"real_results.png",dpi=160);plt.close(fig)
    table="| Method | Accuracy (%) | Precision | Recall | F1 | Benign-category FPR (%) |\n|---|---:|---:|---:|---:|---:|\n"
    for _,r in rows.iterrows():
        table+=f"| {r['Method']} | {r['Accuracy']:.2f} | {r['Precision']:.4f} | {r['Recall']:.4f} | {r['F1-Score']:.4f} | {r['FPR (%)']:.2f} |\n"
    text=f"""# Captured-data experiment: CIC-Bell-DNS-EXF-2021 CSV subset

## Status and dataset name

This is a measured experiment using the five user-downloaded archives, not
synthetic generation. Use the name **CIC-Bell-DNS-EXF-2021, 120,000-row stateless
feature subset, with archive-category labels**. Official dataset description:
https://www.unb.ca/cic/datasets/dns-exf-2021.html

This is a preliminary native-feature benchmark. It is not reproduction or
validation of the paper's original seven-feature, CDN-aware live pipeline.

## Data audit and class labels

The supplied archives contain {len(inventory):,} stateless CSV files with
{int(inventory.rows.sum()):,} total rows. Stateful files were inventoried during
inspection but are not merged into stateless rows: no safe query-level join key
was supplied. The labels were assigned from Attacks/ and Benign/ archive folders.
There is no explicit per-row class column in these CSVs. Attack-capture rows may
contain background packets; packet-level maliciousness is not independently
verified. Do not describe these labels as manually validated tunneling queries.

Several attack CSVs have very few distinct feature vectors. For example,
heavy_audio has 35,795 rows but only 45 distinct non-timestamp vectors across all
its supplied feature columns. This repetition is a property of the supplied CSVs
and is not introduced by our sampler.

## Sample counts and split

| Quantity | Count |
|---|---:|
| Selected captured-data feature rows | 120,000 |
| Benign archive-category rows | 60,000 |
| Attack archive-category rows | 60,000 |
| Training partition, including validation | 96,000 |
| Model-fitting rows | 86,400 |
| Validation rows | 9,600 |
| Test rows | 24,000 |
| LSTM fitting windows | 4,320 |
| LSTM validation windows | 480 |
| Test windows/endpoints shared by all methods | 1,200 |

Capture files were assigned to fitting, validation and test partitions before
sampling, with no capture shared between partitions. Seed 42 was used. Contiguous
chunks were selected proportionally within each class and partition, rounded to
20-row blocks. This is a capture-held-out balanced selection, not the original
paper's random stratified query split. Non-overlapping windows have length and
stride 20 and never cross capture boundaries. Each window receives its archive
category label. All comparison scores use its final row as the target.

## Features and preprocessing

Twelve supplied numeric features were used:
{', '.join(m['features'])}.

Timestamp, source filename, archive class, sld and longest_word were excluded from
model inputs. Missing/non-finite numeric values were imputed using medians fitted
only on fitting data. LSTM scaling was fitted on fitting data only. RF used
imputed raw numeric features. The CSVs do not contain raw FQDNs, source IPs or
paired DNS query/response sizes; consequently the paper's n-gram deviation,
per-source temporal score and response-size ratio could not be reconstructed.
No substitute values were invented for these features.

## Measured comparison

All methods below use exactly 1,200 test endpoints: 600 benign-category and 600
attack-category targets. FPR is measured on the 600 benign-category endpoints,
not an independent CDN set. Displayed metrics are rounded; confusion counts are
available in common_endpoint_results.csv.

{table}

Fusion made 598 true-positive, 600 true-negative, zero false-positive and two
false-negative decisions on archive-category labels. LSTM made one false-positive
and one false-negative decision. RF on all 24,000 test rows, rather than endpoints
only, achieved 80.70% accuracy and 38.57% benign-category FPR; do not mix that
denominator with the comparison table.

The entropy baseline uses the supplied entropy column with threshold 4.5. The
rule baseline checks only the four available conditions: FQDN_count > 50,
entropy > 4.5, labels > 5, numeric/FQDN_count > 0.4, and predicts positive when
at least two fire. This is explicitly a partial rule baseline, not the paper's
seven-feature rule engine. Isolation Forest was fitted on benign fitting rows.

## Training

RF used 150 trees with balanced class weights. LSTM used two 64-unit layers,
dropout 0.2, a dense 32-unit layer, batch normalization and sigmoid output.
It used all 12 native features in each 20-row window. Training completed
{m['epochs_completed']} epochs with batch size 256 and early-stopping patience 5.
RF training took {m['rf_training_seconds']:.2f} seconds; LSTM training took
{m['lstm_training_seconds']:.2f} seconds on the local CPU. Fusion used weights
0.6 RF / 0.4 LSTM and a threshold of 0.75, without tuning on the test set.
Shorter LSTM training time than the synthetic run reflects using non-overlapping
windows (4,320 fitting windows), not per-query overlapping windows.

## Required limitations for any manuscript

**{m['fit_vs_test_shared_feature_rows']:,} of 24,000 test feature rows
({100*m['fit_vs_test_shared_feature_rows']/24000:.2f}%) have an identical 12-feature
vector in fitting data.** Holding out capture files did not remove repeated
feature patterns. These highly repetitive, capture-labelled, homogeneous windows
can make sequence classification easy. This result must not be presented as
proof of novel-domain generalization, packet-level tunneling detection or
low-rate attack detection.

Only three capture files form the test set. This is one predefined capture split;
capture-level cross-validation and independent network validation remain
necessary. There is no independent 15,000-query CDN set, no measured 45,000-entry
whitelist, no hybrid five-fold CV, no verified McNemar p-value, no ablation study,
and no live four-hour benchmark. The original 97.8% / 1.4% claims were not reproduced.

## Suggested manuscript wording

We conducted a preliminary captured-data feature benchmark on a balanced
120,000-row subset of CIC-Bell-DNS-EXF-2021 stateless CSV exports. Classes were
assigned from archive categories, and whole capture files were held out between
fitting, validation and test partitions. Using 12 supplied numeric features and
non-overlapping 20-row windows, the RF-LSTM fusion achieved 99.83% accuracy,
precision 1.0000, recall 0.9967 and zero observed false positives across 600
benign-category test endpoints. These results describe archive-category
classification; packet-level ground truth was not independently validated.
Repeated feature vectors, homogeneous windows and a small number of held-out
captures limit generalization. The experiment does not validate the original
seven-feature CDN-aware pipeline or real-world low-rate tunneling detection.

## Audit files

source_archives.json provides archive SHA-256 hashes; source_inventory.csv lists
members and assigned partitions; sample_allocation.csv records selected counts;
selected_120000.csv records capture names and original sorted-row positions;
test_endpoint_predictions.csv supplies model probabilities and decisions.
Models and preprocessing objects are saved alongside this report, separately
from deployed models. Existing synthetic results and original paper are unchanged.
"""
    (out/"REAL_DATA_REPORT.md").write_text(text,encoding="utf-8")
    print(table)
    print(out/"REAL_DATA_REPORT.md")


if __name__=="__main__": main()
