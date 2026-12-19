"""Produce a measured report and paper replacement text after the experiment."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from evaluate import evaluate_classifier


def main():
    out = Path(__file__).resolve().parent / "output" / "paper_experiment"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    training = json.loads((out / "lstm_training_summary.json").read_text(encoding="utf-8"))
    results = pd.read_csv(out / "measured_results.csv")
    predictions = pd.read_csv(out / "test_predictions.csv")
    common = predictions.dropna()
    methods = [c for c in predictions if c not in ["row_index", "label"]]
    dataset = pd.read_csv(out / "dataset.csv", usecols=["domain", "label"])
    split = np.load(out / "split_indices.npz")
    train_domains = set(dataset.iloc[split["train"]].domain)
    test_rows = dataset.iloc[split["test"]]
    overlap = int(test_rows.domain.isin(train_domains).sum())
    aligned = pd.DataFrame([evaluate_classifier(common.label, common[m].astype(int), name=m) for m in methods])
    aligned.to_csv(out / "common_window_results.csv", index=False)
    fusion = results.set_index("Method").loc["RF+LSTM+Fusion"]
    history = json.loads((out / "lstm_training_history.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    axes[0].barh(aligned.Method, aligned.Accuracy, color="#2878a8")
    axes[0].set(xlim=(0, 105), xlabel="Accuracy (%)", title=f"Synthetic test: {len(common):,} common windows")
    for i, acc in enumerate(aligned.Accuracy):
        axes[0].text(acc + .5, i, f"{acc:.2f}", va="center", fontsize=9)
    epochs = range(1, len(history["loss"]) + 1)
    axes[1].plot(epochs, history["loss"], label="Train")
    axes[1].plot(epochs, history["val_loss"], label="Validation")
    axes[1].set(xlabel="Epoch", ylabel="Binary cross-entropy", title="LSTM measured training history")
    axes[1].legend()
    fig.savefig(out / "synthetic_results.png", dpi=170)
    plt.close(fig)
    importance = pd.read_csv(out / "feature_importance.csv").sort_values("measured_importance")
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    ax.barh(importance.feature, importance.measured_importance, color="#2878a8")
    ax.set(xlabel="Gini feature importance", title="Measured Random Forest importance on synthetic data")
    fig.savefig(out / "feature_importance.png", dpi=170)
    plt.close(fig)
    table = "| Method | Accuracy (%) | Precision | Recall | Test FPR (%) |\n|---|---:|---:|---:|---:|\n"
    for _, r in aligned.iterrows():
        table += f"| {r['Method']} | {r['Accuracy']:.2f} | {r['Precision']:.4f} | {r['Recall']:.4f} | {r['FPR (%)']:.2f} |\n"
    text = f"""# Synthetic experiment: measured results and paper replacement text

## Experimental setup

This experiment used 120,000 synthetically generated DNS query examples,
comprising 60,000 benign and 60,000 tunneling-like queries. It did not use
CIC-Bell-DNS-2021. The synthetic generator represents iodine-like, dnscat2-like,
dns2tcp-like and generic encoded queries; it does not execute those tools.
A seed of 42 and an 80/20 stratified split produced 96,000 training-partition
rows and 24,000 test rows. Five-fold cross-validation was performed for RF only.

RF used 150 trees and balanced class weights. The LSTM used two 64-unit layers,
dropout 0.2 and 20-query windows of features f1, f2, f5 and f6. The LSTM training
partition was further divided into 86,400 fitting rows and 9,600 validation rows.
It ran for {training['epochs_completed']} epochs (maximum 20), with batch size 256
and early stopping patience 5. Scaling was fitted on LSTM fitting rows only.
Classifier probabilities were fused with weights 0.6 RF and 0.4 LSTM, using
0.75 as the positive classification threshold.

## Results on identical test targets

The first 19 test rows provide the initial sequence context and have no complete
LSTM prediction. All methods below are compared on the same {len(common):,}
remaining targets. The full per-method results are in measured_results.csv.

{table}

LSTM training took {training['training_seconds']:.2f} seconds locally. Its best
validation loss was {training['best_validation_loss']:.6f}, and highest validation
accuracy was {training['best_validation_accuracy'] * 100:.2f}%. These two best
values may occur at different epochs. RF training took
{manifest['rf_training_seconds']:.2f} seconds. These are local measurements,
not the paper's hardware timing claims.

## Replacement abstract wording

We implement a DNS tunneling detection prototype combining seven traffic-feature
slots, a CDN whitelist, rule-based prescreening, Random Forest and LSTM classifiers,
and weighted probability fusion. We evaluate the classifiers using 120,000
synthetic DNS query examples with balanced classes and an 80/20 stratified split.
On {training['n_test_windows']:,} synthetic test windows, the combined classifier
achieved {fusion['Accuracy']:.2f}% accuracy, precision {fusion['Precision']:.4f},
recall {fusion['Recall']:.4f}, and a benign-test false-positive rate of
{fusion['Test FPR (%)']:.2f}%. These synthetic results assess implementation
behavior and do not establish real-traffic detection performance.

## Replacement discussion and conclusion wording

The synthetic generator creates readily separable lexical patterns. Accordingly,
high classifier scores should be interpreted as performance on generated patterns
and cannot support claims of equivalent accuracy on enterprise DNS traffic.
Synthetic rows have no authentic chronology or source sessions; LSTM windows are
formed from retained row order after splitting. Temporal score f6 is unavailable
and fixed to zero, while response ratios derive from generated response lengths.
The evaluation therefore does not establish low-rate tunneling detection.
Of the 24,000 test rows, {overlap:,} have domain strings also present in the
training partition. This overlap should be addressed in a future held-out
domain/session evaluation. No real 15,000-query CDN dataset was
available, so CDN FPR was not measured. Reported test FPR uses benign synthetic
test examples, a different denominator from the original paper's CDN claim.

The prototype implements the proposed classifier components. Validation on real
traffic, sequence construction within source sessions, independent CDN testing,
full pipeline evaluation, hybrid cross-validation, ablation studies, significance
testing and live resource measurements remain future work.

## Required manuscript edits

- Replace CIC-Bell-DNS-2021 experiment claims with the synthetic setup above.
- Replace the performance table and figures with these measured outputs.
- Remove claims of 15,000 collected CDN samples, a 45,000-entry whitelist,
  McNemar p=0.0027, measured low-rate improvements, specific ablation drops,
  and four-hour live results unless independently measured.
- Label feature ranges as heuristic thresholds, not observed real-dataset ranges.
- Use measured feature_importance.csv for the feature-importance discussion.
- Cite CIC-Bell-DNS-2021 only as related work or a planned evaluation dataset.

The supplied PDF has not been overwritten. This file supplies replacement text
for its editable manuscript source.
"""
    (out / "SYNTHETIC_REPORT.md").write_text(text, encoding="utf-8")
    print(table)
    print(out / "SYNTHETIC_REPORT.md")


if __name__ == "__main__":
    main()
