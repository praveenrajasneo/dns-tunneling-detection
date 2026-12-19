"""Report all baseline-search outcomes, including false-positive tradeoffs."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path(__file__).resolve().parent;out=root/'output/baseline_improvements'
    rows=pd.read_csv(out/'pooled_results.csv')
    old=pd.read_csv(root/'output/calibrated_validation/pooled_results.csv').set_index('method')
    table='| Method | Accuracy (%) | Precision | Recall | F1 | Benign-category FPR (%) |\n|---|---:|---:|---:|---:|---:|\n'
    for _,r in rows.iterrows():table+=f'| {r.method} | {r.accuracy_pct:.2f} | {r.precision:.4f} | {r.recall:.4f} | {r.f1:.4f} | {r.fpr_pct:.2f} |\n'
    before='| Earlier calibrated baseline | Accuracy (%) | FPR (%) |\n|---|---:|---:|\n'
    for name in ['Entropy calibrated','Four-feature rules calibrated','Isolation Forest calibrated']:
        r=old.loc[name];before+=f'| {name} | {r.accuracy_pct:.2f} | {r.fpr_pct:.2f} |\n'
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    display=['Entropy interval: point','Four-feature tree: point','Entropy tree: 20 rows','Four-feature tree: 20 rows','Isolation Forest: point','Isolation Forest: 20 rows']
    for ax,column,title in [(axes[0],'accuracy_pct','Accuracy'),(axes[1],'fpr_pct','Benign-category false-positive rate')]:
        ax.barh(display,rows[column],color='#287b9b');ax.set(xlim=(0,110),xlabel='Percent',title=title)
        for i,v in enumerate(rows[column]):ax.text(v+1,i,f'{v:.2f}',va='center')
    fig.savefig(out/'baseline_results.png',dpi=160);plt.close(fig)
    text=f"""# Baseline improvements: measured results and tradeoffs

## Dataset and protocol

CIC-Bell-DNS-EXF-2021, previously selected 120,000 stateless-feature rows,
60,000 rows per archive category, 18 captures. This experiment reuses the same
five capture-held-out folds and 6,000 test-window endpoints (3,000 per class).
No capture crosses fitting, validation and test partitions within a fold.
All candidate models, cutoffs and interval choices are selected using validation
balanced accuracy only. Missing-value preprocessing is reused from the original
fitting-only pipeline. Source/capture names and timestamps are not model inputs.

This is an exploratory search designed after earlier test outcomes were observed.
It is not a fresh independent evaluation. Classes are assigned from archive
categories, not independently verified individual-packet attack labels. FPR below
uses benign-category endpoints, not an independent CDN set.

## Earlier readings (preserved)

{before}

## New measured readings

{table}

## Interpretation

- The single-row entropy interval improves accuracy from 60.67% to 65.37% and
  reduces FPR from 76.00% to 65.93%. The supplied entropy feature alone still
  separates these archive categories poorly.
- The learned four-feature single-row tree improves accuracy from 79.60% to
  80.65%, but FPR rises slightly from 38.53% to 38.63%. This is not an improvement
  in every metric. It is a supervised tree of rules rather than the previous
  fixed four-threshold voting scheme.
- Single-row Isolation Forest improves accuracy from 57.63% to 63.50%, but FPR
  rises from 50.00% to 73.00%. This operating point is unsuitable if false alarms
  matter. Do not describe it as an unqualified detector improvement.
- The context variants add information: four-feature rule tree reaches 99.28%
  accuracy / 0.93% FPR, and Isolation Forest reaches 98.85% / 2.03%. Entropy-only
  contextual rules reach 79.97% / 23.73%. These must have different names from
  single-query baselines and are not the original paper's methods.

## Exact method definitions

**Entropy interval (point)** uses only the supplied scalar entropy value. Bounds
come from 41 fitting-data quantiles plus infinite endpoints. Validation selects
the positive interval or its complement. This is an interval detector rather
than the paper's single high-entropy threshold.

**Four-feature rule tree (point)** uses query length, supplied entropy, label
count and numeric/FQDN_count ratio. Trees are fitted on fitting labels with
balanced class weights. Validation selects depth (1,2,3,4,6), minimum leaf size
(5,20,100), and a leaf-probability cutoff (.5,.25,.75,.1,.9). Tree topology is
trained on fitting data only. Exported rules show topology/default classes;
settings.json records the calibrated positive-probability cutoff, which may
differ from .5 and must be applied when reproducing predictions.

**Entropy rule tree (20-row context)** uses the mean and standard deviation of
the entropy values over each 20-row window (two inputs). **Four-feature rule
tree (20-row context)** uses means and standard deviations of the four features
(eight inputs). Their tree/cutoff grids match the single-row rule tree.

**Isolation Forest tuned (point)** fits 200-tree forests only on benign-category
fitting rows. Validation chooses max_samples (128,512,2048, capped to available
benign examples), max_features (1.0,.5), and high-anomaly cutoff from 51
benign-fitting quantiles plus the default offset. No attack fitting rows train
the forest, but validation class labels supervise model and cutoff selection.
This is semi-supervised model selection, not fully unsupervised evaluation.

**Isolation Forest tuned (20-row context)** uses the mean and standard deviation
of all 12 native numeric features (24 inputs) across the same 20-row windows.
It uses the same forest search and benign-only fitting protocol. All context
windows are non-overlapping, with length/stride 20 and no capture crossings.

Candidate ties preserve the first declared setting. Every validation candidate,
fold setting, exported tree and test decision is retained; unsuccessful outcomes
are not discarded. Feature-context variants do not imply reconstruction of
source-IP temporal timing or the paper's missing query/response-size feature.

## Paper guidance

Keep the earlier fixed-method five-fold table as the primary recorded experiment.
Describe this search as an exploratory baseline study. If including contextual
variants, label the 20-row inputs and compare against LSTM/context RF on the same
targets. Do not paste the new readings under the original entropy-threshold,
seven-feature rule or single-row Isolation Forest names.

The repeated feature patterns and homogeneous archive-category windows can
favor contextual methods. Independent source/session validation and verified
packet labels remain necessary. No new PCAP or independent CDN test set was
available; original seven-feature, low-rate, latency, ablation and CDN claims
remain unverified.

## Reproduction and files

Run `python improve_baselines.py`, then `python report_baselines.py`.
settings.json records validation-selected settings. Each fold directory retains
models, exported tree rules, every validation candidate and test predictions.
out_of_fold_predictions.csv and pooled_results.csv contain the auditable measured
readings. Existing primary models and results are unchanged.
"""
    (out/'BASELINE_RESULTS.md').write_text(text,encoding='utf-8')
    print(table);print(out/'BASELINE_RESULTS.md')


if __name__=='__main__':main()
