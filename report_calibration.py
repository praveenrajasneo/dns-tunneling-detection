"""Write measured exploratory calibration findings without replacing original tests."""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path(__file__).resolve().parent
    out=root/'output/calibrated_validation'
    rows=pd.read_csv(out/'pooled_results.csv')
    entropy=pd.read_csv(out/'entropy_distribution.csv')
    original=pd.read_csv(root/'output/real_validation/pooled_results.csv')
    table='| Method | Accuracy (%) | Precision | Recall | F1 | Benign-category FPR (%) |\n|---|---:|---:|---:|---:|---:|\n'
    for _,r in rows.iterrows():
        table+=f'| {r.method} | {r.accuracy_pct:.2f} | {r.precision:.4f} | {r.recall:.4f} | {r.f1:.4f} | {r.fpr_pct:.2f} |\n'
    comparison=pd.DataFrame([
        {'method':'Single-row RF, fixed', 'accuracy':original.set_index('method').loc['Random Forest','accuracy_pct']},
        {'method':'20-row context RF, fixed', 'accuracy':rows.set_index('method').loc['Context RF fixed 0.5','accuracy_pct']},
        {'method':'20-row LSTM, fixed', 'accuracy':rows.set_index('method').loc['LSTM fixed 0.5','accuracy_pct']},
        {'method':'Fusion, fixed 0.75', 'accuracy':rows.set_index('method').loc['Fusion fixed 0.75','accuracy_pct']},
        {'method':'Fusion, validation-calibrated', 'accuracy':rows.set_index('method').loc['Fusion calibrated','accuracy_pct']},
    ])
    fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained')
    ax.barh(comparison.method,comparison.accuracy,color='#287b9b')
    ax.set(xlim=(0,110),xlabel='Accuracy (%)',title='Same 6,000 endpoints: input context and threshold effects')
    for i,v in enumerate(comparison.accuracy):ax.text(v+1,i,f'{v:.2f}',va='center')
    fig.savefig(out/'context_comparison.png',dpi=170);plt.close(fig)
    text=f"""# Methodology improvements and calibrated readings

## Scope

This exploratory extension uses the same CIC-Bell-DNS-EXF-2021 120,000-row native
CSV subset, 18 captures, five capture-held-out folds and 6,000 out-of-fold test
window endpoints as the previous validation. It does not provide a fresh
independent test. Earlier fold results had already been examined before this
extension was designed, so these readings must be described as exploratory.
Archive categories are class labels, not independently verified packet truth.
No PCAP files were available.

## What was checked

1. The supplied entropy column has a benign-category maximum of
   {float(entropy[entropy.label.eq(0)]['max'].iloc[0]):.6f} and an attack-category
   maximum of {float(entropy[entropy.label.eq(1)]['max'].iloc[0]):.6f}. Both are
   below 4.5. The original high-entropy baseline therefore predicts every test
   endpoint benign. This is not a numerical implementation failure: the paper's
   threshold does not separate these supplied archive-category features.
2. Native single-row RF and 20-row LSTM do not receive the same information.
   An additional RF uses mean and standard deviation of each of the same 12
   scaled native features over the same 20 rows (24 summary inputs), with 150
   balanced trees. Its 99.72% accuracy is close to LSTM's 99.75%. This supports
   a substantial context benefit, not a demonstrated unique LSTM contribution.
3. Probability thresholds, entropy direction/threshold, four available feature
   rule thresholds and Isolation Forest cutoffs were selected only using each
   fold's validation endpoints. Fitting and preprocessing still use only fitting
   captures. Test predictions do not select the candidates.

## Actual measured readings

All methods use the same 6,000 endpoints, with 3,000 targets per archive category.
FPR is benign-category FPR, not independent CDN FPR. Existing fixed-method results
remain preserved in output/real_validation; calibrated variants have distinct
names and must not be presented as the original fixed-threshold baselines.

{table}

Fixed fusion has 2,995 TN, 5 FP, 7 FN and 2,993 TP. Calibrated fusion has
2,994 TN, 6 FP, 5 FN and 2,995 TP. Calibration improves accuracy by one correct
decision among 6,000, while adding one false positive. It does not establish a
statistically meaningful improvement. Calibrated single-row RF is slightly worse
than the previous fixed RF on the held-out targets; unsuccessful calibration
outcomes are retained rather than hidden.

## Candidate selection details

The selection objective was validation balanced accuracy. Ties keep the first
predeclared candidate. RF probability thresholds include .05 to .95 in .05
steps, with .5 and .75 explicitly ordered. Fusion uses fixed .6/.4 weights and
the same threshold family, preferring .75 on ties. Each fold may select a
different threshold; 99.82% does not describe one globally fixed threshold.

Calibrated entropy considers 101 validation quantiles plus 4.5 and both high/low
directions; the selected low-entropy detector is supervised validation tuning,
not the original H > 4.5 baseline. Rule tuning considers 216 combinations of
query length, entropy, label count, digit ratio and minimum triggered conditions.
These are four available conditions, not the paper's seven-feature rule engine.
Isolation Forest is fitted only on benign fitting rows, then its anomaly cutoff
is selected using validation endpoints from predefined benign-fit quantiles.
The context RF is fitted once per fold; both fixed and calibrated cutoffs are
reported. Full fold-specific settings are saved in settings.json.

## Implications for your IEEE manuscript

Keep the previous five-fold fixed-method table as the primary recorded result
unless the experimental protocol is explicitly revised. Add the context RF as
a matched-context comparator, and place calibration findings in an exploratory
analysis. Do not claim that high LSTM accuracy establishes low-rate tunneling
detection or that fusion substantially outperforms context-aware RF.

The source CSVs cannot establish the original seven-feature pipeline. Raw query
names, source IPs, paired query/response sizes and packet labels are required to
reconstruct missing features. Repeated patterns and homogeneous capture-category
windows remain limitations. More parameter tuning cannot supply that evidence.
The original 97.8% accuracy, 1.4% CDN FPR, ablation and live-runtime readings were
not reproduced and must not be reinstated.

For a next independent study, obtain the original PCAPs and reserve fresh
captures or network environments before choosing thresholds. Predeclare label
validation, source/session boundaries, duplicate handling and an independent CDN
test set. No new packet capture or attack tool was executed in this work.

## Files and reproduction

Run `python calibrate_real.py`, then `python report_calibration.py`.
settings.json stores validation-selected settings; fold_results.csv stores all
fold outcomes; out_of_fold_predictions.csv retains decisions and probabilities.
Each fold saves its context RF separately. Existing models, synthetic outputs,
single-split results and five-fold fixed results remain unchanged.
"""
    (out/'METHODOLOGY_IMPROVEMENTS.md').write_text(text,encoding='utf-8')
    print(table);print(out/'METHODOLOGY_IMPROVEMENTS.md')


if __name__=='__main__':main()
