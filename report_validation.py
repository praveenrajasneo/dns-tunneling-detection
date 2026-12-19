"""Report five-fold measured results and audit exact repeated feature sequences."""
import argparse
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from real_experiment import FEATURES
from validate_real import measure


def main():
    root=Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=root/'output/real_validation')
    parser.add_argument('--subset', type=Path)
    args = parser.parse_args()
    out = args.output
    manifest=json.loads((out/'manifest.json').read_text())
    audit=json.loads((out/'fold_audit.json').read_text())
    source = args.subset or out/'selected_120000.csv'
    if args.subset is None and not source.is_file():
        source = root/'output/real_experiment/selected_120000.csv'
    if not source.is_file():
        parser.error('Benchmark subset is missing. Supply --subset.')
    if hashlib.sha256(source.read_bytes()).hexdigest() != manifest['source_sha256']:
        parser.error('Subset SHA-256 does not match the benchmark manifest.')
    df=pd.read_csv(source)
    oof=pd.read_csv(out/'out_of_fold_predictions.csv')
    pooled=pd.read_csv(out/'pooled_results.csv')
    folds=pd.read_csv(out/'fold_results.csv')
    test_folds = {}
    for entry in audit:
        fit, val, test = (set(entry[key]) for key in ('fit_captures', 'validation_captures', 'test_captures'))
        if (fit & val or fit & test or val & test or test & test_folds.keys()
                or fit | val | test != set(df.capture)):
            parser.error(f"Invalid capture assignments for fold {entry['fold']}.")
        test_folds.update(dict.fromkeys(test, entry['fold']))
    if (len(oof) != manifest['n_oof_windows'] or oof.duplicated(['capture', 'source_row']).any()
            or not oof.capture.map(test_folds).eq(oof.fold).all()):
        parser.error('Out-of-fold predictions do not match the benchmark manifest and capture splits.')
    blocks=[]
    for capture,g in df.groupby('capture',sort=False):
        hashes=pd.util.hash_pandas_object(g[FEATURES],index=False).to_numpy()
        for i in range(0,len(g),20):
            blocks.append({'capture':capture,'source_row':int(g.iloc[i+19].source_row),
                           'pattern':hashlib.sha256(hashes[i:i+20].tobytes()).hexdigest()})
    patterns=pd.DataFrame(blocks)
    merged=oof.merge(patterns,on=['capture','source_row'],how='left',validate='one_to_one')
    if merged.pattern.isna().any():
        parser.error('Some prediction endpoints do not match the benchmark windows.')
    merged['unseen_full_sequence']=False
    for entry in audit:
        fit_patterns=set(patterns[patterns.capture.isin(entry['fit_captures'])].pattern)
        mask=merged.fold.eq(entry['fold'])
        merged.loc[mask,'unseen_full_sequence']=~merged.loc[mask,'pattern'].isin(fit_patterns)
    merged.to_csv(out/'predictions_with_pattern_audit.csv',index=False)
    novel=merged[merged.unseen_full_sequence]
    method_names=pooled.method.tolist()
    novel_rows = [
        {'method': name, **measure(novel.label, novel[name], novel.get(name + ' probability'))}
        for name in method_names
    ] if len(novel) else []
    pd.DataFrame(novel_rows, columns=pooled.columns).to_csv(out/'unseen_full_sequence_results.csv', index=False)
    def table(rows):
        text='| Method | Accuracy (%) | Precision | Recall | F1 | Benign-category FPR (%) |\n|---|---:|---:|---:|---:|---:|\n'
        for _,r in rows.iterrows():
            fpr='N/A' if pd.isna(r.fpr_pct) else f'{r.fpr_pct:.2f}'
            precision = 'N/A' if pd.isna(r.precision) else f'{r.precision:.4f}'
            text+=f'| {r.method} | {r.accuracy_pct:.2f} | {precision} | {r.recall:.4f} | {r.f1:.4f} | {fpr} |\n'
        return text
    fusion=pooled.set_index('method').loc['RF+LSTM fusion']
    fusion_folds=folds[folds.method.eq('RF+LSTM fusion')]
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    axes[0].barh(pooled.method,pooled.accuracy_pct,color='#27789b')
    axes[0].set(xlim=(0,110),xlabel='Accuracy (%)',title='Five capture-held-out folds: 6,000 endpoints')
    for i,v in enumerate(pooled.accuracy_pct):axes[0].text(v+1,i,f'{v:.2f}',va='center')
    axes[1].barh(pooled.method, pooled.fpr_pct, color='#a24f32')
    axes[1].set(xlim=(0, pooled.fpr_pct.max() + 6), xlabel='False-positive rate (%)',
                title='3,000 benign-category windows')
    for i, value in enumerate(pooled.fpr_pct):
        axes[1].text(value + .35, i, f'{value:.2f}', va='center')
    fig.savefig(out/'validation_results.png', dpi=160)
    plt.close(fig)
    fold_table='| Fold | Fit rows | Validation rows | Test rows | Test windows | Fusion accuracy (%) |\n|---|---:|---:|---:|---:|---:|\n'
    for a in audit:
        acc=float(fusion_folds[fusion_folds.fold.eq(a['fold'])].accuracy_pct.iloc[0])
        fold_table+=f"| {a['fold']} | {a['fit_rows']:,} | {a['validation_rows']:,} | {a['test_rows']:,} | {a['test_windows']:,} | {acc:.2f} |\n"
    unseen_endpoint=merged[merged.unseen_endpoint_pattern]
    selected_hash=pd.util.hash_pandas_object(df[FEATURES],index=False)
    counts=pd.DataFrame({'pattern':selected_hash,'label':df.label}).groupby(['pattern','label']).size().unstack(fill_value=0)
    ambiguous=int((counts.gt(0).sum(axis=1)>1).sum())
    audit_summary={'unseen_full_sequence_windows':len(novel),'unseen_full_sequence_benign':int(novel.label.eq(0).sum()),
                   'unseen_full_sequence_attack':int(novel.label.eq(1).sum()),
                   'unseen_endpoint_windows':len(unseen_endpoint),
                   'ambiguous_row_patterns_with_both_archive_classes':ambiguous,
                   'capture_disjoint_all_folds':True,'oof_unique_targets':not oof.duplicated(['capture','source_row']).any()}
    (out/'pattern_audit.json').write_text(json.dumps(audit_summary,indent=2))
    context_note = (
        'The 20-row RF comparator uses the mean and population standard deviation of each '
        'scaled feature across the same window supplied to the LSTM. It uses a fixed 0.50 cutoff. '
        'Fusion combines the single-row RF and the 20-row LSTM.'
        if 'RF, 20-row summaries' in method_names else
        'This run predates the 20-row RF comparator. Rerun the validator to evaluate it.'
    )
    confusion_table = '| Method | TN | FP | FN | TP |\n|---|---:|---:|---:|---:|\n'
    for row in pooled.itertuples(index=False):
        confusion_table += f'| {row.method} | {row.tn} | {row.fp} | {row.fn} | {row.tp} |\n'
    text=f"""# Actual measured CSV results: five-fold capture-held-out validation

## Dataset and scope

**CIC-Bell-DNS-EXF-2021: 120,000-row stateless CSV subset with archive-category
labels.** Data came from the five user-downloaded archives, not synthetic
generation. This validation reuses the previously selected subset; it is not an
additional independent dataset. It measures classification of capture categories,
not independently verified maliciousness of individual packets.

The subset has 60,000 rows from benign archives and 60,000 from attack archives,
across {manifest['n_captures']} capture files. These are feature-row counts;
they should not be called 120,000 verified malicious/benign query labels.

## Protocol

Whole captures were greedily allocated to five folds while balancing row loads
within each archive class. Each capture is tested exactly once. For every fold,
the largest remaining capture in each class is used for validation; all other
remaining captures are used for fitting. Fitting, validation and test captures
are disjoint. No preprocessing is fitted on test data. This is a grouped
cross-validation robustness experiment, not a fixed 80/20 random query split.

{fold_table}

The 12 native numeric features, 150 RF trees, two 64-unit LSTM layers, dropout .2,
20-query non-overlapping windows, batch size 256, maximum 20 epochs, patience 5,
fusion weights .6/.4 and threshold .75 were fixed before this run. Seed is 42 plus
fold index. RF uses balanced class weights; LSTM now also uses balanced fitting-
fold class weights because fold class proportions differ. Model settings were not
tuned using fold test results. Source/capture identifiers and timestamps are
excluded from inputs. No window crosses capture boundaries.

{context_note}

## Primary measured result

The pooled out-of-fold comparison evaluates **6,000 distinct 20-row window
endpoints**, including 3,000 benign-category and 3,000 attack-category targets.
All methods use the identical targets. These are not 120,000 independent
classification decisions. FPR uses benign-category endpoints, not CDN samples.

{table(pooled)}

{confusion_table}

Fusion confusion counts: TN={int(fusion.tn)}, FP={int(fusion.fp)},
FN={int(fusion.fn)}, TP={int(fusion.tp)}. Fusion fold accuracy ranges from
{fusion_folds.accuracy_pct.min():.2f}% to {fusion_folds.accuracy_pct.max():.2f}%.
Mean fold accuracy is {fusion_folds.accuracy_pct.mean():.2f}% with a sample
standard deviation of {fusion_folds.accuracy_pct.std():.2f} percentage points.
The table pools confusion counts across held-out folds; it is not an unweighted
average of displayed fold percentages. All CSV metrics retain full precision.

## Exact-pattern audit

Only {len(unseen_endpoint):,} out-of-fold endpoints have an individual native
12-feature vector absent from that fold's fitting rows. This subset has
{int(unseen_endpoint.label.eq(0).sum()):,} benign-category and
{int(unseen_endpoint.label.eq(1).sum()):,} attack-category targets. See
unseen_pattern_results.csv; an absent class cannot support a recall/FPR claim.

For a stronger contextual check, we hashed each complete 20-row feature sequence,
excluding labels, timestamps and source identifiers. {len(novel):,} of 6,000
test windows were absent as exact ordered sequences from the respective fitting
captures: {int(novel.label.eq(0).sum()):,} benign-category and
{int(novel.label.eq(1).sum()):,} attack-category windows. Exact-sequence novelty
does not imply new domains or independence of constituent feature patterns.

{table(pd.DataFrame(novel_rows)) if novel_rows else 'No sequence-novel targets were available.'}

Across the selected subset, {ambiguous:,} distinct native row-feature patterns
appear with both archive-category labels. This is further reason not to equate
archive membership with individual-packet attack truth.

## Wording supported by this run

We evaluated a 120,000-row stateless-feature subset of CIC-Bell-DNS-EXF-2021 using
five capture-held-out folds. Labels were inferred from archive categories rather
than independently verified per-packet annotations. Using 12 native features and
20-row non-overlapping windows, RF-LSTM fusion achieved {fusion.accuracy_pct:.2f}%
pooled accuracy, precision {fusion.precision:.4f}, recall {fusion.recall:.4f},
F1 {fusion.f1:.4f}, and {fusion.fpr_pct:.2f}% benign-category false-positive rate
across 6,000 held-out window endpoints. These results describe this feature and
archive-category benchmark. Repeated patterns, homogeneous class windows and the
limited number of captures constrain conclusions about real deployment.

## What remains unverified

The CSVs omit raw FQDNs, source IPs and paired query/response sizes. This benchmark
measures only the CSV classifiers. See [packet-level prototype measurements](../SEVEN_FEATURE_VALIDATION.md)
for the supplementary PCAP, CDN and passive live observations in the paper.
Scenario labels, small cohorts and the brief live observation limit that evidence.

## Reproduction and audit

Run `python validate_real.py --archives-dir PATH_TO_ARCHIVES`, then
`python report_validation.py` from the project directory. Pass the same custom
`--output` directory to both commands when applicable.
capture_folds.json, fold_audit.json and fold_results.csv record splits,
counts and measurements. out_of_fold_predictions.csv records every decision;
each fold directory retains models, preprocessors and training history.
predictions_with_pattern_audit.csv and pattern_audit.json record novelty checks.
The input dataset SHA-256 is stored in manifest.json. Earlier single-split and
synthetic outputs remain separate.
"""
    (out/'ACTUAL_RESULTS.md').write_text(text,encoding='utf-8')
    print(table(pooled));print(json.dumps(audit_summary,indent=2));print(out/'ACTUAL_RESULTS.md')


if __name__=='__main__':main()
