# Synthetic experiment: measured results and paper replacement text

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
It ran for 20 epochs (maximum 20), with batch size 256
and early stopping patience 5. Scaling was fitted on LSTM fitting rows only.
Classifier probabilities were fused with weights 0.6 RF and 0.4 LSTM, using
0.75 as the positive classification threshold.

## Results on identical test targets

The first 19 test rows provide the initial sequence context and have no complete
LSTM prediction. All methods below are compared on the same 23,981
remaining targets. The full per-method results are in measured_results.csv.

| Method | Accuracy (%) | Precision | Recall | Test FPR (%) |
|---|---:|---:|---:|---:|
| Entropy Threshold | 64.32 | 1.0000 | 0.2863 | 0.00 |
| Rule-Based Multi-Feature | 81.65 | 0.7592 | 0.9271 | 29.40 |
| Isolation Forest | 85.01 | 0.7693 | 1.0000 | 29.98 |
| Random Forest | 100.00 | 1.0000 | 1.0000 | 0.00 |
| LSTM | 100.00 | 1.0000 | 1.0000 | 0.00 |
| RF+LSTM+Fusion | 100.00 | 1.0000 | 1.0000 | 0.00 |


LSTM training took 194.44 seconds locally. Its best
validation loss was 0.000009, and highest validation
accuracy was 100.00%. These two best
values may occur at different epochs. RF training took
1.10 seconds. These are local measurements,
not the paper's hardware timing claims.

## Replacement abstract wording

We implement a DNS tunneling detection prototype combining seven traffic-feature
slots, a CDN whitelist, rule-based prescreening, Random Forest and LSTM classifiers,
and weighted probability fusion. We evaluate the classifiers using 120,000
synthetic DNS query examples with balanced classes and an 80/20 stratified split.
On 23,981 synthetic test windows, the combined classifier
achieved 100.00% accuracy, precision 1.0000,
recall 1.0000, and a benign-test false-positive rate of
0.00%. These synthetic results assess implementation
behavior and do not establish real-traffic detection performance.

## Replacement discussion and conclusion wording

The synthetic generator creates readily separable lexical patterns. Accordingly,
high classifier scores should be interpreted as performance on generated patterns
and cannot support claims of equivalent accuracy on enterprise DNS traffic.
Synthetic rows have no authentic chronology or source sessions; LSTM windows are
formed from retained row order after splitting. Temporal score f6 is unavailable
and fixed to zero, while response ratios derive from generated response lengths.
The evaluation therefore does not establish low-rate tunneling detection.
Of the 24,000 test rows, 6,707 have domain strings also present in the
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
