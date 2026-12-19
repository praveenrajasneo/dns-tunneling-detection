# Actual measured CSV results: five-fold capture-held-out validation

## Dataset and scope

**CIC-Bell-DNS-EXF-2021: 120,000-row stateless CSV subset with archive-category
labels.** Data came from the five user-downloaded archives, not synthetic
generation. This validation reuses the previously selected subset; it is not an
additional independent dataset. It measures classification of capture categories,
not independently verified maliciousness of individual packets.

The subset has 60,000 rows from benign archives and 60,000 from attack archives,
across 18 capture files. These are feature-row counts;
they should not be called 120,000 verified malicious/benign query labels.

## Protocol

Whole captures were greedily allocated to five folds while balancing row loads
within each archive class. Each capture is tested exactly once. For every fold,
the largest remaining capture in each class is used for validation; all other
remaining captures are used for fitting. Fitting, validation and test captures
are disjoint. No preprocessing is fitted on test data. This is a grouped
cross-validation robustness experiment, not a fixed 80/20 random query split.

| Fold | Fit rows | Validation rows | Test rows | Test windows | Fusion accuracy (%) |
|---|---:|---:|---:|---:|---:|
| 1 | 72,420 | 21,620 | 25,960 | 1,298 | 99.77 |
| 2 | 72,280 | 24,400 | 23,320 | 1,166 | 99.83 |
| 3 | 73,480 | 24,400 | 22,120 | 1,106 | 99.55 |
| 4 | 73,440 | 24,400 | 22,160 | 1,108 | 99.82 |
| 5 | 69,160 | 24,400 | 26,440 | 1,322 | 100.00 |


The 12 native numeric features, 150 RF trees, two 64-unit LSTM layers, dropout .2,
20-query non-overlapping windows, batch size 256, maximum 20 epochs, patience 5,
fusion weights .6/.4 and threshold .75 were fixed before this run. Seed is 42 plus
fold index. RF uses balanced class weights; LSTM now also uses balanced fitting-
fold class weights because fold class proportions differ. Model settings were not
tuned using fold test results. Source/capture identifiers and timestamps are
excluded from inputs. No window crosses capture boundaries.

The 20-row RF comparator uses the mean and population standard deviation of each scaled feature across the same window supplied to the LSTM. It uses a fixed 0.50 cutoff. Fusion combines the single-row RF and the 20-row LSTM.

## Primary measured result

The pooled out-of-fold comparison evaluates **6,000 distinct 20-row window
endpoints**, including 3,000 benign-category and 3,000 attack-category targets.
All methods use the identical targets. These are not 120,000 independent
classification decisions. FPR uses benign-category endpoints, not CDN samples.

| Method | Accuracy (%) | Precision | Recall | F1 | Benign-category FPR (%) |
|---|---:|---:|---:|---:|---:|
| Entropy | 50.00 | N/A | 0.0000 | 0.0000 | 0.00 |
| Four-feature rules | 60.55 | 0.7196 | 0.3457 | 0.4670 | 13.47 |
| Isolation Forest | 47.07 | 0.4007 | 0.1183 | 0.1827 | 17.70 |
| Random Forest | 80.63 | 0.7208 | 1.0000 | 0.8378 | 38.73 |
| RF, 20-row summaries | 99.72 | 0.9950 | 0.9993 | 0.9972 | 0.50 |
| LSTM | 99.75 | 0.9963 | 0.9987 | 0.9975 | 0.37 |
| RF+LSTM fusion | 99.80 | 0.9983 | 0.9977 | 0.9980 | 0.17 |


| Method | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Entropy | 3000 | 0 | 3000 | 0 |
| Four-feature rules | 2596 | 404 | 1963 | 1037 |
| Isolation Forest | 2469 | 531 | 2645 | 355 |
| Random Forest | 1838 | 1162 | 0 | 3000 |
| RF, 20-row summaries | 2985 | 15 | 2 | 2998 |
| LSTM | 2989 | 11 | 4 | 2996 |
| RF+LSTM fusion | 2995 | 5 | 7 | 2993 |


Fusion confusion counts: TN=2995, FP=5,
FN=7, TP=2993. Fusion fold accuracy ranges from
99.55% to 100.00%.
Mean fold accuracy is 99.79% with a sample
standard deviation of 0.16 percentage points.
The table pools confusion counts across held-out folds; it is not an unweighted
average of displayed fold percentages. All CSV metrics retain full precision.

## Exact-pattern audit

Only 306 out-of-fold endpoints have an individual native
12-feature vector absent from that fold's fitting rows. This subset has
305 benign-category and
1 attack-category targets. See
unseen_pattern_results.csv; an absent class cannot support a recall/FPR claim.

For a stronger contextual check, we hashed each complete 20-row feature sequence,
excluding labels, timestamps and source identifiers. 5,244 of 6,000
test windows were absent as exact ordered sequences from the respective fitting
captures: 3,000 benign-category and
2,244 attack-category windows. Exact-sequence novelty
does not imply new domains or independence of constituent feature patterns.

| Method | Accuracy (%) | Precision | Recall | F1 | Benign-category FPR (%) |
|---|---:|---:|---:|---:|---:|
| Entropy | 57.21 | N/A | 0.0000 | 0.0000 | 0.00 |
| Four-feature rules | 64.13 | 0.6550 | 0.3418 | 0.4492 | 13.47 |
| Isolation Forest | 53.13 | 0.3738 | 0.1413 | 0.2050 | 17.70 |
| Random Forest | 77.84 | 0.6588 | 1.0000 | 0.7943 | 38.73 |
| RF, 20-row summaries | 99.68 | 0.9934 | 0.9991 | 0.9962 | 0.50 |
| LSTM | 99.71 | 0.9951 | 0.9982 | 0.9967 | 0.37 |
| RF+LSTM fusion | 99.77 | 0.9978 | 0.9969 | 0.9973 | 0.17 |


Across the selected subset, 40 distinct native row-feature patterns
appear with both archive-category labels. This is further reason not to equate
archive membership with individual-packet attack truth.

## Wording supported by this run

We evaluated a 120,000-row stateless-feature subset of CIC-Bell-DNS-EXF-2021 using
five capture-held-out folds. Labels were inferred from archive categories rather
than independently verified per-packet annotations. Using 12 native features and
20-row non-overlapping windows, RF-LSTM fusion achieved 99.80%
pooled accuracy, precision 0.9983, recall 0.9977,
F1 0.9980, and 0.17% benign-category false-positive rate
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
