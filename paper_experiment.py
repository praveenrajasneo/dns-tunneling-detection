"""Reproducible paper-sized benchmark; reference values never replace measurements.

python paper_experiment.py --synthetic --skip-lstm
python paper_experiment.py --dataset data/original.csv --cdn data/cdn.csv

Real input must contain domain, binary label and the seven FEATURE_NAMES columns.
Temporal/response features must be derived from original traffic, not wall-clock
CSV loading time. Ordered per-source sequences are required for meaningful LSTM
results; the paper does not specify its sequence partition protocol.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from dataset import generate_synthetic_dataset, load_generic_csv
from features import FEATURE_NAMES
from evaluate import evaluate_classifier, entropy_threshold_classifier, rule_based_classifier

REFERENCE = [
    ("Entropy Threshold", 87.4, .86, .88, 9.8),
    ("Rule-Based Multi-Feature", 91.2, .91, .93, 6.1),
    ("Isolation Forest", 90.5, .90, .91, 7.3),
    ("Random Forest", 94.6, .95, .94, 4.3),
    ("LSTM", 93.1, .93, .92, 5.2),
    ("RF+LSTM+Fusion", 97.8, .98, .97, 1.4),
]


def real_features(path):
    header = pd.read_csv(path, nrows=0)
    missing = set(["domain", "label"] + FEATURE_NAMES) - set(header.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}. Export original traffic features first.")
    return load_generic_csv(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset")
    source.add_argument("--synthetic", action="store_true")
    parser.add_argument("--cdn", help="Separate 15,000 benign CDN feature rows")
    parser.add_argument("--skip-lstm", action="store_true")
    parser.add_argument("--output", default="output/paper_experiment")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    random.seed(42)
    np.random.seed(42)
    df = generate_synthetic_dataset(60000, 60000) if args.synthetic else real_features(args.dataset)
    counts = df.label.value_counts().to_dict()
    if len(df) != 120000 or counts != {0: 60000, 1: 60000}:
        raise ValueError(f"Paper requires 60,000 rows per class; got {counts}")
    cdn = real_features(args.cdn) if args.cdn else None
    if cdn is not None and (len(cdn) != 15000 or not cdn.label.eq(0).all()):
        raise ValueError("CDN set must contain exactly 15,000 benign rows")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "dataset.csv", index=False)
    train, test = train_test_split(np.arange(len(df)), test_size=.2, stratify=df.label, random_state=42)
    # Sort by original row order after partitioning. Windows stay within each
    # partition, but chronology/source boundaries still require original metadata.
    train, test = np.sort(train), np.sort(test)
    np.savez(out / "split_indices.npz", train=train, test=test)
    X = df[FEATURE_NAMES].to_numpy(dtype=np.float32)
    y = df.label.to_numpy(dtype=int)
    Xtr, Xte, ytr, yte = X[train], X[test], y[train], y[test]
    rows = []
    predictions = pd.DataFrame({"row_index": test, "label": yte})
    cdnX = None if cdn is None else cdn[FEATURE_NAMES].to_numpy(dtype=np.float32)

    def record(name, pred, prob, cdn_pred=None, offset=0):
        result = evaluate_classifier(yte[offset:], pred, prob, name)
        result["Test FPR (%)"] = result.pop("FPR (%)")
        result["CDN FPR (%)"] = None if cdn_pred is None else float(np.mean(cdn_pred) * 100)
        rows.append(result)
        predictions[name] = np.r_[np.full(offset, np.nan), pred]

    record("Entropy Threshold", entropy_threshold_classifier(Xte), Xte[:, 1],
           None if cdnX is None else entropy_threshold_classifier(cdnX))
    record("Rule-Based Multi-Feature", rule_based_classifier(Xte), None,
           None if cdnX is None else rule_based_classifier(cdnX))
    isolation = IsolationForest(n_estimators=150, random_state=42, n_jobs=-1)
    isolation.fit(Xtr[ytr == 0])
    record("Isolation Forest", (isolation.predict(Xte) == -1).astype(int), -isolation.score_samples(Xte),
           None if cdnX is None else (isolation.predict(cdnX) == -1).astype(int))
    rf = RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1)
    start = time.perf_counter()
    rf.fit(Xtr, ytr)
    rf_seconds = time.perf_counter() - start
    with (out / "random_forest_raw_features.pkl").open("wb") as stream:
        pickle.dump(rf, stream)
    prob = rf.predict_proba(Xte)[:, 1]
    record("Random Forest", (prob >= .5).astype(int), prob,
           None if cdnX is None else rf.predict(cdnX))
    cv = cross_val_score(rf, Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="accuracy")
    pd.DataFrame({"feature": FEATURE_NAMES, "measured_importance": rf.feature_importances_}).to_csv(out / "feature_importance.csv", index=False)
    limitations = ["Paper CDN FPR definition conflicts with its zero false-positive claim.",
                  "LSTM windows use retained row order; source/session-safe sequence partitioning is unspecified in paper.",
                  "Five-fold cross-validation currently covers RF only; full hybrid CV, ablations, McNemar and four-hour live test remain outstanding."]
    if args.synthetic:
        limitations.append("Synthetic demonstration only: not CIC-Bell-DNS-2021; temporal feature unavailable.")
    if cdn is None:
        limitations.append("CDN FPR unmeasured: original 15,000 CDN samples unavailable.")
    if not args.skip_lstm:
        import tensorflow as tf
        import classifiers
        tf.keras.utils.set_random_seed(42)
        classifiers.LSTM_MODEL_PATH = str(out / "lstm_model.keras")
        # Validation partition is entirely inside the training partition.
        cutoff = int(len(Xtr) * .9)
        scaler = StandardScaler().fit(Xtr[:cutoff])
        with (out / "lstm_scaler.pkl").open("wb") as stream:
            pickle.dump(scaler, stream)
        scaled = scaler.transform(Xtr)
        start = time.perf_counter()
        model = classifiers.train_lstm(scaled[:cutoff], ytr[:cutoff], scaled[cutoff:], ytr[cutoff:], epochs=20, batch_size=256)
        lstm_seconds = time.perf_counter() - start
        history = {key: [float(value) for value in values] for key, values in model.history.history.items()}
        (out / "lstm_training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        training = {"epochs_completed": len(history["loss"]), "maximum_epochs": 20,
                    "n_fit_rows": cutoff, "n_validation_rows": len(Xtr) - cutoff,
                    "n_test_windows": len(Xte) - classifiers.SEQUENCE_LEN + 1,
                    "training_seconds": lstm_seconds,
                    "best_validation_loss": min(history["val_loss"]),
                    "best_validation_accuracy": max(history["val_accuracy"]),
                    "rf_input": "raw seven features", "lstm_input": "lstm_scaler.pkl then columns 0,1,4,5"}
        (out / "lstm_training_summary.json").write_text(json.dumps(training, indent=2), encoding="utf-8")
        seq, _ = classifiers._make_sequences(scaler.transform(Xte), yte)
        lp = model.predict(seq, verbose=0).ravel()
        offset = classifiers.SEQUENCE_LEN - 1
        record("LSTM", (lp >= .5).astype(int), lp, offset=offset)
        fused = .6 * prob[offset:] + .4 * lp
        record("RF+LSTM+Fusion", (fused >= .75).astype(int), fused, offset=offset)
        limitations.append("Hybrid results measure classifier fusion; full whitelist/rule-gated pipeline and CDN LSTM sequences require separate evaluation.")
    else:
        limitations.append("LSTM and hybrid metrics unavailable because --skip-lstm was selected.")
    pd.DataFrame(rows).to_csv(out / "measured_results.csv", index=False)
    pd.DataFrame(REFERENCE, columns=["Method", "Paper accuracy (%)", "Paper precision", "Paper recall", "Paper CDN FPR (%)"]).to_csv(out / "paper_reference_ONLY.csv", index=False)
    predictions.to_csv(out / "test_predictions.csv", index=False)
    manifest = {"source": "synthetic" if args.synthetic else str(Path(args.dataset).resolve()),
                "dataset_sha256": hashlib.sha256((out / "dataset.csv").read_bytes()).hexdigest(),
                "seed": 42, "n_total": len(df), "n_normal": counts[0], "n_tunnel": counts[1],
                "n_train": len(train), "n_test": len(test), "rf_training_seconds": rf_seconds,
                "rf_cv_accuracy": cv.tolist(), "limitations": limitations}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nOutputs:", out.resolve())
    print("\n".join(limitations))


if __name__ == "__main__":
    main()
