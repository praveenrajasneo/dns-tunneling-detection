"""
Training Pipeline
Usage:
    python train.py                         # synthetic data
    python train.py --dataset path/to.csv  # real dataset
    python train.py --skip-lstm            # RF only (faster)
    python train.py --epochs 30 --n 40000  # custom params
"""

import argparse
import logging
import json
import os
import sys
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from dataset import load_dataset, train_test_split_df
from classifiers import (
    train_random_forest, train_lstm, save_meta,
    rf_predict_proba, load_random_forest, fuse_decisions,
)
from features import FEATURE_NAMES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def evaluate_rf(rf, scaler, X_test, y_test):
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, confusion_matrix, roc_auc_score,
    )
    import pickle

    X_scaled = scaler.transform(X_test)
    y_pred = rf.predict(X_scaled)
    y_proba = rf.predict_proba(X_scaled)[:, 1]

    acc   = accuracy_score(y_test, y_pred)
    prec  = precision_score(y_test, y_pred, zero_division=0)
    rec   = recall_score(y_test, y_pred, zero_division=0)
    f1    = f1_score(y_test, y_pred, zero_division=0)
    auc   = roc_auc_score(y_test, y_proba)
    cm    = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    logger.info("── Random Forest Metrics ──────────────────")
    logger.info("  Accuracy : %.4f", acc)
    logger.info("  Precision: %.4f", prec)
    logger.info("  Recall   : %.4f", rec)
    logger.info("  F1-Score : %.4f", f1)
    logger.info("  ROC-AUC  : %.4f", auc)
    logger.info("  FPR      : %.4f (%.2f%%)", fpr, fpr * 100)
    logger.info("  Confusion Matrix:")
    logger.info("    TN=%d  FP=%d", tn, fp)
    logger.info("    FN=%d  TP=%d", fn, tp)

    return {"accuracy": acc, "precision": prec, "recall": rec,
            "f1": f1, "auc": auc, "fpr": fpr,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def print_feature_importance(rf, scaler):
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    logger.info("── Feature Importances ────────────────────")
    for i, idx in enumerate(indices):
        logger.info("  %d. %s: %.4f", i + 1, FEATURE_NAMES[idx], importances[idx])


def main():
    parser = argparse.ArgumentParser(description="DNS Tunneling Detector — Training")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Path to CSV dataset (CIC-Bell-DNS-2021 or generic)")
    parser.add_argument("--n", type=int, default=120000,
                        help="Synthetic samples if no dataset provided (default: 120000)")
    parser.add_argument("--epochs", type=int, default=20,
                        help="LSTM training epochs (default: 20)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-estimators", type=int, default=150,
                        help="Random Forest trees (default: 150)")
    parser.add_argument("--skip-lstm", action="store_true",
                        help="Skip LSTM training (faster)")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    logger.info("═" * 55)
    logger.info("  DNS Tunneling Detector — Training Pipeline")
    logger.info("═" * 55)

    # 1. Load data
    df = load_dataset(path=args.dataset, n_synthetic=args.n)
    logger.info("Dataset: %d total samples  (normal=%d, tunnel=%d)",
                len(df), (df["label"] == 0).sum(), (df["label"] == 1).sum())

    # 2. Train/test split
    X_train, X_test, y_train, y_test = train_test_split_df(df, test_size=args.test_size)
    logger.info("Train: %d  |  Test: %d", len(X_train), len(X_test))

    # 3. Random Forest
    logger.info("Training Random Forest (%d trees)…", args.n_estimators)
    rf, scaler = train_random_forest(X_train, y_train, n_estimators=args.n_estimators)
    rf_metrics = evaluate_rf(rf, scaler, X_test, y_test)
    print_feature_importance(rf, scaler)

    # 4. LSTM
    lstm_metrics = None
    if not args.skip_lstm:
        logger.info("Training LSTM (epochs=%d, batch=%d)…", args.epochs, args.batch_size)
        try:
            val_split = int(len(X_train) * 0.9)
            X_tr, X_val = X_train[:val_split], X_train[val_split:]
            y_tr, y_val = y_train[:val_split], y_train[val_split:]
            lstm = train_lstm(scaler.transform(X_tr), y_tr, scaler.transform(X_val), y_val,
                              epochs=args.epochs, batch_size=args.batch_size)
            logger.info("LSTM training complete.")
        except ImportError:
            logger.warning("TensorFlow not installed — skipping LSTM training.")

    # 5. Save metadata
    meta = {
        "n_train": int(len(X_train)),
        "n_test":  int(len(X_test)),
        "n_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "rf_metrics": rf_metrics,
        "lstm_metrics": lstm_metrics,
        "dataset": args.dataset or "synthetic",
        "n_estimators": args.n_estimators,
        "sequence_len": 20,
    }
    save_meta(meta)
    logger.info("Metadata saved.")

    logger.info("═" * 55)
    logger.info("  Training complete!")
    logger.info("  RF Accuracy: %.2f%%  |  FPR: %.2f%%",
                rf_metrics["accuracy"] * 100, rf_metrics["fpr"] * 100)
    logger.info("═" * 55)


if __name__ == "__main__":
    main()
