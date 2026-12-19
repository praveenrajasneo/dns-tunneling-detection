"""
Evaluation & Benchmarking Script
Compares all detection methods from the paper's Table 6.1:
  1. Entropy threshold only
  2. Rule-based multi-feature
  3. Random Forest (standalone)
  4. LSTM standalone (if available)
  5. RF + LSTM + Fusion (proposed)

Usage:
    python evaluate.py
    python evaluate.py --dataset path/to/dataset.csv
    python evaluate.py --n 20000
"""

import os, sys, argparse, logging
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)


def entropy_threshold_classifier(X, threshold=4.5):
    """Baseline: classify purely by Shannon entropy (f2, index 1)."""
    return (X[:, 1] > threshold).astype(int)


def rule_based_classifier(X, min_score=2):
    """Baseline: rule-based scoring — escalate if ≥2 conditions triggered."""
    thresholds = [50, 4.5, 5, 15.0, 0.40, 0.5, 8.0]
    scores = np.sum(X > thresholds, axis=1)
    return (scores >= min_score).astype(int)


def evaluate_classifier(y_true, y_pred, y_proba=None, name=""):
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                  f1_score, confusion_matrix, roc_auc_score)
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    cm   = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr  = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    auc  = roc_auc_score(y_true, y_proba) if y_proba is not None else None

    return {
        "Method": name,
        "Accuracy": round(acc * 100, 2),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "FPR (%)": round(fpr * 100, 2),
        "AUC": round(auc, 4) if auc else "N/A",
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def main():
    parser = argparse.ArgumentParser(description="DNS Tunneling Detector — Evaluation")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--n", type=int, default=120000,
                        help="Synthetic samples (default: 120000)")
    args = parser.parse_args()

    from dataset import load_dataset, train_test_split_df
    from classifiers import (load_random_forest, models_exist, rf_predict_proba,
                              fuse_decisions)
    from features import FEATURE_NAMES

    # ── Load data ────────────────────────────────────────────
    df = load_dataset(path=args.dataset, n_synthetic=args.n)
    logger.info("Loaded %d samples  (normal=%d, tunnel=%d)",
                len(df), (df['label']==0).sum(), (df['label']==1).sum())

    _, X_test, _, y_test = train_test_split_df(df, test_size=0.2)
    logger.info("Evaluating on %d test samples", len(X_test))

    results = []

    # ── Method 1: Entropy threshold ──────────────────────────
    y_pred = entropy_threshold_classifier(X_test)
    y_proba = X_test[:, 1] / 6.0  # normalize entropy as pseudo-probability
    results.append(evaluate_classifier(y_test, y_pred, y_proba,
                                       "Entropy Threshold Only"))

    # ── Method 2: Rule-based multi-feature ───────────────────
    y_pred = rule_based_classifier(X_test)
    rule_scores = np.sum(X_test > [50, 4.5, 5, 15.0, 0.40, 0.5, 8.0], axis=1)
    y_proba = rule_scores / 7.0
    results.append(evaluate_classifier(y_test, y_pred, y_proba,
                                       "Rule-Based Multi-Feature"))

    # ── Method 3: Random Forest standalone ───────────────────
    if not models_exist():
        logger.error("No trained RF model. Run train.py first.")
        sys.exit(1)

    rf, scaler = load_random_forest()
    X_scaled = scaler.transform(X_test)
    y_pred_rf = rf.predict(X_scaled)
    y_proba_rf = rf.predict_proba(X_scaled)[:, 1]
    results.append(evaluate_classifier(y_test, y_pred_rf, y_proba_rf,
                                       "Random Forest (standalone)"))

    # ── Method 4: LSTM standalone (if available) ─────────────
    from classifiers import lstm_exists
    y_proba_lstm = None
    if lstm_exists():
        try:
            from classifiers import load_lstm
            from classifiers import SEQUENCE_LEN, LSTM_FEATURES
            lstm = load_lstm()
            feat_indices = [0, 1, 4, 5]
            X_sel = X_scaled[:, feat_indices]
            # Build sequences
            X_seq, y_seq = [], []
            for i in range(len(X_sel) - SEQUENCE_LEN + 1):
                X_seq.append(X_sel[i:i+SEQUENCE_LEN])
                y_seq.append(y_test[i+SEQUENCE_LEN-1])
            if X_seq:
                X_seq = np.array(X_seq, dtype=np.float32)
                y_seq = np.array(y_seq)
                y_proba_lstm = lstm.predict(X_seq, verbose=0).flatten()
                y_pred_lstm = (y_proba_lstm >= 0.5).astype(int)
                results.append(evaluate_classifier(y_seq, y_pred_lstm, y_proba_lstm,
                                                   "LSTM (standalone)"))
        except Exception as e:
            logger.warning("LSTM evaluation failed: %s", e)

    # ── Method 5: Proposed RF+LSTM+Fusion ────────────────────
    # Use RF proba as both P1 and P2 if no LSTM
    if y_proba_lstm is not None:
        # fuse RF and LSTM probas (align lengths via truncation)
        n = min(len(y_proba_rf), len(y_proba_lstm))
        y_fused = 0.6 * y_proba_rf[-n:] + 0.4 * y_proba_lstm
        y_fused_pred = (y_fused >= 0.75).astype(int)
        results.append(evaluate_classifier(y_test[-n:], y_fused_pred, y_fused,
                                           "Proposed: RF+LSTM+Fusion"))
    else:
        # RF-only fusion (with slight conservative threshold adjustment)
        y_fused = y_proba_rf
        y_fused_pred = (y_fused >= 0.60).astype(int)
        results.append(evaluate_classifier(y_test, y_fused_pred, y_fused,
                                           "Proposed: RF+Fusion (no LSTM)"))

    # ── Print comparison table ────────────────────────────────
    df_results = pd.DataFrame(results)
    df_results = df_results.set_index("Method")

    print("\n" + "═" * 90)
    print("  Performance Comparison — All Detection Methods")
    print("═" * 90)
    print(df_results[["Accuracy", "Precision", "Recall", "F1-Score", "FPR (%)", "AUC"]].to_string())
    print("═" * 90)

    # Confusion matrices
    print("\nConfusion Matrices:")
    print(df_results[["TP", "FP", "TN", "FN"]].to_string())
    print()

    # Save
    out_path = os.path.join(os.path.dirname(__file__), "data", "evaluation_results.csv")
    df_results.to_csv(out_path)
    logger.info("Results saved to %s", out_path)


if __name__ == "__main__":
    main()
