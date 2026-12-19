"""
Machine Learning Classifiers
- Random Forest (sklearn) — static feature classification
- LSTM (TensorFlow/Keras) — sequential temporal classification
- Model persistence (save/load)
- Training pipeline on CIC-Bell-DNS-2021 or synthetic data
"""

import os
import json
import logging
import numpy as np
from typing import Tuple, Optional, List

logger = logging.getLogger(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
RF_MODEL_PATH  = os.path.join(MODEL_DIR, "random_forest.pkl")
LSTM_MODEL_PATH = os.path.join(MODEL_DIR, "lstm_model.keras")
SCALER_PATH    = os.path.join(MODEL_DIR, "scaler.pkl")
META_PATH      = os.path.join(MODEL_DIR, "meta.json")

os.makedirs(MODEL_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# Random Forest
# ─────────────────────────────────────────────

def train_random_forest(X_train: np.ndarray, y_train: np.ndarray,
                        n_estimators: int = 150) -> object:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    import pickle

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_scaled, y_train)

    with open(RF_MODEL_PATH, "wb") as f:
        pickle.dump(rf, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    logger.info("Random Forest trained and saved.")
    return rf, scaler


def load_random_forest() -> Tuple[object, object]:
    import pickle
    with open(RF_MODEL_PATH, "rb") as f:
        rf = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return rf, scaler


def rf_predict_proba(rf, scaler, feature_vector: List[float]) -> float:
    """Return P(tunneling) from Random Forest."""
    X = np.array(feature_vector).reshape(1, -1)
    X_scaled = scaler.transform(X)
    prob = rf.predict_proba(X_scaled)[0]
    # Class index 1 = tunneling
    return float(prob[1]) if len(prob) > 1 else float(prob[0])


# ─────────────────────────────────────────────
# LSTM
# ─────────────────────────────────────────────

SEQUENCE_LEN = 20   # queries per window
LSTM_FEATURES = 4   # f1, f2, f5, f6


def build_lstm(sequence_len: int = SEQUENCE_LEN,
               n_features: int = LSTM_FEATURES) -> object:
    """Build and return an uncompiled LSTM model."""
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization

    model = Sequential([
        LSTM(64, input_shape=(sequence_len, n_features),
             return_sequences=True),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation="relu"),
        BatchNormalization(),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _make_sequences(X: np.ndarray, y: np.ndarray,
                    seq_len: int = SEQUENCE_LEN,
                    feat_indices: List[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert flat feature matrix into overlapping windows of length seq_len.
    Uses a stride of 1 for maximum data utilisation.
    """
    if feat_indices is None:
        feat_indices = [0, 1, 4, 5]  # f1, f2, f5, f6 (0-indexed)

    X_sel = X[:, feat_indices]
    X_seq, y_seq = [], []

    for i in range(len(X_sel) - seq_len + 1):
        X_seq.append(X_sel[i: i + seq_len])
        y_seq.append(y[i + seq_len - 1])

    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32)


def train_lstm(X_train: np.ndarray, y_train: np.ndarray,
               X_val: np.ndarray = None, y_val: np.ndarray = None,
               epochs: int = 20, batch_size: int = 256) -> object:
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

    X_seq, y_seq = _make_sequences(X_train, y_train)

    model = build_lstm()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ModelCheckpoint(LSTM_MODEL_PATH, save_best_only=True,
                        monitor="val_loss"),
    ]

    validation_data = None
    if X_val is not None and y_val is not None and len(X_val) >= SEQUENCE_LEN:
        X_val_seq, y_val_seq = _make_sequences(X_val, y_val)
        validation_data = (X_val_seq, y_val_seq)

    model.fit(
        X_seq, y_seq,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=validation_data,
        callbacks=callbacks,
        verbose=2,
    )

    model.save(LSTM_MODEL_PATH)
    logger.info("LSTM model trained and saved.")
    return model


def load_lstm() -> object:
    from tensorflow.keras.models import load_model
    return load_model(LSTM_MODEL_PATH)


# ─────────────────────────────────────────────
# Sequential buffer for per-IP LSTM inference
# ─────────────────────────────────────────────

_ip_buffers: dict = {}


def lstm_predict_realtime(lstm_model, scaler,
                          feature_vector: List[float],
                          src_ip: str = "0.0.0.0", buffers=None) -> float:
    """
    Maintain a per-IP sliding window of SEQUENCE_LEN queries.
    Returns P(tunneling) once the window is full, else returns 0.0.
    """
    feat_indices = [0, 1, 4, 5]  # f1, f2, f5, f6
    selected = [feature_vector[i] for i in feat_indices]

    store = _ip_buffers if buffers is None else buffers
    buf = store.setdefault(src_ip, [])
    buf.append(selected)

    if len(buf) > SEQUENCE_LEN:
        buf.pop(0)

    if len(buf) < SEQUENCE_LEN:
        return 0.0

    # Scale using the same scaler (transform only the 4 selected features)
    # Build a zero-padded full vector for scaler, then extract columns
    full_buf = []
    for row in buf:
        # reconstruct full 7-feature vector (pad missing with 0)
        fv = [0.0] * 7
        for idx, fi in enumerate(feat_indices):
            fv[fi] = row[idx]
        full_buf.append(fv)

    scaled = scaler.transform(np.array(full_buf))
    selected_scaled = scaled[:, feat_indices]

    X = np.array(selected_scaled, dtype=np.float32).reshape(1, SEQUENCE_LEN, 4)
    prob = float(lstm_model.predict(X, verbose=0)[0][0])
    return prob


# ─────────────────────────────────────────────
# Decision Fusion
# ─────────────────────────────────────────────

def fuse_decisions(p_rf: float,
                   p_lstm: float,
                   threshold: float = 0.75,
                   w_rf: float = 0.6,
                   w_lstm: float = 0.4) -> Tuple[str, float]:
    """
    Weighted voting fusion of RF and LSTM probabilities.

    Returns:
        label      — 'HIGH RISK' | 'MEDIUM RISK' | 'LOW RISK'
        confidence — fused probability score
    """
    score = w_rf * p_rf + w_lstm * p_lstm
    score = round(min(max(score, 0.0), 1.0), 4)

    if score >= threshold:
        label = "HIGH RISK"
    elif score >= 0.35:
        label = "MEDIUM RISK"
    else:
        label = "LOW RISK"

    return label, score


# ─────────────────────────────────────────────
# Metadata save/load
# ─────────────────────────────────────────────

def save_meta(info: dict):
    with open(META_PATH, "w") as f:
        json.dump(info, f, indent=2)


def load_meta() -> dict:
    if not os.path.isfile(META_PATH):
        return {}
    with open(META_PATH) as f:
        return json.load(f)


def models_exist() -> bool:
    return os.path.isfile(RF_MODEL_PATH) and os.path.isfile(SCALER_PATH)


def lstm_exists() -> bool:
    return os.path.isfile(LSTM_MODEL_PATH)
