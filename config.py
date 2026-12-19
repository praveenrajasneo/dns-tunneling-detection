"""
Centralized Configuration
All tunable parameters in one place.
Override via environment variables or a config.json file.
"""

import os
import json
import logging

logger = logging.getLogger(__name__)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, "models")
DATA_DIR   = os.path.join(BASE_DIR, "data")
LOG_DIR    = os.path.join(BASE_DIR, "logs")
CONFIG_FILE = os.path.join(BASE_DIR, "config.json")

for _d in (MODEL_DIR, DATA_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)

# ── Detection thresholds ────────────────────────────────────────
FUSION_THRESHOLD     = float(os.getenv("DNS_FUSION_THRESHOLD",  "0.75"))
RULE_ESCALATION_MIN  = int(os.getenv("DNS_RULE_ESCALATION",     "2"))
USE_LSTM             = os.getenv("DNS_USE_LSTM", "true").lower() == "true"

# ── Feature thresholds ──────────────────────────────────────────
THRESH_QUERY_LEN     = float(os.getenv("DNS_THRESH_QUERY_LEN",  "50"))
THRESH_ENTROPY       = float(os.getenv("DNS_THRESH_ENTROPY",    "4.5"))
THRESH_DEPTH         = float(os.getenv("DNS_THRESH_DEPTH",      "5"))
THRESH_NGRAM         = float(os.getenv("DNS_THRESH_NGRAM",      "15.0"))
THRESH_DIGIT         = float(os.getenv("DNS_THRESH_DIGIT",      "0.40"))
THRESH_TEMPORAL      = float(os.getenv("DNS_THRESH_TEMPORAL",   "0.5"))
THRESH_RESP_RATIO    = float(os.getenv("DNS_THRESH_RESP_RATIO", "8.0"))

# ── RF hyperparameters ──────────────────────────────────────────
RF_N_ESTIMATORS      = int(os.getenv("DNS_RF_TREES",     "150"))
RF_MAX_DEPTH         = None  # None = unlimited

# ── LSTM hyperparameters ────────────────────────────────────────
LSTM_SEQUENCE_LEN    = int(os.getenv("DNS_LSTM_SEQ",     "20"))
LSTM_UNITS           = int(os.getenv("DNS_LSTM_UNITS",   "64"))
LSTM_DROPOUT         = float(os.getenv("DNS_LSTM_DROP",  "0.2"))
LSTM_EPOCHS          = int(os.getenv("DNS_LSTM_EPOCHS",  "20"))
LSTM_BATCH_SIZE      = int(os.getenv("DNS_LSTM_BATCH",   "256"))

# ── Alerting ────────────────────────────────────────────────────
ALERT_HIGH_ONLY      = os.getenv("DNS_ALERT_HIGH_ONLY", "false").lower() == "true"
ALERT_LOG_FILE       = os.path.join(LOG_DIR, "alerts.jsonl")
THREAT_LOG_FILE      = os.path.join(LOG_DIR, "threat_log.csv")

# ── Temporal window ─────────────────────────────────────────────
TEMPORAL_WINDOW_SEC  = int(os.getenv("DNS_TEMPORAL_WIN", "60"))
TEMPORAL_BURST_LIMIT = int(os.getenv("DNS_BURST_LIMIT",  "10"))
TEMPORAL_REGULARITY_LIMIT = float(os.getenv("DNS_REGULARITY_LIMIT", "0.05"))

# ── Fusion weights ──────────────────────────────────────────────
FUSION_WEIGHT_RF   = float(os.getenv("DNS_W_RF",   "0.6"))
FUSION_WEIGHT_LSTM = float(os.getenv("DNS_W_LSTM", "0.4"))


def load_config_file(path: str = CONFIG_FILE) -> dict:
    """Load config overrides from a JSON file if it exists."""
    if not os.path.isfile(path):
        return {}
    try:
        with open(path) as f:
            cfg = json.load(f)
        logger.info("Loaded config from %s", path)
        return cfg
    except Exception as e:
        logger.warning("Could not parse %s: %s", path, e)
        return {}


def save_default_config(path: str = CONFIG_FILE):
    """Write a default config.json to disk for easy editing."""
    cfg = {
        "fusion_threshold":    FUSION_THRESHOLD,
        "rule_escalation_min": RULE_ESCALATION_MIN,
        "use_lstm":            USE_LSTM,
        "thresholds": {
            "query_length":   THRESH_QUERY_LEN,
            "entropy":        THRESH_ENTROPY,
            "subdomain_depth": THRESH_DEPTH,
            "ngram_deviation": THRESH_NGRAM,
            "digit_ratio":    THRESH_DIGIT,
            "temporal_score": THRESH_TEMPORAL,
            "response_ratio": THRESH_RESP_RATIO,
        },
        "rf": {
            "n_estimators": RF_N_ESTIMATORS,
        },
        "lstm": {
            "sequence_len": LSTM_SEQUENCE_LEN,
            "units":        LSTM_UNITS,
            "dropout":      LSTM_DROPOUT,
            "epochs":       LSTM_EPOCHS,
            "batch_size":   LSTM_BATCH_SIZE,
        },
        "fusion_weights": {
            "rf":   FUSION_WEIGHT_RF,
            "lstm": FUSION_WEIGHT_LSTM,
        },
        "alerting": {
            "high_risk_only": ALERT_HIGH_ONLY,
            "alert_log":      ALERT_LOG_FILE,
            "threat_log":     THREAT_LOG_FILE,
        },
        "temporal": {
            "window_seconds": TEMPORAL_WINDOW_SEC,
            "burst_limit":    TEMPORAL_BURST_LIMIT,
        },
    }
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)
    logger.info("Default config written to %s", path)
    return cfg


def print_config():
    """Print current effective configuration."""
    print("┌─ DNS Tunneling Detector — Configuration ──────────────────")
    print(f"│  Fusion threshold   : {FUSION_THRESHOLD}")
    print(f"│  Escalation min     : {RULE_ESCALATION_MIN}")
    print(f"│  LSTM enabled       : {USE_LSTM}")
    print(f"│  RF trees           : {RF_N_ESTIMATORS}")
    print(f"│  LSTM seq length    : {LSTM_SEQUENCE_LEN}")
    print(f"│  Fusion weights     : RF={FUSION_WEIGHT_RF}  LSTM={FUSION_WEIGHT_LSTM}")
    print("├─ Feature Thresholds ───────────────────────────────────────")
    print(f"│  Query length > {THRESH_QUERY_LEN}")
    print(f"│  Entropy     > {THRESH_ENTROPY}")
    print(f"│  Depth       > {THRESH_DEPTH}")
    print(f"│  N-gram χ²   > {THRESH_NGRAM}")
    print(f"│  Digit ratio > {THRESH_DIGIT}")
    print(f"│  Temporal    > {THRESH_TEMPORAL}")
    print(f"│  Resp ratio  > {THRESH_RESP_RATIO}")
    print("└───────────────────────────────────────────────────────────")
