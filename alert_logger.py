"""
Alert Logger & Threat Log Manager
Handles structured alert output to:
  - JSONL alert log (machine-readable, one record per line)
  - CSV threat log (human-readable, appendable)
  - Console (colored, real-time)
  - Future: syslog, webhook, SIEM
"""

import os
import csv
import json
import time
import logging
import threading
from datetime import datetime, timezone
from typing import List, Optional
from dataclasses import asdict

logger = logging.getLogger(__name__)

# ANSI colours
_RED    = "\033[91m"
_YELLOW = "\033[93m"
_GREEN  = "\033[92m"
_BLUE   = "\033[94m"
_RESET  = "\033[0m"
_BOLD   = "\033[1m"

_LABEL_COLORS = {
    "HIGH RISK":   _RED + _BOLD,
    "MEDIUM RISK": _YELLOW,
    "LOW RISK":    _GREEN,
    "BENIGN":      _BLUE,
}

_CSV_FIELDS = [
    "timestamp_iso", "src_ip", "domain", "label", "fused_score",
    "p_rf", "p_lstm", "rule_score", "rule_reasons",
    "f1_query_length", "f2_entropy", "f3_subdomain_depth",
    "f4_ngram_deviation", "f5_digit_ratio", "f6_temporal_score",
    "f7_response_ratio", "processing_ms",
]


class AlertLogger:
    """
    Thread-safe alert logger. Writes to JSONL and CSV simultaneously.
    """

    def __init__(self,
                 alert_log_path: Optional[str] = None,
                 threat_log_path: Optional[str] = None,
                 min_label: str = "MEDIUM RISK",
                 console: bool = True):
        """
        Args:
            alert_log_path  : Path to JSONL alert log (None = disabled)
            threat_log_path : Path to CSV threat log (None = disabled)
            min_label       : Minimum risk label to log
                              ('HIGH RISK', 'MEDIUM RISK', 'LOW RISK', 'BENIGN')
            console         : Print colored alerts to stdout
        """
        from config import ALERT_LOG_FILE, THREAT_LOG_FILE
        self.alert_log_path  = alert_log_path  or ALERT_LOG_FILE
        self.threat_log_path = threat_log_path or THREAT_LOG_FILE
        self.console = console
        self._lock = threading.Lock()

        # Determine minimum severity level to log
        _rank = {"BENIGN": 0, "LOW RISK": 1, "MEDIUM RISK": 2, "HIGH RISK": 3}
        self._min_rank = _rank.get(min_label, 2)

        # Ensure log directories exist
        for path in (self.alert_log_path, self.threat_log_path):
            if path:
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

        # Write CSV header if new file
        if self.threat_log_path and not os.path.isfile(self.threat_log_path):
            with open(self.threat_log_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=_CSV_FIELDS).writeheader()

        # Counters
        self.total_logged = 0
        self.high_count   = 0
        self.med_count    = 0

    def _should_log(self, label: str) -> bool:
        _rank = {"BENIGN": 0, "LOW RISK": 1, "MEDIUM RISK": 2, "HIGH RISK": 3}
        return _rank.get(label, 0) >= self._min_rank

    def log(self, result) -> bool:
        """
        Log a DetectionResult.
        Returns True if the result was logged (met minimum severity).
        """
        if not self._should_log(result.label):
            return False

        ts_iso = datetime.fromtimestamp(result.timestamp, tz=timezone.utc).isoformat()

        record = {
            "timestamp_iso":       ts_iso,
            "src_ip":              result.src_ip,
            "domain":              result.domain,
            "label":               result.label,
            "fused_score":         result.fused_score,
            "p_rf":                result.p_rf,
            "p_lstm":              result.p_lstm,
            "rule_score":          result.rule_score,
            "rule_reasons":        "; ".join(result.rule_reasons),
            "f1_query_length":     result.features.get("f1_query_length", ""),
            "f2_entropy":          result.features.get("f2_entropy", ""),
            "f3_subdomain_depth":  result.features.get("f3_subdomain_depth", ""),
            "f4_ngram_deviation":  result.features.get("f4_ngram_deviation", ""),
            "f5_digit_ratio":      result.features.get("f5_digit_ratio", ""),
            "f6_temporal_score":   result.features.get("f6_temporal_score", ""),
            "f7_response_ratio":   result.features.get("f7_response_ratio", ""),
            "processing_ms":       result.processing_ms,
        }

        with self._lock:
            # JSONL alert log
            if self.alert_log_path:
                try:
                    with open(self.alert_log_path, "a") as f:
                        f.write(json.dumps(record) + "\n")
                except Exception as e:
                    logger.error("Failed to write alert log: %s", e)

            # CSV threat log
            if self.threat_log_path:
                try:
                    with open(self.threat_log_path, "a", newline="") as f:
                        csv.DictWriter(f, fieldnames=_CSV_FIELDS).writerow(record)
                except Exception as e:
                    logger.error("Failed to write threat log: %s", e)

            # Console
            if self.console:
                self._print_alert(result, ts_iso)

            self.total_logged += 1
            if result.label == "HIGH RISK":
                self.high_count += 1
            elif result.label == "MEDIUM RISK":
                self.med_count += 1

        return True

    def _print_alert(self, result, ts_iso: str):
        color = _LABEL_COLORS.get(result.label, "")
        label_str = f"{color}[{result.label}]{_RESET}"
        ts_short  = ts_iso[11:19]  # HH:MM:SS

        print(f"{ts_short} {label_str:30s} {result.src_ip:16s} {result.domain}")
        if result.rule_reasons:
            print(f"         ↳ Rules: {', '.join(result.rule_reasons)}")
        if result.label in ("HIGH RISK", "MEDIUM RISK"):
            print(f"         ↳ RF={result.p_rf:.3f}  LSTM={result.p_lstm:.3f}  "
                  f"Fused={result.fused_score:.3f}")

    def summary(self):
        """Print session summary."""
        print(f"\n{'═'*55}")
        print(f"  Alert Session Summary")
        print(f"{'═'*55}")
        print(f"  Total alerts logged : {self.total_logged}")
        print(f"  HIGH RISK           : {self.high_count}")
        print(f"  MEDIUM RISK         : {self.med_count}")
        if self.alert_log_path:
            print(f"  Alert log           : {self.alert_log_path}")
        if self.threat_log_path:
            print(f"  Threat log          : {self.threat_log_path}")
        print(f"{'═'*55}")


class ThreatLogReader:
    """Read and query the threat log CSV."""

    def __init__(self, threat_log_path: Optional[str] = None):
        from config import THREAT_LOG_FILE
        self.path = threat_log_path or THREAT_LOG_FILE

    def read(self) -> "pd.DataFrame":
        import pandas as pd
        if not os.path.isfile(self.path):
            return pd.DataFrame(columns=_CSV_FIELDS)
        return pd.read_csv(self.path)

    def high_risk(self) -> "pd.DataFrame":
        df = self.read()
        return df[df["label"] == "HIGH RISK"]

    def by_src_ip(self, ip: str) -> "pd.DataFrame":
        df = self.read()
        return df[df["src_ip"] == ip]

    def top_offenders(self, n: int = 10) -> "pd.DataFrame":
        df = self.high_risk()
        if df.empty:
            return df
        return (df.groupby("src_ip")
                  .agg(count=("domain", "count"),
                       avg_score=("fused_score", "mean"),
                       last_seen=("timestamp_iso", "max"))
                  .sort_values("count", ascending=False)
                  .head(n))

    def recent(self, hours: int = 1) -> "pd.DataFrame":
        import pandas as pd
        df = self.read()
        if df.empty:
            return df
        df["ts"] = pd.to_datetime(df["timestamp_iso"], utc=True)
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)
        return df[df["ts"] > cutoff].drop(columns=["ts"])

    def stats(self) -> dict:
        df = self.read()
        if df.empty:
            return {"total": 0, "high": 0, "medium": 0, "low": 0, "benign": 0}
        vc = df["label"].value_counts()
        return {
            "total":  len(df),
            "high":   int(vc.get("HIGH RISK", 0)),
            "medium": int(vc.get("MEDIUM RISK", 0)),
            "low":    int(vc.get("LOW RISK", 0)),
            "benign": int(vc.get("BENIGN", 0)),
        }
