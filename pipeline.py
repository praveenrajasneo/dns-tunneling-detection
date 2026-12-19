"""
Core Detection Pipeline
Ties together: packet parsing → whitelist → features → rules → ML → fusion → alert
"""

import os
import sys
import time
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Iterator

logger = logging.getLogger(__name__)

# ─── Data model ────────────────────────────────────────────────

@dataclass
class DNSRecord:
    """Parsed DNS query record."""
    domain: str
    src_ip: str = "0.0.0.0"
    dst_ip: str = "0.0.0.0"
    query_type: str = "A"
    response_len: int = 0
    timestamp: float = field(default_factory=time.time)
    query_len: Optional[int] = None
    has_timing: bool = False


@dataclass
class DetectionResult:
    """Full detection result for a single DNS query."""
    domain: str
    src_ip: str
    timestamp: float
    whitelisted: bool
    rule_score: int
    rule_reasons: List[str]
    p_rf: float
    p_lstm: float
    fused_score: float
    label: str          # HIGH RISK / MEDIUM RISK / LOW RISK / BENIGN / SKIPPED
    features: Dict
    processing_ms: float
    inference_mode: str = "unknown"


# ─── Pipeline class ────────────────────────────────────────────

class DetectionPipeline:
    """
    Five-stage DNS tunneling detection pipeline.
    Can be used in batch (PCAP/CSV) or real-time (live capture) mode.
    """

    def __init__(self,
                 whitelist_file: Optional[str] = None,
                 fusion_threshold: float = 0.75,
                 use_lstm: bool = True,
                 use_whitelist: bool = True):

        from whitelist import get_whitelist
        from classifiers import (load_random_forest, load_lstm, models_exist,
                                  lstm_exists, fuse_decisions)
        from rules import rule_score, should_escalate

        self.whitelist = get_whitelist(whitelist_file) if use_whitelist else None
        self.fusion_threshold = fusion_threshold
        self.use_lstm = use_lstm
        self._temporal_state = {}
        self._sequence_buffers = {}

        self._rf = None
        self._scaler = None
        self._lstm = None

        if models_exist():
            self._rf, self._scaler = load_random_forest()
            logger.info("Random Forest model loaded.")
        else:
            logger.warning("No trained RF model found — run train.py first.")

        if use_lstm and lstm_exists():
            try:
                self._lstm = load_lstm()
                logger.info("LSTM model loaded.")
            except Exception as e:
                logger.warning("Could not load LSTM: %s", e)
        elif use_lstm:
            logger.warning("No trained LSTM model found — RF-only mode.")

        self._rule_score_fn = rule_score
        self._should_escalate_fn = should_escalate
        self._fuse_fn = fuse_decisions

    # ── Single-query processing ─────────────────────────────

    def process_query(self, record: DNSRecord) -> DetectionResult:
        """Process a single DNS query through all pipeline stages."""
        t0 = time.perf_counter()

        from features import extract_features, feature_vector

        # Stage 1: Whitelist check
        if self.whitelist is not None and self.whitelist.is_whitelisted(record.domain):
            elapsed = (time.perf_counter() - t0) * 1000
            return DetectionResult(
                domain=record.domain, src_ip=record.src_ip,
                timestamp=record.timestamp, whitelisted=True,
                rule_score=0, rule_reasons=[], p_rf=0.0, p_lstm=0.0,
                fused_score=0.0, label="BENIGN",
                features={}, processing_ms=round(elapsed, 3), inference_mode="whitelist",
            )

        # Stage 2: Feature extraction
        feats = extract_features(record.domain, record.response_len,
                                 record.src_ip if record.has_timing else None,
                                 timestamp=record.timestamp, temporal_state=self._temporal_state,
                                 query_len=record.query_len)
        fv = feature_vector(feats)

        # Stage 3: Rule-based pre-screening
        score, reasons = self._rule_score_fn(feats)

        p_rf, p_lstm, fused, label = 0.0, 0.0, 0.0, "LOW RISK"
        inference_mode = "rule-prefilter"
        # Observe all non-whitelisted queries, including those cleared by rules.
        if self._lstm is not None and self.use_lstm:
            from classifiers import SEQUENCE_LEN
            buf = self._sequence_buffers.setdefault(record.src_ip, [])
            buf.append([fv[i] for i in (0, 1, 4, 5)])
            del buf[:-SEQUENCE_LEN]

        if self._rf is None:
            inference_mode = "rules-only"
            # No model — use rule score as proxy
            fused = score / 7.0
            if score >= 5:
                label = "HIGH RISK"
            elif score >= 2:
                label = "MEDIUM RISK"
            else:
                label = "LOW RISK"
        elif self._should_escalate_fn(score):
            # Stage 4: ML classification
            from classifiers import rf_predict_proba, lstm_predict_realtime
            p_rf = rf_predict_proba(self._rf, self._scaler, fv)

            if self._lstm is not None and self.use_lstm:
                self._sequence_buffers[record.src_ip].pop()
                p_lstm = lstm_predict_realtime(
                    self._lstm, self._scaler, fv, record.src_ip, buffers=self._sequence_buffers)
                inference_mode = ("RF+LSTM fusion" if len(self._sequence_buffers[record.src_ip]) >= 20
                                  else "RF-only (LSTM warming up)")
            else:
                inference_mode = "RF-only"

            # Stage 5: Decision fusion
            label, fused = self._fuse_fn(p_rf, p_lstm if inference_mode == "RF+LSTM fusion" else p_rf,
                                       self.fusion_threshold)
        else:
            # Below escalation threshold — low risk
            p_rf = 0.0
            p_lstm = 0.0
            label = "LOW RISK"
            fused = 0.0

        elapsed = (time.perf_counter() - t0) * 1000
        return DetectionResult(
            domain=record.domain, src_ip=record.src_ip,
            timestamp=record.timestamp, whitelisted=False,
            rule_score=score, rule_reasons=reasons,
            p_rf=round(p_rf, 4), p_lstm=round(p_lstm, 4),
            fused_score=round(fused, 4), label=label,
            features=feats, processing_ms=round(elapsed, 3),
            inference_mode=inference_mode,
        )

    # ── Batch / PCAP processing ─────────────────────────────

    def process_pcap(self, pcap_path: str) -> List[DetectionResult]:
        """Replay in query order, pairing DNS messages by endpoints and ID."""
        from packet_input import records_from_pcap
        return [self.process_query(record) for record in records_from_pcap(pcap_path)]

    def process_csv(self, csv_path: str) -> List[DetectionResult]:
        """Process domain CSV; timing is used only when explicitly supplied."""
        import pandas as pd
        import math
        df = pd.read_csv(csv_path, keep_default_na=False)
        if "domain" not in df.columns:
            raise ValueError("CSV must have a 'domain' column")
        results = []
        for _, row in df.iterrows():
            domain = str(row["domain"]).strip()
            if not domain:
                raise ValueError("Every CSV row requires a nonempty domain")
            has_timing = row.get("timestamp", "") != "" and row.get("src_ip", "") != ""
            timestamp = float(row["timestamp"]) if has_timing else time.time()
            if not math.isfinite(timestamp):
                raise ValueError("Timestamp must be finite Unix seconds")
            response_len = int(row.get("response_len", 0) or 0)
            query_len = int(row["query_len"]) if row.get("query_len", "") != "" else None
            if response_len < 0 or (query_len is not None and query_len <= 0):
                raise ValueError("Packet sizes must be positive; response_len may be zero when unavailable")
            results.append(self.process_query(DNSRecord(
                domain=domain, src_ip=str(row.get("src_ip", "") or "0.0.0.0"),
                response_len=response_len, timestamp=timestamp,
                has_timing=has_timing, query_len=query_len,
            )))
        return results

    def process_live(self, interface: str = None, filter_str: str = "port 53",
                     packet_count: int = 0, on_result=None):
        """Passively capture query/response pairs and emit every query result."""
        from packet_input import capture_records
        def emit(record):
            result = self.process_query(record)
            if on_result is not None:
                on_result(result)
            else:
                logger.warning("[%s] %s score=%.4f mode=%s", result.label,
                               result.domain, result.fused_score, result.inference_mode)
        capture_records(emit, interface, filter_str, packet_count)

    # ── Reporting ───────────────────────────────────────────

    def results_to_dataframe(self, results: List[DetectionResult]):
        import pandas as pd
        rows = []
        for r in results:
            row = {
                "domain": r.domain,
                "src_ip": r.src_ip,
                "timestamp": r.timestamp,
                "whitelisted": r.whitelisted,
                "rule_score": r.rule_score,
                "reasons": "; ".join(r.rule_reasons),
                "p_rf": r.p_rf,
                "p_lstm": r.p_lstm,
                "fused_score": r.fused_score,
                "label": r.label,
                "processing_ms": r.processing_ms,
                "inference_mode": r.inference_mode,
            }
            row.update(r.features)
            rows.append(row)
        return pd.DataFrame(rows)

    def print_summary(self, results: List[DetectionResult]):
        total = len(results)
        benign = sum(1 for r in results if r.label == "BENIGN")
        low    = sum(1 for r in results if r.label == "LOW RISK")
        med    = sum(1 for r in results if r.label == "MEDIUM RISK")
        high   = sum(1 for r in results if r.label == "HIGH RISK")

        print("\n" + "═" * 50)
        print("  Detection Summary")
        print("═" * 50)
        print(f"  Total queries  : {total}")
        print(f"  BENIGN         : {benign}")
        print(f"  LOW RISK       : {low}")
        print(f"  MEDIUM RISK    : {med}")
        print(f"  HIGH RISK      : {high}")
        if total > 0:
            avg_ms = sum(r.processing_ms for r in results) / total
            print(f"  Avg latency    : {avg_ms:.2f} ms/query")
        print("═" * 50)
