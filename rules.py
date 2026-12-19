"""
Rule-Based Multi-Condition Detection Engine
Evaluates the 7-feature vector against threshold conditions and returns
a suspicion score. Acts as a fast pre-filter before the ML classifiers.
"""

from typing import Dict, List, Tuple

# Thresholds derived from the paper (Table 4.1) and literature
THRESHOLDS = {
    "f1_query_length":    {"op": "gt", "value": 50,   "weight": 1, "label": "Long query (>50 chars)"},
    "f2_entropy":         {"op": "gt", "value": 4.5,  "weight": 1, "label": "High entropy (>4.5 bits)"},
    "f3_subdomain_depth": {"op": "gt", "value": 5,    "weight": 1, "label": "Deep subdomain (>5 labels)"},
    "f4_ngram_deviation": {"op": "gt", "value": 15.0, "weight": 1, "label": "High N-gram deviation (>15)"},
    "f5_digit_ratio":     {"op": "gt", "value": 0.40, "weight": 1, "label": "High digit ratio (>40%)"},
    "f6_temporal_score":  {"op": "gt", "value": 0.5,  "weight": 1, "label": "Temporal anomaly (score>0.5)"},
    "f7_response_ratio":  {"op": "gt", "value": 8.0,  "weight": 1, "label": "Large response ratio (>8x)"},
}

# Minimum score to escalate to ML classifier
ESCALATION_THRESHOLD = 2


def _check_condition(value: float, op: str, threshold: float) -> bool:
    if op == "gt":
        return value > threshold
    if op == "lt":
        return value < threshold
    if op == "gte":
        return value >= threshold
    if op == "lte":
        return value <= threshold
    return False


def rule_score(features: Dict[str, float]) -> Tuple[int, List[str]]:
    """
    Evaluate feature vector against all rule conditions.

    Returns:
        score   — integer 0–7, number of triggered conditions
        reasons — list of human-readable triggered rule descriptions
    """
    score = 0
    reasons: List[str] = []

    for feat_name, rule in THRESHOLDS.items():
        value = features.get(feat_name, 0.0)
        if _check_condition(value, rule["op"], rule["value"]):
            score += rule["weight"]
            reasons.append(rule["label"])

    return score, reasons


def should_escalate(score: int) -> bool:
    """Return True if score meets the escalation threshold for ML classification."""
    return score >= ESCALATION_THRESHOLD


def risk_label_from_score(score: int) -> str:
    """Map rule score to a human-readable risk label (used before ML)."""
    if score >= 5:
        return "CRITICAL"
    if score >= 3:
        return "HIGH"
    if score >= ESCALATION_THRESHOLD:
        return "MEDIUM"
    return "LOW"
