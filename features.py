"""
Feature Extraction Module
Computes all 7 discriminative features from DNS queries.
"""

import math
import re
import collections
import time
from typing import Dict, Tuple
from config import TEMPORAL_WINDOW_SEC, TEMPORAL_BURST_LIMIT, TEMPORAL_REGULARITY_LIMIT

# English bigram frequency table (top bigrams normalized)
ENGLISH_BIGRAMS = {
    'th': 0.0356, 'he': 0.0307, 'in': 0.0243, 'er': 0.0205, 'an': 0.0199,
    'en': 0.0175, 're': 0.0173, 'on': 0.0165, 'at': 0.0149, 'es': 0.0145,
    'st': 0.0121, 'nt': 0.0117, 'or': 0.0113, 'te': 0.0111, 'of': 0.0109,
    'ed': 0.0104, 'is': 0.0104, 'it': 0.0100, 'al': 0.0097, 'ar': 0.0087,
    'ti': 0.0088, 'ng': 0.0089, 'to': 0.0088, 'se': 0.0082, 'le': 0.0083,
    'co': 0.0079, 'de': 0.0076, 'ha': 0.0073, 'as': 0.0073, 'ou': 0.0072,
    'nd': 0.0073, 'ic': 0.0070, 'li': 0.0069, 'io': 0.0066, 'ne': 0.0067,
    'ea': 0.0065, 'ra': 0.0062, 'ce': 0.0060, 'ro': 0.0062, 'ri': 0.0059,
}

# Per-IP temporal tracking
_temporal_state: Dict[str, dict] = {}


def shannon_entropy(s: str) -> float:
    """Compute Shannon entropy of a string in bits/character."""
    if not s:
        return 0.0
    counts = collections.Counter(s.lower())
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0)


def ngram_deviation(domain: str, n: int = 2) -> float:
    """
    Compute chi-squared distance of observed bigram distribution
    from English reference bigram distribution.
    Higher values indicate non-natural language (encoded payload).
    """
    # Use only the subdomain portion (strip TLD)
    parts = domain.split('.')
    subdomain = ''.join(parts[:-2]) if len(parts) > 2 else parts[0]
    subdomain = subdomain.lower()

    if len(subdomain) < n:
        return 0.0

    observed: Dict[str, int] = {}
    total = 0
    for i in range(len(subdomain) - n + 1):
        gram = subdomain[i:i + n]
        if gram.isalpha():
            observed[gram] = observed.get(gram, 0) + 1
            total += 1

    if total == 0:
        return 0.0

    chi2 = 0.0
    for gram, expected_freq in ENGLISH_BIGRAMS.items():
        expected_count = expected_freq * total
        actual_count = observed.get(gram, 0)
        if expected_count > 0:
            chi2 += ((actual_count - expected_count) ** 2) / expected_count

    return round(chi2, 4)


def subdomain_depth(domain: str) -> int:
    """Return number of dot-separated labels in the FQDN."""
    return len(domain.rstrip('.').split('.'))


def digit_ratio(domain: str) -> float:
    """Fraction of numeric characters in the domain string."""
    if not domain:
        return 0.0
    digits = sum(1 for c in domain if c.isdigit())
    return round(digits / len(domain), 4)


def update_temporal(src_ip: str, timestamp=None, state_store=None) -> float:
    """
    Update temporal state for a source IP and return a burst/rate anomaly score.
    Score is elevated when:
      - Query rate is unusually high (burst)
      - Inter-query intervals are highly regular (automated)
    Returns a float 0.0–1.0.
    """
    now = time.time() if timestamp is None else float(timestamp)
    store = _temporal_state if state_store is None else state_store
    state = store.setdefault(src_ip, {
        'timestamps': [],
        'score': 0.0,
    })

    if state['timestamps'] and now < state['timestamps'][-1]:
        raise ValueError('Query timestamps must be ordered within each source.')
    state['timestamps'].append(now)
    state['timestamps'] = [t for t in state['timestamps'] if now - t <= TEMPORAL_WINDOW_SEC]

    count = len(state['timestamps'])
    score = 0.0

    if count > TEMPORAL_BURST_LIMIT:
        score += min((count - TEMPORAL_BURST_LIMIT) / 40.0, 0.5)

    # Regularity detection: very low variance in inter-query intervals
    if count >= 3:
        intervals = [state['timestamps'][i + 1] - state['timestamps'][i]
                     for i in range(len(state['timestamps']) - 1)]
        mean_iv = sum(intervals) / len(intervals)
        variance = sum((x - mean_iv) ** 2 for x in intervals) / len(intervals)
        # Legitimate human traffic has high variance; automated tunneling is regular
        if mean_iv > 0 and variance / (mean_iv ** 2 + 1e-9) < TEMPORAL_REGULARITY_LIMIT:
            score += 0.5

    state['score'] = round(min(score, 1.0), 4)
    return state['score']


def response_size_ratio(query_len: int, response_len: int) -> float:
    """Ratio of DNS response size to query length. High ratio is suspicious."""
    if query_len == 0:
        return 0.0
    return round(response_len / query_len, 4)


def extract_features(domain: str,
                     response_len: int = 0,
                     src_ip: str = "0.0.0.0",
                     timestamp=None, temporal_state=None, query_len=None) -> Dict[str, float]:
    """
    Extract all 7 features for a DNS query.

    Returns dict with keys f1..f7 matching the paper's feature vector.
    """
    domain = domain.lower().strip('.')
    q_len = len(domain)

    return {
        "f1_query_length": q_len,
        "f2_entropy": round(shannon_entropy(domain), 4),
        "f3_subdomain_depth": subdomain_depth(domain),
        "f4_ngram_deviation": ngram_deviation(domain),
        "f5_digit_ratio": digit_ratio(domain),
        "f6_temporal_score": update_temporal(src_ip, timestamp, temporal_state) if src_ip is not None else 0.0,
        "f7_response_ratio": response_size_ratio(q_len if query_len is None else query_len, response_len),
    }


def feature_vector(features: Dict[str, float]) -> list:
    """Return features as an ordered list of floats for ML input."""
    return [
        float(features["f1_query_length"]),
        float(features["f2_entropy"]),
        float(features["f3_subdomain_depth"]),
        float(features["f4_ngram_deviation"]),
        float(features["f5_digit_ratio"]),
        float(features["f6_temporal_score"]),
        float(features["f7_response_ratio"]),
    ]


FEATURE_NAMES = [
    "f1_query_length",
    "f2_entropy",
    "f3_subdomain_depth",
    "f4_ngram_deviation",
    "f5_digit_ratio",
    "f6_temporal_score",
    "f7_response_ratio",
]
