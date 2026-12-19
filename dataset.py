"""
Dataset Loader
Supports:
  1. CIC-Bell-DNS-2021 CSV format
  2. Generic CSV with 'domain', 'label' columns
  3. Synthetic data generation (for testing without a real dataset)
"""

import os
import random
import string
import math
import logging
import numpy as np
import pandas as pd
from typing import Tuple, List

from features import (
    extract_features, feature_vector, FEATURE_NAMES,
    shannon_entropy, ngram_deviation, digit_ratio, subdomain_depth,
)

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)


# ─────────────────────────────────────────────────
# Synthetic data generation
# ─────────────────────────────────────────────────

_COMMON_TLDS = ["com", "net", "org", "io", "co.uk", "edu"]
_COMMON_WORDS = [
    "mail", "cdn", "static", "api", "auth", "login", "img", "assets",
    "media", "content", "data", "docs", "blog", "news", "app", "web",
    "dev", "prod", "staging", "download", "update", "sync", "cloud",
]
_BASE64_CHARS = string.ascii_letters + string.digits + "+-"
_HEX_CHARS = string.hexdigits.lower()


def _random_normal_domain() -> str:
    """Generate a plausible legitimate domain."""
    tld = random.choice(_COMMON_TLDS)
    sld = random.choice(_COMMON_WORDS) + random.choice(["", str(random.randint(1, 99))])
    depth = random.choices([2, 3, 4], weights=[0.5, 0.35, 0.15])[0]

    labels = [random.choice(_COMMON_WORDS) for _ in range(depth - 2)]
    parts = labels + [sld, tld]
    return '.'.join(parts)


def _random_tunnel_domain(tool: str = "random") -> str:
    """Generate a realistic DNS tunneling query."""
    tld = random.choice(_COMMON_TLDS)
    base = random.choice(_COMMON_WORDS)

    if tool in ("iodine", "random"):
        # iodine: long hex/base32 subdomains
        sub_len = random.randint(40, 60)
        sub = ''.join(random.choices(_HEX_CHARS, k=sub_len))
        return f"{sub}.{base}.{tld}"

    if tool == "dnscat2":
        # DNScat2 stealth: shorter but high entropy
        sub_len = random.randint(20, 35)
        sub = ''.join(random.choices(_BASE64_CHARS.replace('+', 'x').replace('-', 'y'), k=sub_len))
        return f"{sub}.tunnel.{base}.{tld}"

    if tool == "dns2tcp":
        # dns2tcp: base64 payload in multiple labels
        labels = []
        for _ in range(random.randint(3, 5)):
            llen = random.randint(12, 20)
            labels.append(''.join(random.choices(_BASE64_CHARS.replace('+', 'a').replace('-', 'b'), k=llen)))
        return '.'.join(labels + [base, tld])

    # Generic: random high-entropy subdomain
    sub_len = random.randint(30, 55)
    sub = ''.join(random.choices(string.ascii_lowercase + string.digits, k=sub_len))
    return f"{sub}.{base}.{tld}"


def generate_synthetic_dataset(n_normal: int = 10000,
                                n_tunnel: int = 10000,
                                save_csv: str | None = None,
                                seed: int = 42) -> pd.DataFrame:
    """
    Generate a balanced synthetic dataset of normal and tunneling DNS queries.
    Each row has: domain, label (0=normal, 1=tunnel), f1..f7
    """
    random.seed(seed)
    logger.info("Generating synthetic dataset: %d normal + %d tunnel", n_normal, n_tunnel)
    rows = []

    for _ in range(n_normal):
        domain = _random_normal_domain()
        feats = extract_features(domain, response_len=random.randint(50, 200), src_ip=None)
        fv = feature_vector(feats)
        rows.append([domain, 0] + fv)

    tools = ["iodine", "dnscat2", "dns2tcp", "random"]
    for _ in range(n_tunnel):
        tool = random.choice(tools)
        domain = _random_tunnel_domain(tool)
        resp_len = random.randint(300, 1000)  # tunneling has large responses
        feats = extract_features(domain, response_len=resp_len, src_ip=None)
        fv = feature_vector(feats)
        rows.append([domain, 1] + fv)

    cols = ["domain", "label"] + FEATURE_NAMES
    df = pd.DataFrame(rows, columns=cols)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    if save_csv:
        df.to_csv(save_csv, index=False)
        logger.info("Saved synthetic dataset to %s", save_csv)

    return df


# ─────────────────────────────────────────────────
# CIC-Bell-DNS-2021 loader
# ─────────────────────────────────────────────────

def load_cic_bell_dns(path: str) -> pd.DataFrame:
    """
    Load CIC-Bell-DNS-2021 CSV.
    Expected columns include 'dns.qry.name' and a label column.
    Recomputes features from the domain name.
    """
    df = pd.read_csv(path, low_memory=False)
    logger.info("Loaded CIC dataset: %d rows, columns: %s", len(df), list(df.columns))

    # Detect domain column
    domain_col = None
    for col in ["dns.qry.name", "query", "domain", "fqdn", "name"]:
        if col in df.columns:
            domain_col = col
            break
    if domain_col is None:
        raise ValueError("Cannot find domain column in CSV. Expected: dns.qry.name, query, domain, or fqdn")

    # Detect label column
    label_col = None
    for col in ["Label", "label", "class", "Class", "is_tunnel", "tunnel"]:
        if col in df.columns:
            label_col = col
            break
    if label_col is None:
        raise ValueError("Cannot find label column in CSV. Expected: Label, label, class, or is_tunnel")

    df = df[[domain_col, label_col]].copy()
    df.columns = ["domain", "label_raw"]
    df = df.dropna(subset=["domain"])

    # Normalise label to 0/1
    unique_labels = df["label_raw"].unique()
    if set(unique_labels) <= {0, 1, "0", "1"}:
        df["label"] = df["label_raw"].astype(int)
    else:
        # Text labels: anything containing "tunnel" or "malicious" → 1
        df["label"] = df["label_raw"].astype(str).str.lower().apply(
            lambda x: 1 if any(kw in x for kw in ["tunnel", "malicious", "attack", "1"]) else 0
        )

    # Recompute features
    logger.info("Extracting features from %d domains...", len(df))
    feat_rows = []
    for domain in df["domain"]:
        feats = extract_features(str(domain), src_ip=None)
        feat_rows.append(feature_vector(feats))

    feat_df = pd.DataFrame(feat_rows, columns=FEATURE_NAMES)
    result = pd.concat([df[["domain", "label"]].reset_index(drop=True),
                        feat_df.reset_index(drop=True)], axis=1)
    return result


def load_generic_csv(path: str) -> pd.DataFrame:
    """
    Load a generic CSV with at minimum 'domain' and 'label' columns.
    Recomputes all 7 features from the domain string.
    """
    df = pd.read_csv(path, low_memory=False)

    if "domain" not in df.columns:
        raise ValueError("CSV must have a 'domain' column")
    if "label" not in df.columns:
        raise ValueError("CSV must have a 'label' column (0=normal, 1=tunnel)")

    if set(FEATURE_NAMES).issubset(df.columns):
        if df[["domain", "label"] + FEATURE_NAMES].isna().any().any():
            raise ValueError("Missing domains, labels or feature values")
        if not df["label"].isin([0, 1]).all():
            raise ValueError("Labels must be 0 or 1")
        values = df[FEATURE_NAMES].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Features must be finite")
        return df.copy()

    df = df[["domain", "label"]].dropna().copy()
    df["label"] = df["label"].astype(int)

    feat_rows = []
    for domain in df["domain"]:
        feats = extract_features(str(domain), src_ip=None)
        feat_rows.append(feature_vector(feats))

    feat_df = pd.DataFrame(feat_rows, columns=FEATURE_NAMES)
    return pd.concat([df.reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1)


def load_dataset(path: str | None = None,
                 n_synthetic: int = 120000) -> pd.DataFrame:
    """
    Load dataset from path (auto-detecting format) or generate synthetic data.
    """
    if path:
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        logger.info("Loading dataset from %s", path)
        try:
            if "cic" in path.lower() or "bell" in path.lower():
                return load_cic_bell_dns(path)
            else:
                return load_generic_csv(path)
        except Exception as e:
            raise ValueError(f"Cannot load requested dataset {path}: {e}") from e

    logger.info("Using synthetic dataset (%d samples)", n_synthetic)
    half = n_synthetic // 2
    synth_path = os.path.join(DATA_DIR, "synthetic_dataset.csv")
    return generate_synthetic_dataset(half, n_synthetic - half, save_csv=synth_path)


def train_test_split_df(df: pd.DataFrame,
                        test_size: float = 0.2,
                        random_state: int = 42) -> Tuple[np.ndarray, np.ndarray,
                                                          np.ndarray, np.ndarray]:
    """Split DataFrame into X_train, X_test, y_train, y_test numpy arrays."""
    from sklearn.model_selection import train_test_split

    X = df[FEATURE_NAMES].values.astype(np.float32)
    y = df["label"].values.astype(np.int32)

    return train_test_split(X, y, test_size=test_size,
                            random_state=random_state, stratify=y)
