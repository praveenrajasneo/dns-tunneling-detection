"""Captured-data CSV benchmark. Native features; not seven-feature reproduction.

python real_experiment.py --archives-dir C:/Users/rajpr/Downloads
Labels come from the official archive categories, not per-packet ground truth.
Capture files are held out before sampling. Sequences never cross files/gaps.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from evaluate import evaluate_classifier

FEATURES = ["FQDN_count", "subdomain_length", "upper", "lower", "numeric",
            "entropy", "special", "labels", "labels_max", "labels_average", "len", "subdomain"]
ARCHIVES = ["Attacks.zip", "Attacks (1).zip", "Benign.zip", "Benign (1).zip", "Benign (2).zip"]
TEST = {"stateless_features-heavy_text.pcap.csv", "stateless_features-light_audio.pcap.csv",
        "stateless_features-benign_1.pcap.csv"}
VALIDATION = {"stateless_features-heavy_video.pcap.csv", "stateless_features-light_video.pcap.csv",
              "stateless_features-benign_heavy_3.pcap.csv"}


def load_archives(directory):
    frames, audit, inventory = [], [], []
    for archive in ARCHIVES:
        path = directory / archive
        audit.append({"file": archive, "bytes": path.stat().st_size,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                if not Path(member).name.startswith("stateless_features-") or not member.endswith(".csv"):
                    continue
                with z.open(member) as stream:
                    df = pd.read_csv(stream)
                if not set(FEATURES + ["timestamp"]).issubset(df.columns):
                    raise ValueError(f"Unexpected schema: {archive}/{member}")
                label = int(member.startswith("Attacks/"))
                group = Path(member).name
                part = "test" if group in TEST else "validation" if group in VALIDATION else "fit"
                df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
                df["source_row"] = np.arange(len(df))
                df["capture"] = group
                df["label"] = label
                df["partition"] = part
                df["traffic"] = "light" if "light" in group else "heavy" if label else "benign"
                inventory.append({"archive": archive, "member": member, "rows": len(df),
                                  "partition": part, "assigned_label": label,
                                  "member_sha256": hashlib.sha256(z.read(member)).hexdigest()})
                frames.append(df)
    return pd.concat(frames, ignore_index=True), audit, inventory


def select_contiguous(df, partition, per_class, rng):
    """Choose proportional contiguous chunks, rounded to whole 20-query blocks."""
    selected = []
    for label in (0, 1):
        pool = df[(df.partition == partition) & (df.label == label)]
        groups = list(pool.groupby("capture", sort=True))
        capacities = np.array([len(g) // 20 for _, g in groups])
        wanted = per_class // 20
        if capacities.sum() < wanted:
            raise ValueError(f"Insufficient {partition} rows for label {label}")
        ideal = capacities / capacities.sum() * wanted
        allocation = np.floor(ideal).astype(int)
        for i in np.argsort(-(ideal - allocation))[:wanted - allocation.sum()]:
            allocation[i] += 1
        for (capture, group), nblocks in zip(groups, allocation):
            n = int(nblocks * 20)
            if not n:
                continue
            start = int(rng.integers(0, len(group) - n + 1))
            selected.append(group.iloc[start:start+n].copy())
    result = pd.concat(selected, ignore_index=True)
    assert len(result) == per_class * 2
    assert result.label.value_counts().to_dict() == {0: per_class, 1: per_class}
    return result


def sequences(df, scaled):
    windows, labels, endpoints = [], [], []
    for _, group in df.groupby("capture", sort=False):
        ids = group.index.to_numpy()
        assert len(ids) % 20 == 0
        assert np.all(np.diff(group.source_row) == 1)
        for start in range(0, len(ids), 20):
            block = ids[start:start+20]
            windows.append(scaled[block])
            labels.append(int(group.loc[block[-1], "label"]))
            endpoints.append(int(block[-1]))
    return np.asarray(windows, dtype=np.float32), np.asarray(labels), np.asarray(endpoints)


def context_features(windows):
    """Summarize each native feature across the rows of a window."""
    return np.concatenate([windows.mean(axis=1), windows.std(axis=1)], axis=1)


def select_benchmark_parts(df):
    """Reproduce the published subset before assigning the five evaluation folds."""
    rng = np.random.default_rng(42)
    return {part: select_contiguous(df, part, count, rng)
            for part, count in [('fit', 43200), ('validation', 4800), ('test', 12000)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("output/real_experiment"))
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    df, archives, inventory = load_archives(args.archives_dir)
    (out / "source_archives.json").write_text(json.dumps(archives, indent=2))
    pd.DataFrame(inventory).to_csv(out / "source_inventory.csv", index=False)
    parts = select_benchmark_parts(df)
    groups = {p: set(d.capture) for p,d in parts.items()}
    assert not (groups["fit"] & groups["validation"] or groups["fit"] & groups["test"] or groups["validation"] & groups["test"])
    selected = pd.concat(parts.values(), ignore_index=True)
    selected.to_csv(out / "selected_120000.csv", index=False)
    X = {p: d[FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf,-np.inf], np.nan).to_numpy(dtype=float) for p,d in parts.items()}
    y = {p: d.label.to_numpy() for p,d in parts.items()}
    imputer = SimpleImputer(strategy="median").fit(X["fit"])
    clean = {p: imputer.transform(x) for p,x in X.items()}
    scaler = StandardScaler().fit(clean["fit"])
    scaled = {p: scaler.transform(x).astype(np.float32) for p,x in clean.items()}
    seq = {p: sequences(parts[p], scaled[p]) for p in parts}
    rf = RandomForestClassifier(n_estimators=150,class_weight="balanced",random_state=42,n_jobs=-1)
    start = time.perf_counter()
    rf.fit(clean["fit"], y["fit"])
    rf_seconds = time.perf_counter() - start
    for name, obj in [("random_forest.pkl",rf),("imputer.pkl",imputer),("scaler.pkl",scaler)]:
        with (out/name).open("wb") as stream: pickle.dump(obj,stream)
    import tensorflow as tf
    from classifiers import build_lstm
    tf.keras.utils.set_random_seed(42)
    model = build_lstm(n_features=len(FEATURES))
    start = time.perf_counter()
    history = model.fit(seq["fit"][0],seq["fit"][1],validation_data=seq["validation"][:2],
                        epochs=20,batch_size=256,verbose=2,
                        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=5,restore_best_weights=True)])
    lstm_seconds = time.perf_counter()-start
    model.save(out/"lstm_model.keras")
    (out/"training_history.json").write_text(json.dumps({k:[float(v) for v in vs] for k,vs in history.history.items()},indent=2))
    endpoints = seq["test"][2]
    yt = seq["test"][1]
    testX = clean["test"]
    rfp = rf.predict_proba(testX)[:,1]
    lp = model.predict(seq["test"][0],verbose=0).ravel()
    fused = .6*rfp[endpoints]+.4*lp
    isolation = IsolationForest(n_estimators=150,random_state=42,n_jobs=-1).fit(clean["fit"][y["fit"]==0])
    entropy = testX[:,FEATURES.index("entropy")]
    digits = testX[:,FEATURES.index("numeric")]/np.maximum(testX[:,0],1)
    rule = ((testX[:,0]>50).astype(int)+(entropy>4.5)+(testX[:,FEATURES.index("labels")]>5)+(digits>.4))>=2
    predictions = {"Entropy threshold":(entropy>4.5).astype(int)[endpoints],
                   "Four available feature rules":rule.astype(int)[endpoints],
                   "Isolation Forest":(isolation.predict(testX[endpoints])==-1).astype(int),
                   "Random Forest":(rfp[endpoints]>=.5).astype(int),
                   "LSTM":(lp>=.5).astype(int),"RF+LSTM fusion":(fused>=.75).astype(int)}
    probabilities = {"Random Forest":rfp[endpoints],"LSTM":lp,"RF+LSTM fusion":fused}
    metrics = [evaluate_classifier(yt,pred,probabilities.get(name),name) for name,pred in predictions.items()]
    pd.DataFrame(metrics).to_csv(out/"common_endpoint_results.csv",index=False)
    all_rf = evaluate_classifier(y["test"],(rfp>=.5).astype(int),rfp,"RF all test rows")
    (out/"rf_all_test_rows.json").write_text(json.dumps(all_rf,indent=2))
    saved = parts["test"].iloc[endpoints][["capture","source_row","timestamp","label","traffic"]].reset_index(drop=True)
    for name,pred in predictions.items(): saved[name]=pred
    saved["rf_probability"]=rfp[endpoints]; saved["lstm_probability"]=lp; saved["fusion_probability"]=fused
    saved.to_csv(out/"test_endpoint_predictions.csv",index=False)
    pd.DataFrame({"feature":FEATURES,"importance":rf.feature_importances_}).to_csv(out/"feature_importance.csv",index=False)
    fit_hash=pd.util.hash_pandas_object(pd.DataFrame(clean["fit"]),index=False)
    test_hash=pd.util.hash_pandas_object(pd.DataFrame(testX),index=False)
    overlapping=int(test_hash.isin(set(fit_hash)).sum())
    manifest={"dataset":"CIC-Bell-DNS-EXF-2021 (user-downloaded stateless feature CSVs)",
              "source_page":"https://www.unb.ca/cic/datasets/dns-exf-2021.html",
              "labels":"Inferred from Attacks/ versus Benign/ archive folders; packet truth not independently verified",
              "seed":42,"n_total":120000,"n_benign":60000,"n_attack_category":60000,
              "n_fit":86400,"n_validation":9600,"n_test":24000,
              "n_test_endpoints":len(yt),"sequence_length":20,"window_stride":20,
              "features":FEATURES,"captures":{p:sorted(g) for p,g in groups.items()},
              "fit_vs_test_shared_feature_rows":overlapping,"epochs_completed":len(history.history["loss"]),
              "rf_training_seconds":rf_seconds,"lstm_training_seconds":lstm_seconds,
              "selected_sha256":hashlib.sha256((out/"selected_120000.csv").read_bytes()).hexdigest(),
              "limitations":["Native 12-feature benchmark, not paper seven-feature pipeline reproduction",
              "No raw FQDN, source IP, or paired packet sizes: n-gram, temporal and response-ratio features unverified",
              "Homogeneous archive-category labels may include background traffic",
              "Capture holdout prevents mixing captures, but repeated feature patterns remain across captures",
              "No independent CDN dataset; FPR uses benign capture-category test endpoints",
              "No five-fold hybrid CV, live benchmark or significance claim"]}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(pd.DataFrame(metrics).to_string(index=False))
    print(json.dumps(manifest,indent=2))


if __name__=="__main__": main()
