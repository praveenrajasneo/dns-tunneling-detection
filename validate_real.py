"""Five capture-held-out folds on the fixed real CSV subset; no test-score tuning."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
import argparse
import json
import pickle
import hashlib
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from real_experiment import FEATURES, context_features, load_archives, select_benchmark_parts, sequences


def assign_folds(df):
    """Greedy allocation balances row loads within each archive class by capture."""
    assignment={}
    for label in (0,1):
        counts=df[df.label==label].groupby('capture').size().sort_values(ascending=False)
        load=[0]*5
        for capture,n in counts.items():
            fold=int(np.argmin(load));assignment[capture]=fold;load[fold]+=int(n)
    return assignment


def measure(y,pred,prob=None):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'accuracy_pct':float(accuracy_score(y,pred)*100),
            'precision':float(tp/(tp+fp)) if tp+fp else None,
            'recall':float(recall_score(y,pred,zero_division=0)),
            'f1':float(f1_score(y,pred,zero_division=0)),
            'fpr_pct':float(100*fp/(tn+fp)) if tn+fp else None,
            'auc':float(roc_auc_score(y,prob)) if prob is not None and len(np.unique(y))==2 else None,
            'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'n':len(y)}


def main():
    root=Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--archives-dir', type=Path, help='Directory containing the five source ZIPs')
    inputs.add_argument('--subset', type=Path, help='Previously generated selected_120000.csv')
    parser.add_argument('--output', type=Path, default=root/'output/real_validation')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    source = args.subset or root/'output/real_experiment/selected_120000.csv'
    if args.archives_dir:
        records, archives, inventory = load_archives(args.archives_dir)
        subset = pd.concat(select_benchmark_parts(records).values(), ignore_index=True)
        source = out/'selected_120000.csv'
        subset.to_csv(source, index=False)
        (out/'source_archives.json').write_text(json.dumps(archives, indent=2), encoding='utf-8')
        pd.DataFrame(inventory).to_csv(out/'source_inventory.csv', index=False)
        del records, subset
    if not source.is_file():
        parser.error(f'Subset not found: {source}. Supply --archives-dir or --subset.')
    df=pd.read_csv(source)
    required = set(FEATURES + ['capture', 'source_row', 'timestamp', 'label', 'traffic'])
    if missing := required.difference(df.columns):
        parser.error(f'Missing subset columns: {", ".join(sorted(missing))}')
    if (df.label.value_counts().to_dict() != {0: 60000, 1: 60000}
            or len(df) != 120000 or df.capture.isna().any()
            or df.capture.nunique() != 18
            or df.groupby('capture').label.nunique().gt(1).any()):
        parser.error('Expected 18 single-category captures with 60,000 rows per class.')
    for capture, group in df.groupby('capture', sort=False):
        rows = pd.to_numeric(group.source_row, errors='coerce')
        if len(rows) % 20 or rows.isna().any() or not rows.diff().iloc[1:].eq(1).all():
            parser.error(f'{capture} must contain ordered, consecutive rows in complete 20-row blocks.')
    if df.groupby('label').capture.nunique().lt(5).any():
        parser.error('Expected at least five captures per class for the held-out folds.')
    import tensorflow as tf
    from classifiers import build_lstm
    assignment=assign_folds(df)
    (out/'capture_folds.json').write_text(json.dumps(assignment,indent=2))
    all_predictions=[];fold_results=[];audit=[]
    for fold in range(5):
        tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(42+fold)
        test_groups={g for g,f in assignment.items() if f==fold}
        remaining=df[~df.capture.isin(test_groups)]
        val_groups=set()
        for label in (0,1):
            counts=remaining[remaining.label==label].groupby('capture').size()
            val_groups.add(counts.idxmax())
        fit_groups=set(remaining.capture)-val_groups
        assert not (fit_groups&test_groups or fit_groups&val_groups or val_groups&test_groups)
        parts={name:df[df.capture.isin(groups)].reset_index(drop=True) for name,groups in
               [('fit',fit_groups),('validation',val_groups),('test',test_groups)]}
        x={p:d[FEATURES].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).to_numpy(dtype=float) for p,d in parts.items()}
        imputer=SimpleImputer(strategy='median').fit(x['fit'])
        clean={p:imputer.transform(v) for p,v in x.items()}
        scaler=StandardScaler().fit(clean['fit'])
        seq={p:sequences(parts[p],scaler.transform(v).astype(np.float32)) for p,v in clean.items()}
        rf_params = dict(n_estimators=150, class_weight='balanced', random_state=42+fold, n_jobs=-1)
        rf = RandomForestClassifier(**rf_params)
        start = time.perf_counter()
        rf.fit(clean['fit'], parts['fit'].label)
        rf_seconds=time.perf_counter()-start
        # Use the same 20 scaled rows as LSTM, summarized across time.
        window_rf = RandomForestClassifier(**rf_params)
        window_rf.fit(context_features(seq['fit'][0]), seq['fit'][1])
        model=build_lstm(n_features=len(FEATURES))
        labels=seq['fit'][1]
        weights={c:float(len(labels)/(2*np.sum(labels==c))) for c in (0,1)}
        start=time.perf_counter()
        history=model.fit(seq['fit'][0],labels,validation_data=seq['validation'][:2],epochs=20,batch_size=256,
                          class_weight=weights,verbose=2,
                          callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=5,restore_best_weights=True)])
        seconds=time.perf_counter()-start
        fd=out/f'fold_{fold+1}';fd.mkdir(exist_ok=True)
        model.save(fd/'lstm.keras')
        for name,obj in [('rf',rf),('window_rf',window_rf),('imputer',imputer),('scaler',scaler)]:
            with (fd/f'{name}.pkl').open('wb') as stream:pickle.dump(obj,stream)
        (fd/'history.json').write_text(json.dumps({k:[float(v) for v in vs] for k,vs in history.history.items()},indent=2))
        end=seq['test'][2];y=seq['test'][1];xt=clean['test'][end]
        rp=rf.predict_proba(xt)[:,1];lp=model.predict(seq['test'][0],verbose=0).ravel();fp=.6*rp+.4*lp
        wp = window_rf.predict_proba(context_features(seq['test'][0]))[:, 1]
        iso=IsolationForest(n_estimators=150,random_state=42+fold,n_jobs=-1).fit(clean['fit'][parts['fit'].label.eq(0)])
        entropy=xt[:,FEATURES.index('entropy')]
        digit=xt[:,FEATURES.index('numeric')]/np.maximum(xt[:,0],1)
        rule=((xt[:,0]>50).astype(int)+(entropy>4.5)+(xt[:,FEATURES.index('labels')]>5)+(digit>.4))>=2
        pred={'Entropy':(entropy>4.5).astype(int),'Four-feature rules':rule.astype(int),
              'Isolation Forest':(iso.predict(xt)==-1).astype(int),
              'Random Forest':(rp>=.5).astype(int),'RF, 20-row summaries':(wp>=.5).astype(int),
              'LSTM':(lp>=.5).astype(int),'RF+LSTM fusion':(fp>=.75).astype(int)}
        prob={'Random Forest':rp,'RF, 20-row summaries':wp,'LSTM':lp,'RF+LSTM fusion':fp}
        saved=parts['test'].iloc[end][['capture','source_row','timestamp','label','traffic']].reset_index(drop=True)
        saved['fold']=fold+1
        fit_hash=set(pd.util.hash_pandas_object(pd.DataFrame(x['fit']),index=False))
        test_hash=pd.util.hash_pandas_object(pd.DataFrame(x['test']),index=False)
        saved['unseen_endpoint_pattern']=~test_hash.iloc[end].isin(fit_hash).to_numpy()
        for name,p in pred.items():
            saved[name]=p
            if name in prob:saved[name+' probability']=prob[name]
            fold_results.append({'fold':fold+1,'method':name,**measure(y,p,prob.get(name))})
        saved.to_csv(fd/'predictions.csv',index=False);all_predictions.append(saved)
        audit.append({'fold':fold+1,'fit_rows':len(parts['fit']),'validation_rows':len(parts['validation']),
                      'test_rows':len(parts['test']),'test_windows':len(y),'epochs':len(history.history['loss']),
                      'fit_captures':sorted(fit_groups),'validation_captures':sorted(val_groups),'test_captures':sorted(test_groups),
                      'rf_training_seconds':rf_seconds,'lstm_training_seconds':seconds,
                      'unseen_test_rows':int((~test_hash.isin(fit_hash)).sum()),
                      'unseen_endpoint_patterns':int(saved.unseen_endpoint_pattern.sum())})
        pd.DataFrame(fold_results).to_csv(out/'fold_results.csv',index=False)
        (out/'fold_audit.json').write_text(json.dumps(audit,indent=2))
        print(f'FOLD {fold+1} COMPLETE',json.dumps(measure(y,pred['RF+LSTM fusion'],fp)),flush=True)
    oof=pd.concat(all_predictions,ignore_index=True)
    assert len(oof)==6000 and not oof.duplicated(['capture','source_row']).any()
    assert oof.label.value_counts().to_dict() == {0: 3000, 1: 3000}
    assert set(oof.capture)==set(df.capture)
    oof.to_csv(out/'out_of_fold_predictions.csv',index=False)
    result=[]
    for name in pred:
        key=name+' probability';p=oof[key] if key in oof else None
        result.append({'method':name,**measure(oof.label,oof[name],p)})
    pd.DataFrame(result).to_csv(out/'pooled_results.csv',index=False)
    novelty=oof[oof.unseen_endpoint_pattern]
    novel=[]
    if len(novelty):
        for name in pred:
            novel.append({'method':name,**measure(novelty.label,novelty[name])})
        pd.DataFrame(novel).to_csv(out/'unseen_pattern_results.csv',index=False)
    manifest={'dataset':'CIC-Bell-DNS-EXF-2021 stateless CSV subset; archive-category labels',
              'n_rows':len(df),'n_captures':df.capture.nunique(),'n_oof_windows':len(oof),
              'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
              'protocol':'Five greedy class-balanced capture-held-out folds; largest remaining capture per class for validation',
              'seed_base':42,'features':FEATURES,'lstm_class_weights':'balanced per fitting fold',
              'window_length':20,'window_stride':20,'fusion_threshold':.75,'fusion_weights':[.6,.4],
              'fusion_inputs':['single-row RF', '20-row LSTM'],
              'window_rf_features':'Mean and population standard deviation of each of 12 scaled features',
              'window_rf_threshold':.5,
              'unseen_endpoint_count':len(novelty),'unseen_endpoint_benign':int(novelty.label.eq(0).sum()),
              'unseen_endpoint_attack':int(novelty.label.eq(1).sum()),
              'limitations':['Archive-derived labels are not independently verified packet truth',
              'Native 12 features; not reproduction of the seven-feature CDN-aware paper pipeline',
              'Repeated vectors and homogeneous archive-labelled windows limit generalization',
              'Reuses same subset for robustness; not an additional independent dataset',
              'No independent CDN samples, raw packet labels, live performance or confidence claim']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(pd.DataFrame(result).to_string(index=False))


if __name__=='__main__':main()
