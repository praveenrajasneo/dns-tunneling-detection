"""Final exploratory context-model search; fitting/validation/test remain separate."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
import hashlib,json,pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from real_experiment import FEATURES,sequences
from calibrate_real import context_features,select_threshold,classify
from validate_real import measure


def weight_candidates():
    # Ordering preserves paper weights first if validation performance ties.
    weights=[(.6,0.,.4)]
    for r in range(6):
        for c in range(6-r):
            item=(r/5,c/5,(5-r-c)/5)
            if item not in weights:weights.append(item)
    return weights


def main():
    from tensorflow.keras.models import load_model
    root=Path(__file__).resolve().parent;source=root/'output/real_experiment/selected_120000.csv'
    base=root/'output/real_validation';out=root/'output/context_search';out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(source);audit=json.loads((base/'fold_audit.json').read_text())
    expected=json.loads((base/'manifest.json').read_text())['source_sha256']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==expected
    records=[];settings=[];trials=[];saved_all=[]
    thresholds=[.5,.75]+[float(v) for v in np.linspace(.1,.9,17) if v not in [.5,.75]]
    grid=[(None,1),(None,3),(None,10),(8,1),(8,3),(8,10)]
    for a in audit:
        fold=a['fold'];fd=base/f'fold_{fold}'
        load=lambda name:pickle.load(open(fd/(name+'.pkl'),'rb'))
        imputer,scaler,point_rf=load('imputer'),load('scaler'),load('rf')
        parts={p:df[df.capture.isin(a[p+'_captures'])].reset_index(drop=True) for p in ['fit','validation','test']}
        clean={p:imputer.transform(d[FEATURES].to_numpy(dtype=float)) for p,d in parts.items()}
        seq={p:sequences(parts[p],scaler.transform(x).astype(np.float32)) for p,x in clean.items()}
        cx={p:context_features(s[0]) for p,s in seq.items()}
        yv=seq['validation'][1];yt=seq['test'][1]
        best=None;chosen_model=None
        for depth,leaf in grid:
            model=RandomForestClassifier(n_estimators=150,max_depth=depth,min_samples_leaf=leaf,
                                         class_weight='balanced',random_state=41+fold,n_jobs=-1)
            model.fit(cx['fit'],seq['fit'][1])
            p=model.predict_proba(cx['validation'])[:,1]
            chosen=select_threshold(yv,p,thresholds)
            trial={'fold':fold,'max_depth':depth,'min_samples_leaf':leaf,**chosen}
            trials.append(trial)
            if best is None or chosen['validation_balanced_accuracy']>best['validation_balanced_accuracy']+1e-12:
                best=trial;chosen_model=model
        cp={p:chosen_model.predict_proba(cx[p])[:,1] for p in ['validation','test']}
        lstm=load_model(fd/'lstm.keras')
        lp={p:lstm.predict(seq[p][0],verbose=0).ravel() for p in ['validation','test']}
        rp={p:point_rf.predict_proba(clean[p][seq[p][2]])[:,1] for p in ['validation','test']}
        best_mix=None
        for weights in weight_candidates():
            valp=weights[0]*rp['validation']+weights[1]*cp['validation']+weights[2]*lp['validation']
            selected=select_threshold(yv,valp,[.75]+[v for v in thresholds if v!=.75])
            trials.append({'fold':fold,'ensemble_weights':weights,**selected})
            if best_mix is None or selected['validation_balanced_accuracy']>best_mix['validation_balanced_accuracy']+1e-12:
                best_mix={**selected,'weights':weights}
        weights=best_mix['weights'];mix=weights[0]*rp['test']+weights[1]*cp['test']+weights[2]*lp['test']
        predictions={'Tuned context RF':classify(cp['test'],best),
                     'Validation-selected ensemble':classify(mix,best_mix),
                     'Original fixed fusion':((.6*rp['test']+.4*lp['test'])>=.75).astype(int)}
        saved=parts['test'].iloc[seq['test'][2]][['capture','source_row','label']].reset_index(drop=True);saved['fold']=fold
        for name,p in predictions.items():saved[name]=p;records.append({'fold':fold,'method':name,**measure(yt,p)})
        saved['context_probability']=cp['test'];saved['ensemble_probability']=mix
        saved['point_rf_probability']=rp['test'];saved['lstm_probability']=lp['test']
        saved_all.append(saved)
        foldout=out/f'fold_{fold}';foldout.mkdir(exist_ok=True)
        with (foldout/'context_rf.pkl').open('wb') as stream:pickle.dump(chosen_model,stream)
        saved.to_csv(foldout/'predictions.csv',index=False)
        settings.append({'fold':fold,'context_model':best,'ensemble':best_mix})
        (out/'selected_settings.json').write_text(json.dumps(settings,indent=2))
        (out/'all_validation_trials.json').write_text(json.dumps(trials,indent=2))
        pd.DataFrame(records).to_csv(out/'fold_results.csv',index=False)
        print('SEARCH FOLD',fold,'COMPLETE',flush=True)
    oof=pd.concat(saved_all,ignore_index=True)
    assert len(oof)==6000 and not oof.duplicated(['capture','source_row']).any()
    oof.to_csv(out/'out_of_fold_predictions.csv',index=False)
    results=pd.DataFrame([{'method':name,**measure(oof.label,oof[name])} for name in predictions])
    results.to_csv(out/'pooled_results.csv',index=False)
    manifest={'source_sha256':expected,'test_endpoints':6000,'context_grid':grid,'trees':150,
              'context_features':'Mean and standard deviation of 12 native features across 20 rows',
              'weights_order':['point RF','context RF','LSTM'],'weight_candidates':weight_candidates(),
              'threshold_candidates':thresholds,'selection':'Validation balanced accuracy only; first candidate on ties',
              'status':'Exploratory reuse of previously observed capture folds; not independent validation',
              'limits':'Archive-derived labels, repeated patterns, 12 native features; original seven-feature/independent CDN claims remain unverified'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    table='| Method | Accuracy (%) | Precision | Recall | F1 | Benign-category FPR (%) |\n|---|---:|---:|---:|---:|---:|\n'
    for _,r in results.iterrows():table+=f'| {r.method} | {r.accuracy_pct:.2f} | {r.precision:.4f} | {r.recall:.4f} | {r.f1:.4f} | {r.fpr_pct:.2f} |\n'
    text=f"""# Further context-model optimization: actual measured outcomes

This is an exploratory extension on the existing CIC-Bell-DNS-EXF-2021
120,000-row native-feature subset. It reuses previously observed capture folds;
it is not a new independent validation. All readings use the same 6,000 held-out
20-row window endpoints, with 3,000 targets per archive category.

## Measured results

{table}

## Selection protocol

Each fold fits six context RF candidates: 150 trees, depth unlimited or 8,
minimum leaf size 1, 3 or 10, balanced class weights. Inputs summarize the same
20-row/12-feature context seen by LSTM, using 24 means and standard deviations.
The context model and probability cutoff are selected only on that fold's
validation captures. Fitting preprocessing remains unchanged and training-only.

An additional ensemble considers point RF, context RF and the already-trained
LSTM. Weights are a .2-step simplex plus the original .6/0/.4 weights. Thresholds
are .1 through .9 in .05 steps, plus explicitly ordered .5/.75. Validation
balanced accuracy chooses weights/cutoff; ties preserve first-declared settings.
Different folds may choose different weights or even zero-weight components.
Do not describe the chosen ensemble as the original two-model paper fusion.

All candidate validation scores are retained in all_validation_trials.json;
selected_settings.json records fold-specific choices. All test decisions are
retained, including changes that reduce performance. Test outcomes do not select
grid candidates, but the decision to run this extension followed earlier test
inspection, making its conclusions exploratory rather than confirmatory.

## Interpretation

Compare accuracy AND FPR; a higher accuracy alone does not establish a better
detector. A small difference among 6,000 dependent capture-category endpoints
does not establish a meaningful scientific improvement. Keep the fixed-method
five-fold readings as the primary recorded result, and report this as an
exploratory optimization study. The source CSV limitations remain: archive labels
are not independently verified malicious-packet labels, repeated patterns are
common, and homogeneous windows can favor contextual models. No independently
collected dataset or new capture is introduced here.

PCAPs are still required for the original seven-feature pipeline. No independent
CDN FPR, low-rate attack, significance, ablation or live-runtime claim has been
established. Do not adjust or round results toward the original paper's numbers.

Reproduce with `python optimize_context.py`. Earlier results and deployed models
are preserved separately.
"""
    (out/'FURTHER_RESULTS.md').write_text(text,encoding='utf-8')
    print(table)


if __name__=='__main__':main()
