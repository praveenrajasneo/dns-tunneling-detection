"""Exploratory validation-only calibration and a context-matched RF comparator.

Reuses published capture folds; does not constitute a fresh independent test.
Candidate thresholds are selected on validation endpoints, never test scores.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
import hashlib,json,pickle,itertools
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier,IsolationForest
from real_experiment import FEATURES, context_features, sequences
from validate_real import measure


def balanced_score(y,pred):
    y=np.asarray(y);pred=np.asarray(pred)
    return float(np.mean([np.mean(pred[y==c]==c) for c in (0,1)]))


def select_threshold(y,values,candidates,directions=('high',)):
    best=None
    for direction in directions:
        for threshold in candidates:
            pred=values>=threshold if direction=='high' else values<=threshold
            score=balanced_score(y,pred)
            if best is None or score>best['validation_balanced_accuracy']+1e-12:
                best={'threshold':float(threshold),'direction':direction,'validation_balanced_accuracy':score}
    return best


def classify(values,setting):
    return (values>=setting['threshold'] if setting['direction']=='high' else values<=setting['threshold']).astype(int)


def rule_predictions(x,thresholds,minimum):
    digit=x[:,FEATURES.index('numeric')]/np.maximum(x[:,0],1)
    selected=np.column_stack([x[:,0],x[:,FEATURES.index('entropy')],x[:,FEATURES.index('labels')],digit])
    return ((selected>thresholds).sum(axis=1)>=minimum).astype(int)


def main():
    from tensorflow.keras.models import load_model
    root=Path(__file__).resolve().parent
    source=root/'output/real_experiment/selected_120000.csv'
    base=root/'output/real_validation'
    out=root/'output/calibrated_validation';out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(source)
    baseline_manifest=json.loads((base/'manifest.json').read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest()==baseline_manifest['source_sha256']
    audit=json.loads((base/'fold_audit.json').read_text())
    all_rows=[];records=[];settings=[]
    for entry in audit:
        fold=entry['fold'];fd=base/f'fold_{fold}'
        load=lambda name:pickle.load(open(fd/(name+'.pkl'),'rb'))
        imputer,scaler,rf=load('imputer'),load('scaler'),load('rf')
        model=load_model(fd/'lstm.keras')
        parts={p:df[df.capture.isin(entry[p+'_captures'])].reset_index(drop=True) for p in ['fit','validation','test']}
        clean={p:imputer.transform(d[FEATURES].to_numpy(dtype=float)) for p,d in parts.items()}
        seq={p:sequences(parts[p],scaler.transform(x).astype(np.float32)) for p,x in clean.items()}
        endpoints={p:clean[p][seq[p][2]] for p in parts}
        yv=seq['validation'][1];yt=seq['test'][1]
        rp={p:rf.predict_proba(endpoints[p])[:,1] for p in ['validation','test']}
        lp={p:model.predict(seq[p][0],verbose=0).ravel() for p in ['validation','test']}
        thresholds=[.5,.75]+[float(v) for v in np.linspace(.05,.95,19) if v not in [.5,.75]]
        chosen={}
        chosen['RF calibrated']=select_threshold(yv,rp['validation'],thresholds)
        fusion={p:.6*rp[p]+.4*lp[p] for p in ['validation','test']}
        chosen['Fusion calibrated']=select_threshold(yv,fusion['validation'],[.75]+[v for v in thresholds if v!=.75])
        entropy_index=FEATURES.index('entropy')
        ev=endpoints['validation'][:,entropy_index]
        chosen['Entropy calibrated']=select_threshold(yv,ev,np.unique(np.r_[4.5,np.quantile(ev,np.linspace(0,1,101))]),('high','low'))
        best_rules=None
        for query,entropy,depth,digits,minimum in itertools.product([50,30,40],[4.5,3.5,3.0],[5,4],[.4,.3,.15],[2,1,3,4]):
            thresholds4=[query,entropy,depth,digits]
            score=balanced_score(yv,rule_predictions(endpoints['validation'],thresholds4,minimum))
            if best_rules is None or score>best_rules['validation_balanced_accuracy']+1e-12:
                best_rules={'thresholds':thresholds4,'minimum':minimum,'validation_balanced_accuracy':score}
        chosen['Four-feature rules calibrated']=best_rules
        iso=IsolationForest(n_estimators=150,random_state=42+fold-1,n_jobs=-1).fit(clean['fit'][parts['fit'].label.eq(0)])
        iso_scores={p:-iso.score_samples(endpoints[p]) for p in ['validation','test']}
        chosen['Isolation Forest calibrated']=select_threshold(yv,iso_scores['validation'],np.quantile(-iso.score_samples(clean['fit'][parts['fit'].label.eq(0)]),[.99,.975,.95,.9,.8,.7,.6,.5]))
        window_rf=RandomForestClassifier(n_estimators=150,class_weight='balanced',random_state=42+fold-1,n_jobs=-1)
        window_rf.fit(context_features(seq['fit'][0]),seq['fit'][1])
        wp={p:window_rf.predict_proba(context_features(seq[p][0]))[:,1] for p in ['validation','test']}
        chosen['Context RF calibrated']=select_threshold(yv,wp['validation'],thresholds)
        pred={'Entropy calibrated':classify(endpoints['test'][:,entropy_index],chosen['Entropy calibrated']),
              'Four-feature rules calibrated':rule_predictions(endpoints['test'],best_rules['thresholds'],best_rules['minimum']),
              'Isolation Forest calibrated':classify(iso_scores['test'],chosen['Isolation Forest calibrated']),
              'RF calibrated':classify(rp['test'],chosen['RF calibrated']),
              'Context RF fixed 0.5':(wp['test']>=.5).astype(int),
              'Context RF calibrated':classify(wp['test'],chosen['Context RF calibrated']),
              'LSTM fixed 0.5':(lp['test']>=.5).astype(int),
              'Fusion fixed 0.75':(fusion['test']>=.75).astype(int),
              'Fusion calibrated':classify(fusion['test'],chosen['Fusion calibrated'])}
        saved=parts['test'].iloc[seq['test'][2]][['capture','source_row','label','traffic']].reset_index(drop=True)
        saved['fold']=fold
        for name,p in pred.items():
            saved[name]=p;records.append({'fold':fold,'method':name,**measure(yt,p)})
        saved['context_rf_probability']=wp['test'];saved['rf_probability']=rp['test'];saved['fusion_probability']=fusion['test']
        saved['lstm_probability']=lp['test']
        all_rows.append(saved);settings.append({'fold':fold,'chosen_on_validation_only':chosen})
        foldout=out/f'fold_{fold}';foldout.mkdir(exist_ok=True)
        with (foldout/'context_rf.pkl').open('wb') as stream:pickle.dump(window_rf,stream)
        saved.to_csv(foldout/'predictions.csv',index=False)
        (out/'settings.json').write_text(json.dumps(settings,indent=2))
        pd.DataFrame(records).to_csv(out/'fold_results.csv',index=False)
        print('CALIBRATION FOLD',fold,'COMPLETE',flush=True)
    oof=pd.concat(all_rows,ignore_index=True)
    assert len(oof)==6000 and not oof.duplicated(['capture','source_row']).any()
    oof.to_csv(out/'out_of_fold_predictions.csv',index=False)
    results=[{'method':name,**measure(oof.label,oof[name])} for name in pred]
    pd.DataFrame(results).to_csv(out/'pooled_results.csv',index=False)
    entropy_summary=df.groupby('label').entropy.describe(percentiles=[.05,.5,.95])
    entropy_summary.to_csv(out/'entropy_distribution.csv')
    manifest={'source_sha256':baseline_manifest['source_sha256'],'n_rows':len(df),'n_test_endpoints':len(oof),
              'n_folds':5,'features':FEATURES,'context_rf_features':'20-row mean and standard deviation of each of 12 scaled native features',
              'selection_objective':'validation balanced accuracy; deterministic first-candidate ties',
              'status':'Exploratory extension after earlier fold results were observed; not a fresh independent test',
              'entropy_threshold_candidates':'validation 101 quantiles plus 4.5, either direction',
              'rf_probability_candidates':thresholds,'rule_candidates':'3 query x 3 entropy x 2 depth x 3 digit x 4 score cutoffs = 216',
              'limitations':baseline_manifest['limitations']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(pd.DataFrame(results).to_string(index=False))


if __name__=='__main__':main()
