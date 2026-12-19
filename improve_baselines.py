"""Exploratory baseline improvements; original methods retained, context variants named.

All model/cutoff selection uses capture-disjoint validation data only.
Same previously observed subset: this is not a fresh independent evaluation.
"""
from pathlib import Path
import hashlib,json,pickle,itertools
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.ensemble import IsolationForest
from real_experiment import FEATURES,sequences
from calibrate_real import balanced_score,select_threshold,classify,context_features
from validate_real import measure


def four_features(x):
    return np.column_stack([x[:,0],x[:,FEATURES.index('entropy')],x[:,FEATURES.index('labels')],
                            x[:,FEATURES.index('numeric')]/np.maximum(x[:,0],1)])


def interval_predict(values,setting):
    inside=(values>=float(setting['low']))&(values<=float(setting['high']))
    return (inside if setting['inside_positive'] else ~inside).astype(int)


def select_interval(fit_values,validation_values,y):
    # Boundaries originate only from fitting data; labels select on validation.
    bounds=np.unique(np.r_[-np.inf,np.quantile(fit_values,np.linspace(0,1,41)),np.inf])
    best=None;trials=[]
    for lo,hi in itertools.combinations(bounds,2):
        for positive in (True,False):
            s={'low':float(lo),'high':float(hi),'inside_positive':positive}
            score=balanced_score(y,interval_predict(validation_values,s))
            trials.append({**s,'validation_balanced_accuracy':score})
            if best is None or score>best['validation_balanced_accuracy']+1e-12:
                best={**s,'validation_balanced_accuracy':score}
    return best,trials


def json_safe(obj):
    if isinstance(obj,float) and not np.isfinite(obj): return 'Infinity' if obj>0 else '-Infinity'
    if isinstance(obj,dict):return {k:json_safe(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [json_safe(v) for v in obj]
    return obj


def tree_search(fit_x,fit_y,val_x,val_y,seed):
    best=None;best_model=None;trials=[]
    for depth,leaf in itertools.product([1,2,3,4,6],[5,20,100]):
        model=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=leaf,class_weight='balanced',random_state=seed)
        model.fit(fit_x,fit_y)
        p=model.predict_proba(val_x)[:,1]
        setting=select_threshold(val_y,p,[.5,.25,.75,.1,.9])
        candidate={'max_depth':depth,'min_samples_leaf':leaf,**setting};trials.append(candidate)
        if best is None or setting['validation_balanced_accuracy']>best['validation_balanced_accuracy']+1e-12:
            best=candidate;best_model=model
    return best_model,best,trials


def isolation_search(fit_benign,val_x,val_y,seed):
    best=None;best_model=None;trials=[]
    for samples,features in itertools.product([128,512,2048],[1.,.5]):
        model=IsolationForest(n_estimators=200,max_samples=min(samples,len(fit_benign)),max_features=features,
                              random_state=seed,n_jobs=-1).fit(fit_benign)
        fitting=-model.score_samples(fit_benign)
        val=-model.score_samples(val_x)
        thresholds=np.unique(np.r_[-model.offset_,np.quantile(fitting,np.linspace(0,1,51))])
        setting=select_threshold(val_y,val,thresholds)
        candidate={'max_samples':min(samples,len(fit_benign)),'max_features':features,**setting};trials.append(candidate)
        if best is None or setting['validation_balanced_accuracy']>best['validation_balanced_accuracy']+1e-12:
            best=candidate;best_model=model
    return best_model,best,trials


def main():
    root=Path(__file__).resolve().parent;source=root/'output/real_experiment/selected_120000.csv'
    base=root/'output/real_validation';out=root/'output/baseline_improvements';out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(source);original=json.loads((base/'manifest.json').read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest()==original['source_sha256']
    audit=json.loads((base/'fold_audit.json').read_text());records=[];settings=[];all_rows=[]
    for a in audit:
        fold=a['fold'];fd=base/f'fold_{fold}';foldout=out/f'fold_{fold}';foldout.mkdir(exist_ok=True)
        imputer=pickle.load(open(fd/'imputer.pkl','rb'))
        parts={p:df[df.capture.isin(a[p+'_captures'])].reset_index(drop=True) for p in ['fit','validation','test']}
        clean={p:imputer.transform(d[FEATURES].to_numpy(dtype=float)) for p,d in parts.items()}
        seq={p:sequences(parts[p],x) for p,x in clean.items()}
        point={p:four_features(x) for p,x in clean.items()}
        pseq={p:sequences(parts[p],x) for p,x in point.items()}
        end={p:s[2] for p,s in seq.items()};yv=seq['validation'][1];yt=seq['test'][1]
        cx={p:context_features(s[0]) for p,s in seq.items()}
        c4={p:context_features(s[0]) for p,s in pseq.items()}
        ce={p:context_features(s[0][:,:,[1]]) for p,s in pseq.items()}
        saved=parts['test'].iloc[end['test']][['capture','source_row','label']].reset_index(drop=True);saved['fold']=fold
        chosen={};trial_audit={}
        entropyfit=point['fit'][:,1];entropyval=point['validation'][end['validation'],1]
        interval,trials=select_interval(entropyfit,entropyval,yv)
        pred={'Entropy interval (point)':interval_predict(point['test'][end['test'],1],interval)}
        chosen['Entropy interval (point)']=interval;trial_audit['entropy_interval']=trials
        specifications=[('Four-feature rule tree (point)',point['fit'],parts['fit'].label.to_numpy(),point['validation'][end['validation']],point['test'][end['test']],
                         ['query_length','entropy','labels','digit_ratio']),
                        ('Entropy rule tree (20-row context)',ce['fit'],seq['fit'][1],ce['validation'],ce['test'],['entropy_mean','entropy_std']),
                        ('Four-feature rule tree (20-row context)',c4['fit'],seq['fit'][1],c4['validation'],c4['test'],
                         ['length_mean','entropy_mean','labels_mean','digits_mean','length_std','entropy_std','labels_std','digits_std'])]
        for name,xf,yf,xv,xt,names in specifications:
            model,setting,trials=tree_search(xf,yf,xv,yv,41+fold)
            pred[name]=classify(model.predict_proba(xt)[:,1],setting)
            chosen[name]=setting;trial_audit[name]=trials
            key=name.replace(' ','_').replace('(','').replace(')','')
            with (foldout/(key+'.pkl')).open('wb') as stream:pickle.dump(model,stream)
            (foldout/(key+'_rules.txt')).write_text(export_text(model,feature_names=names),encoding='utf-8')
        for name,xf,xv,xt,mask in [
            ('Isolation Forest tuned (point)',clean['fit'],clean['validation'][end['validation']],clean['test'][end['test']],parts['fit'].label.eq(0).to_numpy()),
            ('Isolation Forest tuned (20-row context)',cx['fit'],cx['validation'],cx['test'],seq['fit'][1]==0)]:
            model,setting,trials=isolation_search(xf[mask],xv,yv,41+fold)
            pred[name]=classify(-model.score_samples(xt),setting)
            chosen[name]=setting;trial_audit[name]=trials
            key=name.replace(' ','_').replace('(','').replace(')','')
            with (foldout/(key+'.pkl')).open('wb') as stream:pickle.dump(model,stream)
        for name,p in pred.items():
            saved[name]=p;records.append({'fold':fold,'method':name,**measure(yt,p)})
        saved.to_csv(foldout/'predictions.csv',index=False);all_rows.append(saved)
        settings.append({'fold':fold,'selected_on_validation':chosen})
        (foldout/'all_validation_candidates.json').write_text(json.dumps(json_safe(trial_audit),indent=2,allow_nan=False))
        (out/'settings.json').write_text(json.dumps(json_safe(settings),indent=2,allow_nan=False))
        pd.DataFrame(records).to_csv(out/'fold_results.csv',index=False)
        print('BASELINE FOLD',fold,'COMPLETE',flush=True)
    oof=pd.concat(all_rows,ignore_index=True)
    assert len(oof)==6000 and not oof.duplicated(['capture','source_row']).any()
    oof.to_csv(out/'out_of_fold_predictions.csv',index=False)
    results=pd.DataFrame([{'method':name,**measure(oof.label,oof[name])} for name in pred])
    results.to_csv(out/'pooled_results.csv',index=False)
    manifest={'source_sha256':original['source_sha256'],'n_rows':120000,'n_test_endpoints':6000,
              'protocol':'Same five capture-held-out folds; selection uses validation balanced accuracy only',
              'entropy_interval_candidates':'Fitting-data 41 quantiles plus +/- infinity; inside or outside interval',
              'tree_candidates':'depth 1,2,3,4,6; minimum leaf 5,20,100; balanced classes; validation cutoffs .5,.25,.75,.1,.9',
              'isolation_candidates':'200 trees; max_samples 128,512,2048 capped at benign fit count; max_features 1,.5; benign-fit 51 anomaly quantiles + default cutoff',
              'context_features':'20-row means/stds; 2 entropy inputs, 8 four-feature rule inputs, 24 native Isolation Forest inputs',
              'status':'Exploratory repeated use of observed folds; no independent confirmation',
              'limitations':original['limitations']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(results.to_string(index=False))


if __name__=='__main__':main()
