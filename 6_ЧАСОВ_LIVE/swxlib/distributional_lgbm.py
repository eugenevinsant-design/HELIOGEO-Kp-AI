"""Versioned causal Kp distribution models: LightGBM, physical GLM, transitions."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from swx_transformer.config import Config
from swx_transformer.data import split_bounds, context_quality, FeatureScaler
from swx_transformer.features import StormFeatures
from swxlib.dataset import load_hourly_frame, hourly_grid
from swxlib.probability import normalize_mass, apply_temperature, fit_temperature, decision_thresholds, distribution_metrics, fit_mixture_weights, summarize_mass, mix_available

SCHEMA='distributional_lgbm_v2'
HORIZONS=(3,6,10,24)
BASE_MODELS=('lgbm','physics','transition')
PHYSICAL=['speed','density','bt','bz_gsm','by_gsm','dst','kp_available','newell_log','epsilon_log','dynamic_pressure_npa','viscous_log','southward_bz_integral_6h','southward_bz_integral_24h','newell_log_mean_6h','newell_log_mean_24h','season_sin','season_cos']


def _causal_extra_features(base):
    """Add causal rolling/EWM/trend features available for every horizon.

    Every transformation is backward-looking on the already lagged causal base
    frame (``observation_lag_hours`` was applied by ``StormFeatures``), so the
    feature row at issue ``t`` depends only on observations through ``t-1h``.
    """
    out = {}
    eps = 1e-6
    for name in ('newell_log', 'epsilon_log', 'speed', 'bz_gsm', 'density',
                 'dynamic_pressure_npa', 'dst', 'kp_available'):
        if name not in base:
            continue
        s = base[name]
        for w in (3, 6, 12, 24, 48):
            r = s.rolling(w, min_periods=max(2, w // 2))
            out[f'{name}_rmean_{w}h'] = r.mean()
            if w in (12, 24, 48):
                out[f'{name}_rmax_{w}h'] = r.max()
                out[f'{name}_rmin_{w}h'] = r.min()
    for name in ('newell_log', 'speed', 'bz_gsm', 'density', 'kp_available',
                 'dst', 'dynamic_pressure_npa'):
        if name not in base:
            continue
        for span in (3, 12, 48):
            out[f'{name}_ewm_{span}h'] = base[name].ewm(
                span=span, adjust=False, min_periods=2).mean()
    for name in ('newell_log', 'epsilon_log', 'speed', 'bz_gsm', 'density',
                 'dst', 'kp_available', 'dynamic_pressure_npa'):
        if name not in base:
            continue
        for lag in (1, 3, 6, 12):
            lag_col = f'{name}_lag{lag}h'
            if lag_col in base:
                out[f'{name}_newdelta_{lag}h'] = base[name] - base[lag_col]
        for w in (6, 24):
            out[f'{name}_anom_{w}h'] = base[name] - out[f'{name}_rmean_{w}h']
    for name in ('newell_log', 'speed', 'kp_available', 'dst', 'dynamic_pressure_npa'):
        if f'{name}_ewm_3h' in out and f'{name}_ewm_48h' in out:
            out[f'{name}_fastslow'] = out[f'{name}_ewm_3h'] - out[f'{name}_ewm_48h']
    for w in (3, 12, 48):
        out[f'bz_south_mean_{w}h'] = base['bz_south_abs'].rolling(
            w, min_periods=max(2, w // 2)).mean()
        out[f'bz_north_mean_{w}h'] = np.maximum(base['bz_gsm'], 0.0).rolling(
            w, min_periods=max(2, w // 2)).mean()
    kp = base['kp_available']
    out['kp_delta_3h_new'] = kp - base.get('kp_available_lag3h', kp.shift(3))
    out['kp_delta_24h_new'] = kp - base.get('kp_available_lag24h', kp.shift(24))
    out['kp_ge4_count_24h'] = (kp >= 4.0).astype(float).rolling(24, min_periods=6).sum()
    out['kp_ge5_count_24h'] = (kp >= 5.0).astype(float).rolling(24, min_periods=6).sum()
    out['kp_ge5_count_48h'] = (kp >= 5.0).astype(float).rolling(48, min_periods=12).sum()
    out['kp_max_24h'] = kp.rolling(24, min_periods=6).max()
    out['kp_max_48h'] = kp.rolling(48, min_periods=12).max()
    out['newell_x_speed'] = base['newell_log'] * base['speed']
    out['newell_x_kp'] = base['newell_log'] * kp
    out['south_bz_x_speed'] = base['bz_south_abs'] * base['speed']
    out['dst_min_24h'] = base['dst'].rolling(24, min_periods=6).min()
    out['dynp_ratio_6_24'] = (out['dynamic_pressure_npa_rmean_6h'] /
                               (out['dynamic_pressure_npa_rmean_24h'] + eps))
    out['speed_ratio_6_24'] = out['speed_rmean_6h'] / (out['speed_rmean_24h'] + eps)
    # Linear projection of recent solar-wind trends through the target bin.
    for name in ('speed', 'bz_gsm', 'newell_log', 'density'):
        col = base.get(f'{name}_lag3h')
        if col is not None:
            slope = (base[name] - col) / 3.0
            for h in (4, 5, 6):
                out[f'{name}_proj_{h}h'] = np.clip(base[name] + slope * h, -1e6, 1e6)
    return pd.DataFrame(out, index=base.index)


def make_features(raw, config):
    raw=hourly_grid(raw)
    base=StormFeatures(config).compute(raw)
    day_fraction=(base.index.dayofyear.to_numpy(dtype=float)-1+base.index.hour.to_numpy()/24)/365.25
    base['season_sin']=np.sin(2*np.pi*day_fraction)
    base['season_cos']=np.cos(2*np.pi*day_fraction)
    for lag in (1,3,6,12,24):
        for name in ('speed','bz_gsm','density','dst','kp_available','newell_log','dynamic_pressure_npa'):
            base[f'{name}_lag{lag}h']=base[name].shift(lag)
    base['kp_recurrence_27d']=base['kp_available'].shift(27*24)
    for name in ('sunspot_number_raw','solar_flux_f107_raw'):
        if name in raw:
            daily=raw[name].resample('1D').first().shift(2)
            base[f'{name}_delayed_2d']=daily.reindex(base.index.normalize()).to_numpy()
        else:
            base[f'{name}_delayed_2d']=np.nan
    base = pd.concat([base, _causal_extra_features(base)], axis=1)
    return base.replace([np.inf,-np.inf],np.nan)


def make_splits(raw,config):
    raw=hourly_grid(raw)
    if 'kp' not in raw:
        raise ValueError('Kp verification truth required')
    f=make_features(raw,config)
    kp=raw['kp'].where(raw['kp'].between(0,9))
    y=pd.DataFrame({h:kp.shift(-h) for h in config.prediction_horizons},index=raw.index)
    end=(raw.index+pd.Timedelta(hours=max(config.prediction_horizons))).floor('3h')+pd.Timedelta(hours=3)
    coverage,age=context_quality(f,config)
    valid=y.notna().all(axis=1).to_numpy() & (coverage>=config.min_wind_coverage) & (age<=config.max_wind_age_hours)
    parts={}
    for name,(start,stop) in split_bounds(config).items():
        idx=np.flatnonzero(valid & (raw.index>=start) & (raw.index<stop) & (end<=stop))
        if config.smoke and len(idx):
            cap=2048 if name=='train' else 512
            idx=idx[np.linspace(0,len(idx)-1,min(cap,len(idx)),dtype=int)]
        if not len(idx):
            raise ValueError(f'No eligible {name} rows')
        parts[name]=(f.iloc[idx],y.iloc[idx])
    return parts


def kp_state(values):
    values=np.asarray(values,dtype=float)
    valid=np.isfinite(values)&(values>=0)&(values<=9)
    return np.where(valid,np.rint(np.where(valid,values,0.)*3),28).astype(int)


def fit_transition(kp_available,targets):
    states=kp_state(kp_available)
    cls=np.rint(np.asarray(targets)*3).astype(int)
    counts=np.zeros((29,28),dtype=float)
    np.add.at(counts,(states,cls),1.)
    prior=(counts.sum(axis=0)+0.5)/(counts.sum()+14.)
    table=(counts+20.*prior)/(counts.sum(axis=1,keepdims=True)+20.)
    return table.tolist()


def fit_physics(frame,targets):
    scaler=FeatureScaler.fit(frame.reindex(columns=PHYSICAL))
    x=scaler.transform(frame)
    y=np.rint(np.asarray(targets)*3).astype(int)
    if len(np.unique(y))<2:
        raise ValueError('Insufficient physical-model target diversity')
    model=LogisticRegression(C=0.5,max_iter=400,random_state=42)
    model.fit(x,y)
    return {'scaler':scaler.state_dict(),'coef':model.coef_.tolist(),'intercept':model.intercept_.tolist(),'classes':model.classes_.tolist()}


def predict_physics(frame,state):
    scaler=FeatureScaler.from_state_dict(state['scaler'])
    logits=scaler.transform(frame)@np.asarray(state['coef']).T+np.asarray(state['intercept'])
    classes=np.asarray(state['classes'],dtype=int)
    if len(classes)==2:
        logits=np.column_stack([np.zeros(len(logits)),logits[:,0]])
    logits-=logits.max(axis=-1,keepdims=True)
    p=np.zeros((len(frame),28))
    p[:,classes]=np.exp(logits)
    return normalize_mass(p)


def _sha(path):
    sha=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            sha.update(block)
    return sha.hexdigest()


def _atomic_json(path,data):
    tmp=Path(path).with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def _model_predictions(model,frame,columns,entry):
    return {'lgbm':normalize_mass(model.predict(frame.reindex(columns=columns).to_numpy(dtype=float))), 'physics':predict_physics(frame,entry['physics']), 'transition':np.asarray(entry['transition'])[kp_state(frame['kp_available'])]}


def train_models(config,*,output_dir='models/lgbm_v2',rounds=240,threads=3,raw=None):
    import lightgbm as lgb
    if raw is None:
        raw=load_hourly_frame(config.years_train+config.years_val+config.years_test,data_dir=config.data_dir,strict=True)
    parts=make_splits(raw,config)
    tr,yt=parts['train']; va,yv=parts['val']; te,ye=parts['test']
    cols=[c for c in tr.columns if tr[c].notna().any()]
    if not cols:
        raise ValueError('No training features')
    print('LGBM rows:',{k:len(v[0]) for k,v in parts.items()},'features:',len(cols),flush=True)
    dest=Path(output_dir); dest.mkdir(parents=True,exist_ok=True)
    meta={'schema':SCHEMA,'config':asdict(config),'features':cols,'base_models':list(BASE_MODELS),'horizons':{},'archive_revision_aware':False,'smoke':bool(config.smoke)}
    report={}; caches={'val':[],'test':[]}
    for h in config.prediction_horizons:
        print(f'Training horizon {h}h',flush=True)
        labels=np.rint(yt[h].to_numpy()*3).astype(int)
        valid_labels=np.rint(yv[h].to_numpy()*3).astype(int)
        dtrain=lgb.Dataset(tr[cols].to_numpy(dtype=float),label=labels,feature_name=cols)
        dval=lgb.Dataset(va[cols].to_numpy(dtype=float),label=valid_labels,reference=dtrain,feature_name=cols)
        params={'objective':'multiclass','num_class':28,'metric':'multi_logloss','num_leaves':31,'learning_rate':0.05,'min_data_in_leaf':35,'feature_fraction':0.85,'bagging_fraction':0.9,'bagging_freq':1,'lambda_l2':1.0,'seed':config.seed,'num_threads':threads,'verbosity':-1,'force_col_wise':True}
        mdl=lgb.train(params,dtrain,num_boost_round=rounds,valid_sets=[dval],callbacks=[lgb.early_stopping(25,verbose=False),lgb.log_evaluation(50)])
        name=f'lgbm_h{h}.txt'; path=dest/name
        tmp=path.with_suffix('.tmp'); mdl.save_model(str(tmp)); tmp.replace(path)
        entry={'model_file':name,'sha256':_sha(path),'physics':fit_physics(tr,yt[h]),'transition':fit_transition(tr['kp_available'],yt[h]),'best_iteration':int(mdl.best_iteration)}
        vp=_model_predictions(mdl,va,cols,entry); tp=_model_predictions(mdl,te,cols,entry)
        temps={k:fit_temperature(vp[k],yv[h].to_numpy()) for k in BASE_MODELS}
        vp={k:apply_temperature(vp[k],temps[k]) for k in BASE_MODELS}
        tp={k:apply_temperature(tp[k],temps[k]) for k in BASE_MODELS}
        val_arr=np.stack([vp[k] for k in BASE_MODELS],axis=1); test_arr=np.stack([tp[k] for k in BASE_MODELS],axis=1)
        weights=fit_mixture_weights(val_arr,yv[h].to_numpy())
        entry['temperatures']=temps; entry['weights']=dict(zip(BASE_MODELS,weights.tolist()))
        vp['mixture']=np.einsum('nmk,m->nk',val_arr,weights); tp['mixture']=np.einsum('nmk,m->nk',test_arr,weights)
        thresholds={k:decision_thresholds(p,yv[h].to_numpy()) for k,p in vp.items()}
        entry['thresholds']=thresholds
        meta['horizons'][str(h)]=entry
        report[str(h)]={'weights':entry['weights'],'validation':{k:distribution_metrics(p,yv[h].to_numpy(),thresholds[k]) for k,p in vp.items()},'test':{k:distribution_metrics(p,ye[h].to_numpy(),thresholds[k]) for k,p in tp.items()}}
        caches['val'].append(val_arr.astype(np.float32)); caches['test'].append(test_arr.astype(np.float32))
        print(f'{h}h test mixture MAE={report[str(h)]["test"]["mixture"]["kp_mae"]:.4f}',flush=True)
    for split,arrays in caches.items():
        frame,targets=parts[split]
        np.savez_compressed(dest/f'{split}_predictions.npz',issue_time=frame.index.to_numpy(dtype='datetime64[ns]'),horizons=np.asarray(config.prediction_horizons,dtype=int),models=np.asarray(BASE_MODELS),truth=targets.to_numpy(dtype=np.float32),probability=np.stack(arrays,axis=1))
    _atomic_json(dest/'metrics.json',{'schema':SCHEMA,'archive_revision_aware':False,'smoke':bool(config.smoke),'horizons':report})
    _atomic_json(dest/'meta.json',meta)
    print(f'Saved {dest}',flush=True)
    return report


class LGBMForecaster:
    def __init__(self,model_dir='models/lgbm_v2',*,allow_smoke=False):
        import lightgbm as lgb
        self.root=Path(model_dir)
        self.meta=json.loads((self.root/'meta.json').read_text(encoding='utf-8'))
        if self.meta.get('schema')!=SCHEMA or (self.meta.get('smoke') and not allow_smoke):
            raise ValueError('Unsupported or smoke-only LGBM checkpoint')
        self.config=Config(**self.meta['config'])
        self.models={}
        for h,entry in self.meta['horizons'].items():
            path=self.root/entry['model_file']
            if path.parent.resolve()!=self.root.resolve() or _sha(path)!=entry['sha256']:
                raise ValueError('LGBM model integrity mismatch')
            self.models[h]=lgb.Booster(model_file=str(path))

    def predict_design(self,features):
        result={}
        for h,entry in self.meta['horizons'].items():
            raw=_model_predictions(self.models[h],features,self.meta['features'],entry)
            result[h]={k:apply_temperature(p,entry['temperatures'][k]) for k,p in raw.items()}
        return result

    def candidates(self,raw,when):
        raw=hourly_grid(raw)
        ts=pd.Timestamp(when)
        if ts.tzinfo is not None:
            ts=ts.tz_convert('UTC').tz_localize(None)
        if ts!=ts.floor('h') or ts<raw.index[0] or ts>raw.index[-1]+pd.Timedelta(hours=1):
            raise ValueError('Invalid UTC issue')
        raw=raw.loc[:ts].reindex(pd.date_range(raw.index[0],ts,freq='h',name='time'))
        feat=make_features(raw,self.config)
        coverage,age=context_quality(feat,self.config)
        if not np.isfinite(coverage[-1]) or coverage[-1]<self.config.min_wind_coverage or not np.isfinite(age[-1]) or age[-1]>self.config.max_wind_age_hours:
            raise ValueError('Insufficient recent wind data')
        candidates=self.predict_design(feat.iloc[-1:])
        return {h:{k:p[0] for k,p in values.items()} for h,values in candidates.items()}

    def forecast(self,raw,when):
        candidates=self.candidates(raw,when)
        result={}
        for h,values in candidates.items():
            entry=self.meta['horizons'][h]
            mixture,weights=mix_available(values,entry['weights'])
            result[h]={**summarize_mass(mixture,thresholds=entry['thresholds']['mixture']),'weights':weights,'model':SCHEMA,'probability_status':'validation_temperature_scaled_not_operationally_validated'}
        return result
