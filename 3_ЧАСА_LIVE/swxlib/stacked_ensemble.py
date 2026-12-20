"""Validated linear pool of timestamp-aligned causal Kp distributions.

Legacy point stacking and artifacts are deliberately not used. Archive
verification is retrospective and does not recreate publication vintages.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import hourly_grid
from .forecast_kp import CONTEXT, MODEL, COVARIATES, QUANTILE_LEVELS, prepare_context, _load_pipeline, _quantile_columns, _validated_quantiles, _cdf_below
from .probability import normalize_mass, summarize_mass, fit_mixture_weights, decision_thresholds, distribution_metrics, mix_available, apply_temperature, fit_temperature
from .point_decision import select_point_weights

SCHEMA='causal_distributional_ensemble_v2'
HORIZONS=(3,6,10,24)
NEURAL_MODELS=('transformer','chronos')
BASE_MODELS=('lgbm','physics','transition','transformer','chronos')


def sha256_file(path):
    sha=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            sha.update(block)
    return sha.hexdigest()


def utc_naive(value):
    ts=pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts=ts.tz_convert('UTC').tz_localize(None)
    if ts!=ts.floor('h'):
        raise ValueError('Issue time must be an exact UTC hour')
    return ts


def quantiles_to_mass(levels,values):
    """Discretize interpolated Chronos quantiles onto physical Kp thirds.

    Unknown outer tails are held at the outer quantiles. This approximation
    does not establish certainty outside the model's quantile coverage.
    """
    q,x=_validated_quantiles(levels,values)
    cut=(np.arange(27,dtype=float)+0.5)/3.0
    cdf=np.array([_cdf_below(q,x,t) for t in cut])
    return normalize_mass(np.diff(np.r_[0.,cdf,1.]))


def chronos_many(raw,times,*,horizons=HORIZONS,chunk_size=16,pipeline=None,progress=False):
    """Independent batch inference, each context truncated to its own issue."""
    raw=hourly_grid(raw)
    times=pd.DatetimeIndex([utc_naive(t) for t in times])
    if not times.is_unique or chunk_size<1:
        raise ValueError('Duplicate issue times or invalid batch size')
    pipe=_load_pipeline()[0] if pipeline is None else pipeline
    result=np.full((len(times),len(horizons),28),np.nan,dtype=np.float32)
    for start in range(0,len(times),chunk_size):
        groups={}
        for j in range(start,min(start+chunk_size,len(times))):
            ts=times[j]
            local=raw.loc[ts-pd.Timedelta(hours=CONTEXT+4):ts]
            try:
                _,context,_,_=prepare_context(local,ts,frame_kind='raw')
            except ValueError:
                continue
            context=context.copy()
            context['item_id']=f'issue_{j:08d}'
            key=tuple(c for c in COVARIATES if c in context.columns)
            groups.setdefault(key,[]).append((j,context))
        for _,group in groups.items():
            context=pd.concat([c for _,c in group],ignore_index=True)
            prediction=pipe.predict_df(context,prediction_length=max(horizons),quantile_levels=list(QUANTILE_LEVELS),id_column='item_id',timestamp_column='timestamp',target='target',batch_size=max(8,chunk_size*6),context_length=CONTEXT,cross_learning=False,validate_inputs=True,freq='h')
            if 'target_name' in prediction:
                prediction=prediction.loc[prediction['target_name']=='target']
            levels,cols=_quantile_columns(prediction)
            prediction=prediction.copy()
            prediction['timestamp']=pd.to_datetime(prediction['timestamp'],utc=True).dt.tz_localize(None)
            prediction=prediction.set_index(['item_id','timestamp'])
            if not prediction.index.is_unique:
                raise ValueError('Duplicate Chronos prediction keys')
            for j,_ in group:
                for i,h in enumerate(horizons):
                    key=(f'issue_{j:08d}',times[j]+pd.Timedelta(hours=h))
                    if key not in prediction.index:
                        raise ValueError(f'Chronos missing forecast at {key}')
                    result[j,i]=quantiles_to_mass(levels,prediction.loc[key,cols].to_numpy(dtype=float))
        if progress and (start%(chunk_size*20)==0 or start+chunk_size>=len(times)):
            print(f'Chronos {min(start+chunk_size,len(times))}/{len(times)}',flush=True)
    return result


def transformer_many(raw,times,predictor,*,horizons=HORIZONS,batch_size=128):
    import torch
    from swx_transformer.data import context_quality
    from swx_transformer.train import probabilities
    raw=hourly_grid(raw)
    times=pd.DatetimeIndex([utc_naive(t) for t in times])
    if not times.is_unique:
        raise ValueError('Duplicate issue times')
    if not all(h in predictor.config.prediction_horizons for h in horizons):
        raise ValueError('Transformer does not cover requested horizons')
    columns=[predictor.config.prediction_horizons.index(h) for h in horizons]
    feat=predictor.features.compute(raw)
    scaled=predictor.scaler.transform(feat)
    coverage,age=context_quality(feat,predictor.config)
    positions=raw.index.get_indexer(times)
    width=predictor.config.context_length
    result=np.full((len(times),len(horizons),28),np.nan,dtype=np.float32)
    eligible=[j for j,p in enumerate(positions) if p>=width-1 and coverage[p]>=predictor.config.min_wind_coverage and np.isfinite(age[p]) and age[p]<=predictor.config.max_wind_age_hours]
    predictor.model.eval()
    with torch.inference_mode():
        for start in range(0,len(eligible),batch_size):
            ids=eligible[start:start+batch_size]
            x=np.stack([scaled[positions[j]-width+1:positions[j]+1] for j in ids])
            out=predictor.model(torch.from_numpy(x).to(predictor.device))
            p=probabilities(out['kp_logits'].cpu().numpy(),predictor.temperatures)
            result[ids]=p[:,columns]
    return result


def load_cache(path):
    with np.load(path,allow_pickle=False) as data:
        times=data['issue_time'].astype('datetime64[ns]')
        horizons=tuple(int(x) for x in data['horizons'])
        names=tuple(str(x) for x in data['models'])
        truth=data['truth'].astype(float)
        mass=data['probability'].astype(float)
        meta=json.loads(str(data['metadata'].item())) if 'metadata' in data else None
    if times.ndim!=1 or np.isnat(times).any() or len(np.unique(times))!=len(times) or not np.all(times[1:]>times[:-1]) or horizons!=HORIZONS or len(set(names))!=len(names) or truth.shape!=(len(times),len(horizons)) or mass.shape!=(len(times),len(horizons),len(names),28):
        raise ValueError(f'Invalid cache shape or duplicate/misaligned keys: {path}')
    if not np.isfinite(truth).all() or (truth<0).any() or (truth>9).any():
        raise ValueError('Invalid cache truth')
    return {'times':times,'horizons':horizons,'names':names,'truth':truth,'probability':mass,'metadata':meta}


def align_caches(left,right):
    common,li,ri=np.intersect1d(left['times'],right['times'],assume_unique=True,return_indices=True)
    if not len(common) or left['horizons']!=right['horizons'] or not np.allclose(left['truth'][li],right['truth'][ri],rtol=0,atol=1e-6):
        raise ValueError('Forecast caches have no consistent UTC verification join')
    names=left['names']+right['names']
    if len(set(names))!=len(names):
        raise ValueError('Duplicate base model name')
    p=np.concatenate([left['probability'][li],right['probability'][ri]],axis=2)
    good=np.isfinite(p).all(axis=(1,2,3))
    if not good.any():
        raise ValueError('No complete matched forecast distributions')
    return {'times':common[good],'truth':left['truth'][li][good],'probability':normalize_mass(p[good]),'names':names,'matched':len(common),'valid':int(good.sum()),'missing':int((~good).sum())}


def _check_split(cache,start,end):
    index=pd.DatetimeIndex(cache['times'])
    close=(index+pd.Timedelta(hours=max(HORIZONS))).floor('3h')+pd.Timedelta(hours=3)
    if not ((index>=pd.Timestamp(start))&(index<pd.Timestamp(end))&(close<=pd.Timestamp(end))).all():
        raise ValueError('Cache contains rows outside its purged evaluation split')


def fit_from_caches(lgbm_dir='models/lgbm_v2',neural_dir='models/ensemble_v2',transformer_path='models/transformer_v2/best_model.pt'):
    lgbm_dir=Path(lgbm_dir); neural_dir=Path(neural_dir)
    lmeta=json.loads((lgbm_dir/'meta.json').read_text(encoding='utf-8'))
    if lmeta.get('smoke'):
        raise ValueError('Smoke caches cannot train the final ensemble')
    val_n=load_cache(neural_dir/'val_neural.npz'); test_n=load_cache(neural_dir/'test_neural.npz')
    checkpoint_sha=sha256_file(transformer_path)
    for cache in (val_n,test_n):
        meta=cache['metadata']
        if not meta or meta.get('schema')!=SCHEMA or meta.get('smoke') or meta.get('transformer_sha256')!=checkpoint_sha or meta.get('chronos_model')!=MODEL:
            raise ValueError('Unverified or incompatible neural cache')
    if val_n['metadata']!=test_n['metadata']:
        raise ValueError('Neural cache configuration mismatch')
    val=align_caches(load_cache(lgbm_dir/'val_predictions.npz'),val_n)
    test=align_caches(load_cache(lgbm_dir/'test_predictions.npz'),test_n)
    if val['names']!=BASE_MODELS or test['names']!=BASE_MODELS:
        raise ValueError('Unexpected base model schema')
    _check_split(val,'2023-01-01','2024-01-01')
    _check_split(test,'2024-01-01','2026-01-01')
    meta={'schema':SCHEMA,'models':list(BASE_MODELS),'horizons':{},'transformer_sha256':checkpoint_sha,'lgbm_meta_sha256':sha256_file(lgbm_dir/'meta.json'),'chronos_model':MODEL,'archive_revision_aware':False,'foundation_pretraining_cutoff_known':False,'validation_period':'2023','retro_test_period':'2024-2025','neural_schedule':val_n['metadata']['stride_hours']}
    report={'schema':SCHEMA,'coverage':{s:{k:d[k] for k in ('matched','valid','missing')} for s,d in [('val',val),('test',test)]},'horizons':{},'historical_test_previously_used':True,'archive_revision_aware':False}
    for i,h in enumerate(HORIZONS):
        va=val['probability'][:,i].copy(); te=test['probability'][:,i].copy()
        yv=val['truth'][:,i]; yt=test['truth'][:,i]
        # Only Chronos requires additional calibration here; the other models
        # already use temperatures from their own validation artifacts.
        t=fit_temperature(va[:,-1],yv)
        va[:,-1]=apply_temperature(va[:,-1],t); te[:,-1]=apply_temperature(te[:,-1],t)
        w=fit_mixture_weights(va,yv)
        # Separate validation-only pool for the primary +/-0.5 Kp point decision.
        # Probability distributions, CRPS and event thresholds keep weights w.
        # A temporal validation guard falls back to w if the candidate does not
        # generalize out-of-fold within 2023.
        wp,point_selection=select_point_weights(va,yv,w,val['times'])
        vm=np.einsum('nmk,m->nk',va,w); tm=np.einsum('nmk,m->nk',te,w)
        vpm=np.einsum('nmk,m->nk',va,wp); tpm=np.einsum('nmk,m->nk',te,wp)
        vp={name:va[:,j] for j,name in enumerate(BASE_MODELS)}; vp['ensemble']=vm
        tp={name:te[:,j] for j,name in enumerate(BASE_MODELS)}; tp['ensemble']=tm
        thresholds={name:decision_thresholds(p,yv) for name,p in vp.items()}
        point_weights=dict(zip(BASE_MODELS,wp.tolist()))
        meta['horizons'][str(h)]={'weights':dict(zip(BASE_MODELS,w.tolist())),'point_weights':point_weights,'chronos_temperature':t,'thresholds':thresholds['ensemble']}
        val_metrics={k:distribution_metrics(p,yv,thresholds[k]) for k,p in vp.items()}
        test_metrics={k:distribution_metrics(p,yt,thresholds[k]) for k,p in tp.items()}
        val_metrics['ensemble']=distribution_metrics(vm,yv,thresholds['ensemble'],point_mass=vpm)
        test_metrics['ensemble']=distribution_metrics(tm,yt,thresholds['ensemble'],point_mass=tpm)
        val_metrics['ensemble_probability_pool']=distribution_metrics(vm,yv,thresholds['ensemble'])
        test_metrics['ensemble_probability_pool']=distribution_metrics(tm,yt,thresholds['ensemble'])
        report['horizons'][str(h)]={'weights':meta['horizons'][str(h)]['weights'],'point_weights':point_weights,'point_weight_selection':point_selection,'thresholds':thresholds,'validation':val_metrics,'test':test_metrics}
        print(f'{h}h weights={meta["horizons"][str(h)]["weights"]} point_weights={point_weights} accepted={point_selection["accepted"]} test +/-0.5={test_metrics["ensemble"]["kp_accuracy_0_5"]:.4f} MAE={test_metrics["ensemble"]["kp_mae"]:.4f}',flush=True)
    for name,payload in [('metrics.json',report),('meta.json',meta)]:
        dest=neural_dir/name; tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(dest)
    return report


class StackedKpEnsemble:
    def __init__(self,load_stacked=True,*,model_dir='models/ensemble_v2',lgbm_dir='models/lgbm_v2',transformer_path='models/transformer_v2/best_model.pt',device='auto'):
        from .distributional_lgbm import LGBMForecaster
        from swx_transformer.predict import StormPredictor
        from swx_transformer.config import Config
        if not load_stacked:
            raise ValueError('Unvalidated heuristic stacking is disabled')
        self.meta=json.loads((Path(model_dir)/'meta.json').read_text(encoding='utf-8'))
        if self.meta.get('schema')!=SCHEMA or self.meta.get('chronos_model')!=MODEL or self.meta.get('models')!=list(BASE_MODELS):
            raise ValueError('Incompatible ensemble artifact')
        if self.meta['transformer_sha256']!=sha256_file(transformer_path) or self.meta['lgbm_meta_sha256']!=sha256_file(Path(lgbm_dir)/'meta.json'):
            raise ValueError('Base artifact changed; ensemble must be refitted')
        for entry in self.meta.get('horizons',{}).values():
            if set(entry.get('weights',{}))!=set(BASE_MODELS) or set(entry.get('point_weights',{}))!=set(BASE_MODELS):
                raise ValueError('Incompatible ensemble weight schema')
        self.lgbm=LGBMForecaster(lgbm_dir)
        self.transformer=StormPredictor(Config(device=device),transformer_path)

    def predict(self,timestamp,df,*,allow_degraded=False):
        ts=utc_naive(timestamp)
        raw=hourly_grid(df)
        if ts not in raw.index:
            raise ValueError('Issue outside archive frame')
        raw=raw.loc[:ts]
        missing={}
        try:
            lgb=self.lgbm.candidates(raw,ts)
        except ValueError as exc:
            lgb={}; missing['lightgbm_group']=str(exc)
        tr=transformer_many(raw,[ts],self.transformer)[0]
        ch=chronos_many(raw,[ts])[0]
        result={}
        for i,h in enumerate(HORIZONS):
            entry=self.meta['horizons'][str(h)]
            candidates=dict(lgb.get(str(h),{}))
            if np.isfinite(tr[i]).all(): candidates['transformer']=tr[i]
            if np.isfinite(ch[i]).all(): candidates['chronos']=apply_temperature(ch[i],entry['chronos_temperature'])
            point_weights=entry['point_weights']
            absent=[name for name in BASE_MODELS if max(entry['weights'].get(name,0.),point_weights.get(name,0.))>1e-8 and name not in candidates]
            if absent and not allow_degraded:
                raise ValueError(f'Validated ensemble missing {absent} for horizon {h}')
            p,used=mix_available(candidates,entry['weights'])
            point_mass,used_point=mix_available(candidates,point_weights)
            summary=summarize_mass(p,thresholds=None if absent else entry['thresholds'],point_mass=point_mass)
            if absent:
                summary.update(alert_g1=None,alert_g3=None)
            summary.update(stacked=summary['kp'],model=SCHEMA,weights=used,point_weights=used_point,missing_models=absent,missing_reasons=missing,target_time=(ts+pd.Timedelta(hours=h)).isoformat()+'+00:00',probability_status='degraded_unvalidated_subset' if absent else 'validation_fitted_archive_not_operationally_validated')
            for name in BASE_MODELS:
                summary[name]=summarize_mass(candidates[name])['kp'] if name in candidates else None
            result[h]=summary
        return result

    def train_stacked(self,df=None):
        raise RuntimeError('Use scripts/ensemble.py --fit on independent timestamp-keyed caches')
