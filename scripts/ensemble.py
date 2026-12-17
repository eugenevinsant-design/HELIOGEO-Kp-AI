"""Collect matched neural forecasts and learn the causal distributional ensemble."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))

from swxlib.dataset import load_hourly_frame
from swxlib.forecast_kp import MODEL
from swxlib.distributional_lgbm import make_splits
from swxlib.stacked_ensemble import SCHEMA,HORIZONS,NEURAL_MODELS,chronos_many,transformer_many,fit_from_caches,sha256_file
from swx_transformer.config import Config
from swx_transformer.predict import StormPredictor


def collect(args,output_dir):
    predictor=StormPredictor(Config(device=args.device),args.transformer)
    config=Config(data_dir=args.data_dir,prediction_horizons=HORIZONS)
    raw=load_hourly_frame(config.years_train+config.years_val+config.years_test,data_dir=config.data_dir,strict=True)
    splits=make_splits(raw,config)
    identity={'schema':SCHEMA,'transformer_sha256':sha256_file(args.transformer),'chronos_model':MODEL,'stride_hours':args.stride_hours,'smoke':args.smoke,'archive_revision_aware':False,'chronos_cross_learning':False}
    output_dir.mkdir(parents=True,exist_ok=True)
    for split in ('val','test'):
        design,targets=splits[split]
        # Prespecified regular UTC sampling; no selection by true storm labels.
        hours=design.index.to_numpy(dtype='datetime64[h]').astype(np.int64)
        take=np.flatnonzero(hours%args.stride_hours==0)
        if args.smoke and len(take):
            take=take[np.linspace(0,len(take)-1,min(24,len(take)),dtype=int)]
        times=design.index[take]
        if not len(times):
            raise ValueError('No scheduled evaluation rows')
        print(f'{split}: {len(times)} issue times',flush=True)
        tr=transformer_many(raw,times,predictor)
        ch=chronos_many(raw,times,chunk_size=args.chunk_size,progress=True)
        dest=output_dir/f'{split}_neural.npz'
        tmp=output_dir/f'{split}_neural.tmp.npz'
        np.savez_compressed(tmp,issue_time=times.to_numpy(dtype='datetime64[ns]'),horizons=np.asarray(HORIZONS),models=np.asarray(NEURAL_MODELS),truth=targets.iloc[take].to_numpy(dtype=np.float32),probability=np.stack([tr,ch],axis=2),metadata=np.asarray(json.dumps(identity,sort_keys=True)))
        tmp.replace(dest)
        print(f'Saved {dest}',flush=True)


def main():
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--collect',action='store_true')
    group.add_argument('--fit',action='store_true')
    ap.add_argument('--data-dir',default='data')
    ap.add_argument('--lgbm-dir',default='models/lgbm_v2')
    ap.add_argument('--transformer',default='models/transformer_v2/best_model.pt')
    ap.add_argument('--output-dir',default=None)
    ap.add_argument('--stride-hours',type=int,default=3)
    ap.add_argument('--chunk-size',type=int,default=16)
    ap.add_argument('--device',default='auto')
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if args.stride_hours<1 or args.chunk_size<1:
        ap.error('Invalid sampling or batch size')
    if args.smoke and args.fit:
        ap.error('Smoke caches cannot fit a deployable ensemble')
    dest=Path(args.output_dir or ('models/ensemble_v2_smoke' if args.smoke else 'models/ensemble_v2'))
    if args.smoke and dest.resolve()==Path('models/ensemble_v2').resolve():
        ap.error('Smoke caches must not overwrite normal artifacts')
    if args.collect:
        collect(args,dest)
    else:
        fit_from_caches(args.lgbm_dir,dest,args.transformer)


if __name__=='__main__':
    main()
