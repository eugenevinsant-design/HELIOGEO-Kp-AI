"""Train versioned causal probabilistic LightGBM and physical baselines."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))

from swx_transformer.config import Config
from swxlib.distributional_lgbm import train_models,HORIZONS


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',default='data')
    ap.add_argument('--output-dir',default=None)
    ap.add_argument('--rounds',type=int,default=None)
    ap.add_argument('--threads',type=int,default=3)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    dest=args.output_dir or ('models/lgbm_v2_smoke' if args.smoke else 'models/lgbm_v2')
    if args.smoke and Path(dest).resolve()==Path('models/lgbm_v2').resolve():
        ap.error('Smoke run must not overwrite normal model artifacts')
    if args.threads<1 or (args.rounds is not None and args.rounds<1):
        ap.error('Invalid training configuration')
    config=Config(data_dir=args.data_dir,prediction_horizons=HORIZONS,smoke=args.smoke,device='cpu')
    train_models(config,output_dir=dest,rounds=args.rounds or (5 if args.smoke else 240),threads=args.threads)


if __name__=='__main__':
    main()
