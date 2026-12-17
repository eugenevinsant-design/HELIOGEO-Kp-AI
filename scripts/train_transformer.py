"""Train the causal probabilistic StormTransformer v2."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from swx_transformer.config import Config
from swx_transformer.data import load_and_prepare_data
from swx_transformer.models import StormTransformer
from swx_transformer.train import Trainer, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    params = {'data_dir': args.data_dir, 'device': args.device, 'seed': args.seed, 'smoke': args.smoke}
    params['output_dir'] = args.output_dir or ('models/transformer_v2_smoke' if args.smoke else 'models/transformer_v2')
    if args.epochs is not None:
        params['epochs'] = args.epochs
    elif args.smoke:
        params['epochs'] = 1
    if args.batch_size is not None:
        params['batch_size'] = args.batch_size
    if args.smoke:
        params.update(d_model=32, nhead=4, num_encoder_layers=2, dim_feedforward=64)
        if Path(params['output_dir']).resolve() == Path('models/transformer_v2').resolve():
            raise ValueError('Smoke training must not overwrite normal v2 artifacts')
    config = Config(**params)
    seed_everything(config.seed)
    train, val, test = load_and_prepare_data(config)
    trainer = Trainer(config, StormTransformer(config, train.n_features), train, val)
    history = trainer.train()
    metrics = trainer.test(test)
    trainer.save_report(history, metrics)
    print(json.dumps(metrics, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
