#!/usr/bin/env python3
"""
Reviewer 2, comment 4: retrain one model with several training seeds.

For each seed this calls the unchanged train_one_variant() from
scripts/train_best.py with the seed swapped in, then evaluate_variant() from
scripts/evaluate.py. The seed sets weight initialisation and mini-batch order;
the data split is fixed (Exp 2, seed 42), so the spread across seeds is training
variance only. Hyperparameters come from revisions/params (not re-tuned).

Seed 42 is the same configuration as the published Exp 2 run, so it doubles as a
reproducibility check (see summarize_seeds.py).

Finished seeds are skipped, so the script can be stopped and restarted.

Output: revisions/c4_seeds/results_seeds/seed<s>/<model>/
  best_model.pt, predictions.npz, metrics.json, eval_metrics.json,
  confusion_matrix.png, loss_curve.png, run_info.json

Usage:
    python revisions/c4_seeds/run_seeds.py                         # wavelet_kan, seeds 42,1,2,3,4
    python revisions/c4_seeds/run_seeds.py --seeds 42              # one seed at a time
    python revisions/c4_seeds/run_seeds.py --model mlp --seeds 42,1,2,3,4
"""

import os
import sys
import json
import time
import argparse
import platform
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # as in train_best.py, before torch loads

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from revisions.common import BASELINE_CONFIG, PARAMS_DIR, resolve
from configs.config_loader import load_config
from scripts.train_best import train_one_variant
from scripts.evaluate import evaluate_variant
from src.models import MODEL_REGISTRY

DEFAULT_OUT = Path(__file__).resolve().parent / 'results_seeds'


def main():
    parser = argparse.ArgumentParser(description='Comment 4: retrain one model with several seeds')
    parser.add_argument('--model', type=str, default='wavelet_kan', choices=list(MODEL_REGISTRY))
    parser.add_argument('--seeds', type=str, default='42,1,2,3,4')
    parser.add_argument('--config', type=str, default=str(BASELINE_CONFIG))
    parser.add_argument('--params-dir', type=str, default=str(PARAMS_DIR))
    parser.add_argument('--out-dir', type=str, default=str(DEFAULT_OUT))
    parser.add_argument('--windows-dir', type=str, default=None,
                        help='Override the windows folder (default: <config output_dir>/windows)')
    parser.add_argument('--max-epochs', type=int, default=None, help='Override (smoke tests only)')
    parser.add_argument('--num-workers', type=int, default=None, help='Override DataLoader workers')
    parser.add_argument('--force', action='store_true', help='Retrain seeds that already have results')
    args = parser.parse_args()

    config_path = resolve(args.config)
    params_dir  = resolve(args.params_dir)
    out_root    = resolve(args.out_dir)
    seeds       = [int(s) for s in args.seeds.split(',')]
    windows_dir = (resolve(args.windows_dir) if args.windows_dir
                   else resolve(load_config(str(config_path)).output_dir) / 'windows')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if not (params_dir / args.model / 'best_params.json').exists():
        sys.exit(f"Missing {params_dir / args.model / 'best_params.json'}. Run revisions/setup_params.py first.")

    print("=" * 70)
    print(f"  Comment 4: {args.model}, seeds {seeds}")
    print(f"  Config:  {config_path}")
    print(f"  Windows: {windows_dir}")
    print(f"  Params:  {params_dir}")
    print(f"  Output:  {out_root}")
    print(f"  Device:  {device}")
    print("=" * 70)

    for seed in seeds:
        out_dir   = out_root / f'seed{seed}'
        model_dir = out_dir / args.model
        if (model_dir / 'eval_metrics.json').exists() and not args.force:
            print(f"\n  seed {seed}: already done, skipping (use --force to retrain)")
            continue

        if (model_dir / 'predictions.npz').exists() and (model_dir / 'run_info.json').exists() and not args.force:
            print(f"\n  seed {seed}: trained but not evaluated, evaluating only")
        else:
            config = load_config(str(config_path))
            config._config['random_seed'] = seed
            training = config._config.setdefault('training', {})
            if args.max_epochs is not None:
                training['max_epochs'] = args.max_epochs
            if args.num_workers is not None:
                training['num_workers'] = args.num_workers

            t0 = time.time()
            metrics = train_one_variant(args.model, config, windows_dir, params_dir, out_dir, device)
            if metrics is None:
                sys.exit(f"Training failed for seed {seed}")

            with open(model_dir / 'run_info.json', 'w') as f:
                json.dump({
                    'experiment': 'Reviewer 2 comment 4: training-seed variability',
                    'model': args.model,
                    'seed': seed,
                    'config': str(config_path),
                    'params_dir': str(params_dir),
                    'windows_dir': str(windows_dir),
                    'max_epochs': config.max_epochs,
                    'early_stopping_patience': config.early_stopping_patience,
                    'device': str(device),
                    'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
                    'torch': torch.__version__,
                    'python': platform.python_version(),
                    'wall_time_s': time.time() - t0,
                    'finished': time.strftime('%Y-%m-%d %H:%M:%S'),
                }, f, indent=2)

        evaluate_variant(out_dir, args.model)

    print(f"\n  Done. Summarise with: python revisions/c4_seeds/summarize_seeds.py --model {args.model}")


if __name__ == '__main__':
    main()
