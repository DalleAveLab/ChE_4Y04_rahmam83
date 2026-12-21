#!/usr/bin/env python3
"""
Reviewer 2, comment 2(d): leave-one-fault-out (LOFO) test.

Retrains one model exactly as in Exp 2 (same windows, seed, hyperparameters and
training loop from scripts/train_best.py), except that every training window
from the held-out fault's runs is removed. The held-out runs' first 600 samples
are normal operation and are removed too, so the model never sees those runs.

The test set is the full, unchanged Exp 2 test set, so the held-out fault is
genuinely unseen at test time. The output layer keeps all 29 classes, so the
probabilities line up with the Exp 2 run; the held-out class is simply never a
training target. analyze_lofo.py then asks what the model does with the unseen
fault: raise an alarm, call it normal, or call it a known fault.

Output: revisions/c2d_unseen_fault/results_lofo_IDV<k>/<model>/
  best_model.pt, predictions.npz (same keys as Exp 2), metrics.json,
  eval_metrics.json, confusion_matrix.png, loss_curve.png

Memory: like train_best.py, this loads the full train windows (about 13 GB as
float64), then copies the kept rows into float32 in chunks, so peak memory is
about the same as an Exp 2 training run.

Usage:
    python revisions/c2d_unseen_fault/run_lofo.py                  # wavelet_kan, hold out IDV1
    python revisions/c2d_unseen_fault/run_lofo.py --holdout 1 --model wavelet_kan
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

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from revisions.common import BASELINE_CONFIG, PARAMS_DIR, resolve
from configs.config_loader import load_config
from scripts.tune import seed_everything, VARIANT_PARAMS
from scripts.train_best import train_early_stopping, evaluate
from scripts.evaluate import evaluate_variant
from src.models import MODEL_REGISTRY

HERE = Path(__file__).resolve().parent


def rows_as_float32(X: np.ndarray, idx: np.ndarray, chunk: int = 500_000) -> np.ndarray:
    """X[idx] as float32 without a second full float64 copy."""
    out = np.empty((len(idx), X.shape[1]), dtype=np.float32)
    for s in range(0, len(idx), chunk):
        out[s:s + chunk] = X[idx[s:s + chunk]]
    return out


def train_lofo(model_name, holdout, config, windows_dir: Path, params_dir: Path, out_dir: Path, device):
    seed, ws, stride = config.random_seed, config.window_size, config.stride
    prefix = f'IDV{holdout}_'   # the underscore keeps IDV1 from matching IDV10-IDV19

    with open(params_dir / model_name / 'best_params.json') as f:
        best_params = json.load(f)
    print(f"  Params: {json.dumps(best_params)}")

    train_npz = windows_dir / f'train_windows_w{ws}_s{stride}.npz'
    test_npz  = windows_dir / f'test_windows_w{ws}_s{stride}.npz'
    for p in (train_npz, test_npz):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Run scripts/create_windows.py first.")

    print(f"  Loading {train_npz.name} ...")
    with np.load(train_npz, allow_pickle=True) as d:
        run_ids = d['Run_ID']
        drop = np.char.startswith(run_ids.astype(str), prefix)
        keep_idx = np.flatnonzero(~drop)
        y_train = d['y'][keep_idx].astype(np.int64)
        X_full = d['X']
        X_train = rows_as_float32(X_full, keep_idx)
        del X_full
    n_removed, runs_removed = int(drop.sum()), int(len(np.unique(run_ids[drop])))
    del run_ids, drop
    if n_removed == 0:
        raise ValueError(f"No training windows start with '{prefix}'. Check --holdout.")
    assert holdout not in set(np.unique(y_train).tolist()), "held-out fault still in training labels"

    print(f"  Loading {test_npz.name} ...")
    with np.load(test_npz, allow_pickle=True) as d:
        X_test = d['X'].astype(np.float32)
        y_test = d['y'].astype(np.int64)
        meta = {k: d[k] for k in ('Run_ID', 'start_idx', 'end_idx') if k in d.files}
    if holdout not in set(np.unique(y_test).tolist()):
        raise ValueError(f"IDV{holdout} is not in the test set")

    input_dim  = X_train.shape[1]
    output_dim = int(max(y_train.max(), y_test.max())) + 1   # 29, same as Exp 2
    print(f"  Removed {n_removed:,} training windows from {runs_removed} IDV{holdout} runs")
    print(f"  Train: {len(y_train):,} windows | Test: {len(y_test):,} | "
          f"input dim {input_dim} | output classes {output_dim}")

    # Same DataLoader / seeding / model construction order as train_one_variant()
    batch_size, num_workers = config.batch_size, config.num_workers
    persistent, pin = num_workers > 0, device.type == 'cuda'
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
                              batch_size=batch_size, shuffle=True, generator=g,
                              num_workers=num_workers, persistent_workers=persistent, pin_memory=pin)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
                             batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, persistent_workers=persistent, pin_memory=pin)

    seed_everything(seed)
    variant_kwargs = {k: best_params[k] for k in VARIANT_PARAMS.get(model_name, []) if k in best_params}
    wd = variant_kwargs.pop('weight_decay', 0.0)
    if model_name in ('rnn', 'lstm', 'cnn'):
        variant_kwargs['seq_len'] = ws
    model = MODEL_REGISTRY[model_name](input_dim=input_dim, hidden_dim=best_params['hidden_dim'],
                                       hidden_layers=best_params['hidden_layers'],
                                       output_dim=output_dim, **variant_kwargs)

    print(f"\n  Training (max {config.max_epochs} epochs, patience {config.early_stopping_patience}) ...")
    t0 = time.time()
    state, losses = train_early_stopping(model, train_loader, lr=best_params['lr'],
                                         max_epochs=config.max_epochs,
                                         patience=config.early_stopping_patience,
                                         device=device, seed=seed, weight_decay=wd, verbose=True)
    elapsed = time.time() - t0

    model.load_state_dict(state)
    model = model.to(device)
    test_acc, y_pred, y_true, y_prob = evaluate(model, test_loader, device)
    print(f"  Test accuracy (all classes, incl. unseen IDV{holdout}): {test_acc:.4f}")

    model_dir = out_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(state, model_dir / 'best_model.pt')
    np.savez(model_dir / 'predictions.npz', y_pred=y_pred, y_true=y_true, y_prob=y_prob, **meta)
    metrics = {
        'experiment': f'Reviewer 2 comment 2(d): leave-one-fault-out, IDV{holdout} unseen',
        'holdout_fault': holdout,
        'train_windows_removed': n_removed,
        'train_runs_removed': runs_removed,
        'test_accuracy': float(test_acc),
        'epochs_trained': len(losses),
        'max_epochs': config.max_epochs,
        'early_stopping_patience': config.early_stopping_patience,
        'training_time_s': float(elapsed),
        'seed': seed,
        'best_params': best_params,
        'train_windows': int(len(y_train)),
        'test_windows': int(len(y_test)),
        'device': str(device),
        'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
        'torch': torch.__version__,
        'python': platform.python_version(),
        'train_loss_curve': [float(l) for l in losses],
    }
    with open(model_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved: {model_dir}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Comment 2(d): leave-one-fault-out training')
    parser.add_argument('--model', type=str, default='wavelet_kan', choices=list(MODEL_REGISTRY))
    parser.add_argument('--holdout', type=int, default=1, help='Fault to leave out of training (IDV number)')
    parser.add_argument('--config', type=str, default=str(BASELINE_CONFIG))
    parser.add_argument('--params-dir', type=str, default=str(PARAMS_DIR))
    parser.add_argument('--out-dir', type=str, default=None,
                        help='Default: revisions/c2d_unseen_fault/results_lofo_IDV<k>')
    parser.add_argument('--windows-dir', type=str, default=None,
                        help='Override the windows folder (default: <config output_dir>/windows)')
    parser.add_argument('--max-epochs', type=int, default=None, help='Override (smoke tests only)')
    parser.add_argument('--num-workers', type=int, default=None, help='Override DataLoader workers')
    parser.add_argument('--force', action='store_true', help='Retrain even if results exist')
    args = parser.parse_args()

    if args.holdout in (0, 6) or not 1 <= args.holdout <= 28:
        sys.exit("--holdout must be a fault number 1-28 (there is no IDV6; 0 is normal operation)")

    config_path = resolve(args.config)
    config = load_config(str(config_path))
    training = config._config.setdefault('training', {})
    if args.max_epochs is not None:
        training['max_epochs'] = args.max_epochs
    if args.num_workers is not None:
        training['num_workers'] = args.num_workers

    params_dir  = resolve(args.params_dir)
    out_dir     = resolve(args.out_dir) if args.out_dir else HERE / f'results_lofo_IDV{args.holdout}'
    windows_dir = resolve(args.windows_dir) if args.windows_dir else resolve(config.output_dir) / 'windows'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if not (params_dir / args.model / 'best_params.json').exists():
        sys.exit(f"Missing {params_dir / args.model / 'best_params.json'}. Run revisions/setup_params.py first.")

    print("=" * 70)
    print(f"  Comment 2(d): {args.model}, IDV{args.holdout} left out of training")
    print(f"  Windows: {windows_dir}")
    print(f"  Output:  {out_dir}")
    print(f"  Device:  {device}")
    print("=" * 70)

    model_dir = out_dir / args.model
    if (model_dir / 'predictions.npz').exists() and not args.force:
        print("  Already trained, evaluating only (use --force to retrain)")
    else:
        train_lofo(args.model, args.holdout, config, windows_dir, params_dir, out_dir, device)

    evaluate_variant(out_dir, args.model)
    print(f"\n  Next: python revisions/c2d_unseen_fault/analyze_lofo.py --holdout {args.holdout} --model {args.model}")


if __name__ == '__main__':
    main()
