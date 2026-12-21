#!/usr/bin/env python3
"""
Write revisions/params/<model>/best_params.json for the revision experiments.

Source: the `best_params` stored in each Exp 2 metrics.json
(results_N200_tr160_v0_te40/<model>/metrics.json), which is exactly what
train_best.py loaded for the published Exp 2 results.

If the Exp 1 tuning output results_N50_tr30_v10_te10/<model>/best_params.json is
also on this machine, the two are compared and the script stops on any mismatch.
Nothing is re-tuned.

Usage:
    python revisions/setup_params.py
    python revisions/setup_params.py --models wavelet_kan
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from revisions.common import ROOT, PARAMS_DIR, BASELINE_CONFIG, config_results_dir, resolve

ALL_VARIANTS = ['efficient_kan', 'fourier_kan', 'wavelet_kan', 'fast_kan', 'mlp', 'cnn', 'rnn', 'lstm']
EXP1_DIR = ROOT / 'results_N50_tr30_v10_te10'


def main():
    parser = argparse.ArgumentParser(description='Collect tuned hyperparameters for the revision runs')
    parser.add_argument('--models', type=str, default=','.join(ALL_VARIANTS))
    parser.add_argument('--exp2-dir', type=str, default=None,
                        help='Exp 2 results dir (default: derived from configs/config.yaml)')
    parser.add_argument('--exp1-dir', type=str, default=str(EXP1_DIR))
    parser.add_argument('--out-dir', type=str, default=str(PARAMS_DIR))
    args = parser.parse_args()

    exp2_dir = resolve(args.exp2_dir) if args.exp2_dir else config_results_dir(BASELINE_CONFIG)
    exp1_dir = resolve(args.exp1_dir)
    out_dir  = resolve(args.out_dir)
    models   = [m.strip() for m in args.models.split(',')]

    print(f"Exp 2 source: {exp2_dir}")
    print(f"Exp 1 check:  {exp1_dir}")
    print(f"Output:       {out_dir}\n")

    mismatches = []
    for model in models:
        src = exp2_dir / model / 'metrics.json'
        if not src.exists():
            print(f"  {model:<14} SKIPPED: {src} not found")
            continue
        with open(src) as f:
            params = json.load(f).get('best_params')
        if not params:
            print(f"  {model:<14} SKIPPED: no best_params in {src}")
            continue

        exp1 = exp1_dir / model / 'best_params.json'
        if exp1.exists():
            with open(exp1) as f:
                p1 = json.load(f)
            if p1 != params:
                mismatches.append(model)
                print(f"  {model:<14} MISMATCH between Exp 2 metrics.json and Exp 1 best_params.json:")
                for k in sorted(set(p1) | set(params)):
                    if p1.get(k) != params.get(k):
                        print(f"      {k}: Exp 1 = {p1.get(k)!r}   Exp 2 = {params.get(k)!r}")
                continue
            status = 'matches Exp 1 best_params.json'
        else:
            status = 'Exp 1 file not on this machine; using Exp 2 copy'

        dst = out_dir / model / 'best_params.json'
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, 'w') as f:
            json.dump(params, f, indent=2)
        print(f"  {model:<14} written ({status})")

    if mismatches:
        print(f"\nERROR: parameters differ for {mismatches}. Not written. "
              f"Check which set Exp 2 actually used before continuing.")
        sys.exit(1)


if __name__ == '__main__':
    main()
