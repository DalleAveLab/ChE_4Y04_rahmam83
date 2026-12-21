#!/usr/bin/env python3
"""
Reviewer 2, comment 4: bootstrap confidence intervals for the existing Exp 2
results. No training needed.

The test set holds 40 runs per fault (1,080 runs). Each bootstrap sample redraws
40 runs with replacement within every fault and recomputes the metrics on those
runs, giving a 95% percentile interval for test-set sampling variation.

All models are scored on the same redrawn runs in each sample, so the difference
between two models is a paired comparison. Its 95% interval, and the share of
samples in which it is positive, are reported against a reference model
(default wavelet_kan).

These intervals cover test-set sampling only. Training-seed variation is
measured separately (run_seeds.py, summarize_seeds.py).

Metrics: accuracy, macro F1, FAR, FDR, FDetT (mean over runs where the fault was
detected; all faults, and excluding IDV15). Point estimates are recomputed from
predictions.npz and checked against eval_metrics.json.

Output: revisions/c4_seeds/results_stats/bootstrap_ci.xlsx and .json

Usage:
    python revisions/c4_seeds/bootstrap_ci.py
    python revisions/c4_seeds/bootstrap_ci.py --n-boot 2000 --reference wavelet_kan
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import openpyxl

from revisions.common import (
    BASELINE_CONFIG, ALARM_THRESHOLD, FAULT_START, resolve, config_results_dir,
    load_eval, load_predictions, headline_metrics, fault_of_run, fmt, save_json, write_sheet,
)

ALL_VARIANTS = ['efficient_kan', 'fourier_kan', 'wavelet_kan', 'fast_kan', 'mlp', 'cnn', 'rnn', 'lstm']
METRICS = [
    ('accuracy',    'Accuracy'),
    ('macro_f1',    'Macro F1'),
    ('far',         'FAR'),
    ('fdr',         'FDR'),
    ('fdet_all',    'FDetT, all faults'),
    ('fdet_excl15', 'FDetT, excl. IDV15'),
]
DEFAULT_OUT = Path(__file__).resolve().parent / 'results_stats' / 'bootstrap_ci.xlsx'


def run_level_stats(preds: dict) -> dict:
    """Collapse 2M windows into per-run counts, so each bootstrap sample is a weighted sum."""
    runs, inv = np.unique(preds['Run_ID'].astype(str), return_inverse=True)
    R, C = len(runs), preds['y_prob'].shape[1]
    y_true = preds['y_true'].astype(np.int64)
    y_pred = preds['y_pred'].astype(np.int64)

    # Per-run confusion matrix, flattened: (R, C*C)
    cm = np.bincount((inv * C + y_true) * C + y_pred, minlength=R * C * C).reshape(R, C * C)

    alarm   = (1.0 - preds['y_prob'][:, 0]) > ALARM_THRESHOLD
    healthy = y_true == 0

    # Detection time per run: first window ending at/after fault onset that raises an alarm
    end = preds['end_idx'].astype(np.int64)
    cand = alarm & (end >= FAULT_START)
    never = np.iinfo(np.int64).max
    first = np.full(R, never, dtype=np.int64)
    np.minimum.at(first, inv[cand], end[cand])
    detected = first != never

    return {
        'runs': runs, 'C': C,
        'fault': np.array([fault_of_run(r) for r in runs]),
        'cm': cm.astype(np.float64),
        'n_h':       np.bincount(inv, weights=healthy, minlength=R),
        'n_h_alarm': np.bincount(inv, weights=healthy & alarm, minlength=R),
        'n_f':       np.bincount(inv, weights=~healthy, minlength=R),
        'n_f_alarm': np.bincount(inv, weights=~healthy & alarm, minlength=R),
        'fdet':      np.where(detected, first - FAULT_START, 0).astype(np.float64),
        'detected':  detected.astype(np.float64),
    }


def metrics_from_weights(st: dict, W: np.ndarray, labels: list) -> dict:
    """Metrics for each row of run weights W (n_samples, n_runs)."""
    C = st['C']
    cm = (W @ st['cm']).reshape(-1, C, C)
    acc = np.trace(cm, axis1=1, axis2=2) / cm.sum(axis=(1, 2))

    L = np.asarray(labels)
    tp = cm[:, L, L]
    denom = cm.sum(axis=2)[:, L] + cm.sum(axis=1)[:, L]          # 2TP + FP + FN
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)

    excl15 = (st['fault'] != 15).astype(np.float64)
    det = st['detected']
    return {
        'accuracy':    acc,
        'macro_f1':    f1.mean(axis=1),
        'far':         (W @ st['n_h_alarm']) / (W @ st['n_h']),
        'fdr':         (W @ st['n_f_alarm']) / (W @ st['n_f']),
        'fdet_all':    (W @ (st['fdet'] * det)) / (W @ det),
        'fdet_excl15': (W @ (st['fdet'] * det * excl15)) / (W @ (det * excl15)),
    }


def bootstrap_weights(fault: np.ndarray, n_boot: int, rng) -> np.ndarray:
    """Resample runs with replacement within each fault; returns counts (n_boot, n_runs)."""
    R = len(fault)
    W = np.zeros((n_boot, R))
    groups = [np.flatnonzero(fault == k) for k in np.unique(fault)]
    for b in range(n_boot):
        for g in groups:
            W[b] += np.bincount(g[rng.integers(0, len(g), len(g))], minlength=R)
    return W


def main():
    parser = argparse.ArgumentParser(description='Comment 4: bootstrap CIs over test runs')
    parser.add_argument('--models', type=str, default=','.join(ALL_VARIANTS))
    parser.add_argument('--reference', type=str, default='wavelet_kan',
                        help='Model the paired differences are taken against')
    parser.add_argument('--results-dir', type=str, default=None,
                        help='Default: Exp 2 results dir from configs/config.yaml')
    parser.add_argument('--n-boot', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=str, default=str(DEFAULT_OUT))
    args = parser.parse_args()

    results_dir = resolve(args.results_dir) if args.results_dir else config_results_dir(BASELINE_CONFIG)
    out_xlsx = resolve(args.out)
    models = [m.strip() for m in args.models.split(',')
              if (results_dir / m.strip() / 'predictions.npz').exists()]
    if args.reference not in models:
        sys.exit(f"Reference model {args.reference} has no predictions in {results_dir}")

    print("=" * 100)
    print(f"  Comment 4: bootstrap over test runs ({args.n_boot} samples), {results_dir}")
    print("=" * 100)

    rng = np.random.default_rng(args.seed)
    W = None
    runs_ref = None
    point, boot, checks = {}, {}, []
    for model in models:
        st = run_level_stats(load_predictions(results_dir, model))
        if runs_ref is None:
            runs_ref = st['runs']
            W = bootstrap_weights(st['fault'], args.n_boot, rng)
            print(f"  {len(runs_ref)} test runs, {len(np.unique(st['fault']))} faults")
        elif not np.array_equal(runs_ref, st['runs']):
            sys.exit(f"{model} was tested on different runs; paired bootstrap not possible")

        ev = load_eval(results_dir, model)
        labels = ev['classes']
        point[model] = {k: float(v[0]) for k, v in metrics_from_weights(st, np.ones((1, len(runs_ref))), labels).items()}
        boot[model] = metrics_from_weights(st, W, labels)

        # Check the recomputed point estimates against evaluate.py's numbers
        h = headline_metrics(ev)
        ref_vals = {'accuracy': h['accuracy'], 'macro_f1': h['macro_f1'], 'far': h['far'],
                    'fdr': h['fdr'], 'fdet_all': h['fdet_all'], 'fdet_excl15': h['fdet_excl15']}
        worst = max(abs(point[model][k] - ref_vals[k]) for k in ref_vals if ref_vals[k] is not None)
        checks.append([model, worst])
        print(f"  {model:<14} loaded (max difference from eval_metrics.json: {worst:.2e})")
        del st

    if max(c[1] for c in checks) > 1e-6:
        print("\n  WARNING: recomputed point estimates do not match eval_metrics.json. Check before using.")

    # ---- Intervals -----------------------------------------------------------
    ci = {m: {k: (float(np.percentile(boot[m][k], 2.5)), float(np.percentile(boot[m][k], 97.5)))
              for k, _ in METRICS} for m in models}

    print(f"\n  {'Model':<14} " + ' '.join(f'{label:>26}' for _, label in METRICS[:4]))
    for m in models:
        cells = [f"{fmt(point[m][k])} [{fmt(ci[m][k][0])},{fmt(ci[m][k][1])}]" for k, _ in METRICS[:4]]
        print(f"  {m:<14} " + ' '.join(f'{c:>26}' for c in cells))

    ref = args.reference
    paired = {}
    for m in models:
        if m == ref:
            continue
        paired[m] = {}
        for k, _ in METRICS:
            d = boot[m][k] - boot[ref][k]
            lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
            paired[m][k] = {'diff': point[m][k] - point[ref][k], 'ci_lo': lo, 'ci_hi': hi,
                            'p_positive': float((d > 0).mean()),
                            'ci_excludes_0': bool(lo > 0 or hi < 0)}

    print(f"\n  Paired difference (model - {ref}), 95% CI; * = interval excludes 0")
    print(f"  {'Model':<14} " + ' '.join(f'{label:>30}' for _, label in METRICS[:4]))
    for m, r in paired.items():
        cells = [f"{r[k]['diff']:+.4f} [{r[k]['ci_lo']:+.4f},{r[k]['ci_hi']:+.4f}]{'*' if r[k]['ci_excludes_0'] else ' '}"
                 for k, _ in METRICS[:4]]
        print(f"  {m:<14} " + ' '.join(f'{c:>30}' for c in cells))

    # ---- Outputs ---------------------------------------------------------------
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    headers = ['Model']
    for _, label in METRICS:
        headers += [label, f'{label} CI low', f'{label} CI high']
    write_sheet(wb, 'Bootstrap CIs', headers,
                [[m] + [x for k, _ in METRICS for x in (point[m][k], *ci[m][k])] for m in models])
    headers = ['Model']
    for _, label in METRICS:
        headers += [f'{label} diff', 'CI low', 'CI high', 'P(diff > 0)', 'CI excludes 0']
    write_sheet(wb, f'Paired vs {ref}'[:31], headers,
                [[m] + [x for k, _ in METRICS for x in (r[k]['diff'], r[k]['ci_lo'], r[k]['ci_hi'],
                                                         r[k]['p_positive'], 'yes' if r[k]['ci_excludes_0'] else '')]
                 for m, r in paired.items()])
    write_sheet(wb, 'Check vs eval_metrics', ['Model', 'Max abs difference'], checks, number_format='0.0E+00')
    wb.save(out_xlsx)
    print(f"\n  Saved: {out_xlsx}")

    save_json({'results_dir': str(results_dir), 'n_boot': args.n_boot, 'seed': args.seed,
               'resampling': 'test runs with replacement, stratified by fault',
               'point': point, 'ci95': ci, 'reference': ref, 'paired_vs_reference': paired,
               'check_max_abs_diff': dict(checks)}, out_xlsx.with_suffix('.json'))


if __name__ == '__main__':
    main()
