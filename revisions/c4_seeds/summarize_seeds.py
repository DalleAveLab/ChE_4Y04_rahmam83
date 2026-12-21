#!/usr/bin/env python3
"""
Reviewer 2, comment 4: summarise the multi-seed runs from run_seeds.py.

Reports:
  1. Reproducibility: the seed-42 rerun against the published Exp 2 run
     (same seed, data and hyperparameters). Identical predictions mean training is
     deterministic; otherwise the size of the change is reported.
  2. Seed variability: per-seed metrics, then mean, sample std and a 95%
     t-interval (n = number of seeds) for each headline metric.
  3. Context: how the seed spread compares with the gaps between this model and the
     other seven Exp 2 models (each trained once, seed 42). If another model's value
     lies inside this model's seed range, the difference between them is within
     training noise.
  4. Per-fault FDR and FDetT across seeds.

Note: with 5 seeds a Wilcoxon signed-rank test cannot reach p < 0.05 (smallest
two-sided p = 2/2^5 = 0.0625), so seed-level paired tests are not reported here;
see paired_tests.py (27 faults as pairs) and bootstrap_ci.py instead.

Output (in the seeds dir): seed_summary_<model>.xlsx and seed_summary_<model>.json

Usage:
    python revisions/c4_seeds/summarize_seeds.py
    python revisions/c4_seeds/summarize_seeds.py --model wavelet_kan
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import openpyxl
from scipy import stats

from revisions.common import (
    BASELINE_CONFIG, HEADLINE, resolve, config_results_dir, load_eval, load_predictions,
    same_test_windows, headline_metrics, per_fault, fmt, save_json, write_sheet,
)

ALL_VARIANTS = ['efficient_kan', 'fourier_kan', 'wavelet_kan', 'fast_kan', 'mlp', 'cnn', 'rnn', 'lstm']
DEFAULT_SEEDS_DIR = Path(__file__).resolve().parent / 'results_seeds'


def find_seed_runs(seeds_dir: Path, model: str) -> dict:
    runs = {}
    for d in seeds_dir.glob('seed*'):
        if (d / model / 'eval_metrics.json').exists() and d.name[4:].lstrip('-').isdigit():
            runs[int(d.name[4:])] = d
    return dict(sorted(runs.items()))


def reproducibility(seed_dir: Path, baseline_dir: Path, model: str) -> dict:
    """Compare a seed-42 rerun with the published run, window by window."""
    a, b = load_predictions(seed_dir, model), load_predictions(baseline_dir, model)
    if not same_test_windows(a, b):
        return {'comparable': False}
    dprob = np.abs(a['y_prob'].astype(np.float64) - b['y_prob'].astype(np.float64))
    ha, hb = headline_metrics(load_eval(seed_dir, model)), headline_metrics(load_eval(baseline_dir, model))
    return {
        'comparable': True,
        'identical_predictions': bool(np.array_equal(a['y_pred'], b['y_pred'])),
        'frac_same_prediction': float((a['y_pred'] == b['y_pred']).mean()),
        'max_abs_prob_diff': float(dprob.max()),
        'mean_abs_prob_diff': float(dprob.mean()),
        'metric_change': {k: (ha[k] - hb[k]) if ha[k] is not None and hb[k] is not None else None
                          for k, _ in HEADLINE},
    }


def describe(values: list) -> dict:
    v = np.array([x for x in values if x is not None], dtype=float)
    n = len(v)
    if n == 0:
        return {'n': 0}
    mean = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else None
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else None
    return {'n': n, 'mean': mean, 'std': sd,
            'ci_lo': mean - half if half is not None else None,
            'ci_hi': mean + half if half is not None else None,
            'min': float(v.min()), 'max': float(v.max())}


def main():
    parser = argparse.ArgumentParser(description='Comment 4: summarise multi-seed runs')
    parser.add_argument('--model', type=str, default='wavelet_kan')
    parser.add_argument('--seeds-dir', type=str, default=str(DEFAULT_SEEDS_DIR))
    parser.add_argument('--baseline-dir', type=str, default=None,
                        help='Exp 2 results dir (default: derived from configs/config.yaml)')
    parser.add_argument('--out', type=str, default=None)
    args = parser.parse_args()

    seeds_dir    = resolve(args.seeds_dir)
    baseline_dir = resolve(args.baseline_dir) if args.baseline_dir else config_results_dir(BASELINE_CONFIG)
    out_xlsx     = resolve(args.out) if args.out else seeds_dir / f'seed_summary_{args.model}.xlsx'

    runs = find_seed_runs(seeds_dir, args.model)
    if not runs:
        sys.exit(f"No finished seed runs for {args.model} in {seeds_dir}")
    print("=" * 100)
    print(f"  Comment 4: {args.model}, {len(runs)} seeds {list(runs)}")
    print("=" * 100)

    evals    = {s: load_eval(d, args.model) for s, d in runs.items()}
    headline = {s: headline_metrics(m) for s, m in evals.items()}

    # ---- 1. Reproducibility ------------------------------------------------
    repro = None
    if 42 in runs and (baseline_dir / args.model / 'predictions.npz').exists():
        repro = reproducibility(runs[42], baseline_dir, args.model)
        print("\n  Reproducibility (seed-42 rerun vs published Exp 2 run):")
        if not repro['comparable']:
            print("    test windows differ, cannot compare")
        elif repro['identical_predictions'] and repro['max_abs_prob_diff'] == 0.0:
            print("    identical: same predictions and same probabilities")
        else:
            print(f"    same prediction on {repro['frac_same_prediction']*100:.3f}% of windows; "
                  f"max |prob change| = {repro['max_abs_prob_diff']:.2e}")
            for k, label in HEADLINE:
                print(f"      {label:<40} change {fmt(repro['metric_change'][k], 5)}")
    else:
        print("\n  Reproducibility check skipped (no seed 42 run, or no published predictions).")

    # ---- 2. Seed variability -----------------------------------------------
    summary = {k: describe([headline[s][k] for s in runs]) for k, _ in HEADLINE}
    print(f"\n  {'Metric':<40} " + ' '.join(f'{f"seed {s}":>9}' for s in runs)
          + f" | {'mean':>9} {'std':>9} {'95% CI':>21}")
    for k, label in HEADLINE:
        d = summary[k]
        ci = f"[{fmt(d.get('ci_lo'))}, {fmt(d.get('ci_hi'))}]"
        print(f"  {label:<40} " + ' '.join(f'{fmt(headline[s][k]):>9}' for s in runs)
              + f" | {fmt(d.get('mean')):>9} {fmt(d.get('std')):>9} {ci:>21}")

    # ---- 3. Versus the other Exp 2 models ----------------------------------
    others = {}
    for m in ALL_VARIANTS:
        if m != args.model and (baseline_dir / m / 'eval_metrics.json').exists():
            others[m] = headline_metrics(load_eval(baseline_dir, m))

    vs_rows, vs_json = [], {}
    for k, label in HEADLINE:
        d = summary[k]
        if not d.get('n'):
            continue
        for m, h in others.items():
            v = h[k]
            if v is None:
                continue
            gap = v - d['mean']
            in_range = d['min'] <= v <= d['max']
            in_ci = d['ci_lo'] is not None and d['ci_lo'] <= v <= d['ci_hi']
            ratio = abs(gap) / d['std'] if d.get('std') else None
            vs_rows.append([label, m, v, d['mean'], gap, ratio,
                            'yes' if in_range else '', 'yes' if in_ci else ''])
            vs_json.setdefault(k, {})[m] = {'value': v, 'gap_to_seed_mean': gap,
                                             'gap_in_seed_stds': ratio,
                                             'inside_seed_range': in_range, 'inside_95ci': in_ci}

    print(f"\n  Other Exp 2 models that fall inside the {args.model} seed range:")
    for k, label in HEADLINE:
        inside = [m for m, r in vs_json.get(k, {}).items() if r['inside_seed_range']]
        print(f"    {label:<40} {', '.join(inside) if inside else '(none)'}")

    # ---- 4. Per-fault ------------------------------------------------------
    faults = sorted(set().union(*(per_fault(m, 'per_class_detection_rate') for m in evals.values())))
    fault_rows = []
    for f_ in faults:
        fdr = describe([per_fault(evals[s], 'per_class_detection_rate').get(f_) for s in runs])
        fdet = describe([evals[s]['timing_metrics'].get(str(f_), {}).get('fdet_mean') for s in runs])
        fault_rows.append([f'IDV{f_}', fdr.get('mean'), fdr.get('std'), fdr.get('min'), fdr.get('max'),
                           fdet.get('mean'), fdet.get('std'), fdet.get('min'), fdet.get('max')])

    n = len(runs)
    print(f"\n  Note: with n = {n} seeds the smallest possible two-sided Wilcoxon p is {2 / 2**n:.4f}, "
          f"so seed-level paired tests {'cannot' if 2 / 2**n >= 0.05 else 'can'} reach p < 0.05.")

    # ---- Outputs -----------------------------------------------------------
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    write_sheet(wb, 'Per-Seed', ['Metric'] + [f'seed {s}' for s in runs],
                [[label] + [headline[s][k] for s in runs] for k, label in HEADLINE])
    write_sheet(wb, 'Summary', ['Metric', 'n', 'Mean', 'Std (ddof=1)', '95% CI low', '95% CI high', 'Min', 'Max'],
                [[label] + [summary[k].get(c) for c in ('n', 'mean', 'std', 'ci_lo', 'ci_hi', 'min', 'max')]
                 for k, label in HEADLINE])
    write_sheet(wb, 'Vs Other Models',
                ['Metric', 'Other model', 'Other model value', f'{args.model} seed mean',
                 'Gap (other - mean)', '|Gap| / seed std', 'Inside seed range', 'Inside 95% CI'],
                vs_rows, highlight=lambda r: r[6] == 'yes')
    write_sheet(wb, 'Per-Fault', ['Fault', 'FDR mean', 'FDR std', 'FDR min', 'FDR max',
                                  'FDetT mean', 'FDetT std', 'FDetT min', 'FDetT max'], fault_rows)
    if repro and repro.get('comparable'):
        write_sheet(wb, 'Reproducibility', ['Item', 'Value'], [
            ['Identical predictions', 'yes' if repro['identical_predictions'] else 'no'],
            ['Windows with the same prediction (%)', 100 * repro['frac_same_prediction']],
            ['Max |probability change|', repro['max_abs_prob_diff']],
            ['Mean |probability change|', repro['mean_abs_prob_diff']],
        ] + [[f'Change in {label}', repro['metric_change'][k]] for k, label in HEADLINE],
            number_format='0.000000')
    wb.save(out_xlsx)
    print(f"\n  Saved: {out_xlsx}")

    save_json({'model': args.model, 'seeds': list(runs), 'per_seed': headline,
               'summary': summary, 'reproducibility': repro, 'vs_other_models': vs_json},
              out_xlsx.with_suffix('.json'))


if __name__ == '__main__':
    main()
