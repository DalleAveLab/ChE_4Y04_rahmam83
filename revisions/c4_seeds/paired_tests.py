#!/usr/bin/env python3
"""
Reviewer 2, comment 4: paired tests across models on the existing Exp 2 results.
No training needed.

The 27 faults are the paired units: every model is scored on the same fault, so
per-fault FDR and per-fault F1 give 27 matched values per model.

  Friedman test   Do the 8 models differ at all? Faults are blocks, models are
                  treatments. Average ranks (1 = best) and Kendall's W are reported.
  Wilcoxon        Each reference model (default wavelet_kan) against each baseline
                  (default mlp, rnn, lstm, cnn): two-sided signed-rank test on the 27
                  per-fault differences, with Holm correction across all comparisons
                  for that metric. Faults where both models score exactly the same
                  are dropped by the test (zero_method='wilcox'); the count is shown.

Output: revisions/c4_seeds/results_stats/paired_tests.xlsx and .json

Usage:
    python revisions/c4_seeds/paired_tests.py
    python revisions/c4_seeds/paired_tests.py --reference wavelet_kan,fast_kan,fourier_kan,efficient_kan
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import openpyxl
from scipy import stats

from revisions.common import (
    BASELINE_CONFIG, resolve, config_results_dir, load_eval, per_fault, save_json, write_sheet,
)

ALL_VARIANTS = ['efficient_kan', 'fourier_kan', 'wavelet_kan', 'fast_kan', 'mlp', 'cnn', 'rnn', 'lstm']
METRICS = [('per_class_detection_rate', 'FDR'), ('per_class_f1', 'F1')]
DEFAULT_OUT = Path(__file__).resolve().parent / 'results_stats' / 'paired_tests.xlsx'


def holm(pvals: list) -> list:
    """Holm-Bonferroni adjusted p-values, in the original order."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[idx]))
        adj[idx] = running
    return adj.tolist()


def main():
    parser = argparse.ArgumentParser(description='Comment 4: Friedman and Wilcoxon tests over faults')
    parser.add_argument('--models', type=str, default=','.join(ALL_VARIANTS))
    parser.add_argument('--reference', type=str, default='wavelet_kan',
                        help='Comma-separated models to test against each baseline')
    parser.add_argument('--baselines', type=str, default='mlp,rnn,lstm,cnn')
    parser.add_argument('--results-dir', type=str, default=None,
                        help='Default: Exp 2 results dir from configs/config.yaml')
    parser.add_argument('--out', type=str, default=str(DEFAULT_OUT))
    args = parser.parse_args()

    results_dir = resolve(args.results_dir) if args.results_dir else config_results_dir(BASELINE_CONFIG)
    out_xlsx = resolve(args.out)
    models = [m.strip() for m in args.models.split(',')
              if (results_dir / m.strip() / 'eval_metrics.json').exists()]
    refs  = [m.strip() for m in args.reference.split(',')]
    bases = [m.strip() for m in args.baselines.split(',')]
    evals = {m: load_eval(results_dir, m) for m in models}

    print("=" * 90)
    print(f"  Comment 4: paired tests over faults, {results_dir}")
    print("=" * 90)

    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    out_json = {'results_dir': str(results_dir), 'models': models}

    for key, name in METRICS:
        vals = {m: per_fault(evals[m], key) for m in models}
        faults = sorted(set.intersection(*(set(v) for v in vals.values())))
        X = np.array([[vals[m][f] for m in models] for f in faults])   # (faults, models)

        # Friedman across all models (higher metric = better = rank 1)
        chi2, p_f = stats.friedmanchisquare(*X.T)
        ranks = stats.rankdata(-X, axis=1).mean(axis=0)
        kendall_w = chi2 / (len(faults) * (len(models) - 1))

        print(f"\n  {name} per fault ({len(faults)} faults x {len(models)} models)")
        print(f"    Friedman chi2 = {chi2:.2f}, p = {p_f:.2e}, Kendall's W = {kendall_w:.3f}")
        print("    Average rank (1 = best): "
              + ', '.join(f'{m} {r:.2f}' for m, r in sorted(zip(models, ranks), key=lambda t: t[1])))

        # Wilcoxon reference vs each baseline, Holm-corrected within this metric
        rows = []
        for r in refs:
            for b in bases:
                if r == b or r not in vals or b not in vals:
                    continue
                d = np.array([vals[r][f] - vals[b][f] for f in faults])
                nz = int((d != 0).sum())
                if nz == 0:
                    stat, p = np.nan, 1.0
                else:
                    stat, p = stats.wilcoxon(d, zero_method='wilcox', alternative='two-sided')
                rows.append({'reference': r, 'baseline': b, 'n_faults': len(faults), 'n_nonzero': nz,
                             'wins': int((d > 0).sum()), 'ties': int((d == 0).sum()),
                             'losses': int((d < 0).sum()), 'median_diff': float(np.median(d)),
                             'mean_diff': float(d.mean()), 'W': float(stat), 'p': float(p)})
        for row, p_adj in zip(rows, holm([r['p'] for r in rows])):
            row['p_holm'] = p_adj
            row['significant_0.05'] = p_adj < 0.05

        print(f"    Wilcoxon (reference - baseline), Holm-corrected:")
        for row in rows:
            print(f"      {row['reference']:<14} vs {row['baseline']:<5} "
                  f"W/T/L {row['wins']:>2}/{row['ties']:>2}/{row['losses']:>2}  "
                  f"median diff {row['median_diff']:+.4f}  p = {row['p']:.2g}  p_Holm = {row['p_holm']:.2g}"
                  f"{'  *' if row['significant_0.05'] else ''}")

        write_sheet(wb, f'{name} per fault', ['Fault'] + models,
                    [[f'IDV{f}'] + list(X[i]) for i, f in enumerate(faults)])
        write_sheet(wb, f'{name} Friedman', ['Model', 'Average rank (1 = best)'],
                    [[m, float(rk)] for m, rk in sorted(zip(models, ranks), key=lambda t: t[1])]
                    + [['Friedman chi2', float(chi2)], ['Friedman p', float(p_f)],
                       ["Kendall's W", float(kendall_w)], ['Faults (blocks)', len(faults)]])
        cols = ['reference', 'baseline', 'n_faults', 'n_nonzero', 'wins', 'ties', 'losses',
                'median_diff', 'mean_diff', 'W', 'p', 'p_holm', 'significant_0.05']
        write_sheet(wb, f'{name} Wilcoxon', cols,
                    [[row[c] if c != 'significant_0.05' else ('yes' if row[c] else '') for c in cols]
                     for row in rows], highlight=lambda r: r[-1] == 'yes')

        out_json[name] = {'faults': faults,
                          'friedman': {'chi2': chi2, 'p': p_f, 'kendall_w': kendall_w,
                                       'average_rank': dict(zip(models, ranks.tolist()))},
                          'wilcoxon': rows}

    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_xlsx)
    print(f"\n  Saved: {out_xlsx}")
    save_json(out_json, out_xlsx.with_suffix('.json'))


if __name__ == '__main__':
    main()
