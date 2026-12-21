#!/usr/bin/env python3
"""
Reviewer 2, comment 5: compare a model trained on all 39 inputs (Exp 2) with the
same model trained without add(1)-add(8), i.e. on XMEAS(1-22) + XMV only (31 inputs).

Checks first that the comparison is fair:
  - the no-add feature set is the Exp 2 set minus exactly the 8 add variables;
  - both runs were tested on the same windows (same runs, same order).

Then writes a side-by-side comparison. Rows for the faults whose disturbed
variables are among add(1)-add(8) (IDV 3, 4, 5, 9, 10, 11, 12) are highlighted.

Prerequisite: the no-add run has been trained and evaluated (see config_no_add.yaml).

Output (in the no-add results dir, e.g. revisions/c5_no_add/results_N200_tr160_v0_te40/):
  comparison_<model>.xlsx   Checks, Summary, Per-Fault Comparison, plus the usual
                            model_evaluation sheets with one column per input set
  comparison_<model>.json   the same numbers, for the response letter

Usage:
    python revisions/c5_no_add/compare_no_add.py
    python revisions/c5_no_add/compare_no_add.py --model wavelet_kan
"""

import sys
import pickle
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import openpyxl

from revisions.common import (
    BASELINE_CONFIG, HEADLINE, resolve, config_results_dir, config_processed_dir,
    load_eval, load_predictions, same_test_windows, headline_metrics, per_fault,
    fmt, save_json, write_sheet,
)
from scripts.evaluate import (
    _sheet_model_comparison, _sheet_per_class_f1, _sheet_alarm_analysis,
    _sheet_per_class_fdr, _sheet_fault_detection_time, _sheet_fault_diagnosis_time,
)

ADD_VARS = [
    'Feed A temp', 'Feed D temp', 'Feed E temp', 'Feed A and C temp',
    'Reactor cooling inlet temp', 'Reactor cooling flow',
    'Condenser cooling inlet temp', 'Condenser cooling flow',
]
ADD_FAULTS = [3, 4, 5, 9, 10, 11, 12]   # directly disturb add(1)-add(8) (reviewer's list)
NOADD_CONFIG = Path(__file__).resolve().parent / 'config_no_add.yaml'

LABEL_FULL  = '39 inputs (Exp 2)'
LABEL_NOADD = '31 inputs (no add)'


def kept_features(config_path) -> list:
    path = config_processed_dir(config_path) / 'feature_engineer.pkl'
    with open(path, 'rb') as f:
        return list(pickle.load(f).kept_features)


def check_features(full_cfg, noadd_cfg) -> dict:
    full, noadd = kept_features(full_cfg), kept_features(noadd_cfg)
    removed = sorted(set(full) - set(noadd))
    added   = sorted(set(noadd) - set(full))
    ok = set(removed) == set(ADD_VARS) and not added
    return {'n_full': len(full), 'n_noadd': len(noadd), 'removed': removed,
            'added': added, 'ok': ok, 'noadd_features': noadd}


def timing_str(t: dict, key: str) -> str:
    mean, std = t.get(f'{key}_mean'), t.get(f'{key}_std')
    return f'{mean:.1f} ± {std:.1f}' if mean is not None and std is not None else '-'


def main():
    parser = argparse.ArgumentParser(description='Comment 5: 39 vs 31 input comparison')
    parser.add_argument('--model', type=str, default='wavelet_kan')
    parser.add_argument('--baseline-config', type=str, default=str(BASELINE_CONFIG))
    parser.add_argument('--config', type=str, default=str(NOADD_CONFIG),
                        help='No-add config (default: revisions/c5_no_add/config_no_add.yaml)')
    parser.add_argument('--out', type=str, default=None,
                        help='Output xlsx (default: <no-add results dir>/comparison_<model>.xlsx)')
    args = parser.parse_args()

    full_dir  = config_results_dir(args.baseline_config)
    noadd_dir = config_results_dir(args.config)
    out_xlsx  = resolve(args.out) if args.out else noadd_dir / f'comparison_{args.model}.xlsx'

    print("=" * 90)
    print(f"  Comment 5: {args.model}, all inputs vs no add(1)-add(8)")
    print("=" * 90)
    print(f"  {LABEL_FULL:<20} {full_dir}")
    print(f"  {LABEL_NOADD:<20} {noadd_dir}\n")

    # ---- Fairness checks ------------------------------------------------
    feats = check_features(args.baseline_config, args.config)
    print(f"  Features: {feats['n_full']} -> {feats['n_noadd']}  "
          f"({'OK' if feats['ok'] else 'UNEXPECTED'}: removed {feats['removed']}"
          f"{', added ' + str(feats['added']) if feats['added'] else ''})")

    p_full, p_noadd = load_predictions(full_dir, args.model), load_predictions(noadd_dir, args.model)
    same_windows = same_test_windows(p_full, p_noadd)
    n_runs = len(set(p_full['Run_ID'].tolist()))
    print(f"  Same test windows: {'yes' if same_windows else 'NO'} "
          f"({len(p_full['y_true']):,} windows, {n_runs} runs)")
    del p_full, p_noadd
    if not feats['ok'] or not same_windows:
        print("\n  WARNING: the two runs are not directly comparable (see above).")

    # ---- Metrics ---------------------------------------------------------
    m_full, m_noadd = load_eval(full_dir, args.model), load_eval(noadd_dir, args.model)
    h_full, h_noadd = headline_metrics(m_full), headline_metrics(m_noadd)

    summary_rows = []
    print(f"\n  {'Metric':<40} {'39 inputs':>10} {'31 inputs':>10} {'Change':>10}")
    print(f"  {'-'*40} {'-'*10} {'-'*10} {'-'*10}")
    for key, label in HEADLINE:
        a, b = h_full[key], h_noadd[key]
        d = (b - a) if a is not None and b is not None else None
        summary_rows.append([label, a, b, d])
        print(f"  {label:<40} {fmt(a):>10} {fmt(b):>10} {fmt(d):>10}")

    fdr_a, fdr_b = per_fault(m_full, 'per_class_detection_rate'), per_fault(m_noadd, 'per_class_detection_rate')
    f1_a,  f1_b  = per_fault(m_full, 'per_class_f1'), per_fault(m_noadd, 'per_class_f1')
    tm_a,  tm_b  = m_full.get('timing_metrics', {}), m_noadd.get('timing_metrics', {})

    fault_rows, fault_json = [], {}
    for k in sorted(set(fdr_a) | set(fdr_b)):
        ta, tb = tm_a.get(str(k), {}), tm_b.get(str(k), {})
        d_fdet = (tb['fdet_mean'] - ta['fdet_mean']
                  if ta.get('fdet_mean') is not None and tb.get('fdet_mean') is not None else None)
        row = [
            f'IDV{k}', 'yes' if k in ADD_FAULTS else '',
            fdr_a.get(k), fdr_b.get(k),
            (fdr_b[k] - fdr_a[k]) if k in fdr_a and k in fdr_b else None,
            f1_a.get(k), f1_b.get(k),
            (f1_b[k] - f1_a[k]) if k in f1_a and k in f1_b else None,
            timing_str(ta, 'fdet'), timing_str(tb, 'fdet'), d_fdet,
            f"{ta.get('fdet_detected', 0)}/{ta.get('fdet_total', 0)}",
            f"{tb.get('fdet_detected', 0)}/{tb.get('fdet_total', 0)}",
            timing_str(ta, 'fdiag'), timing_str(tb, 'fdiag'),
        ]
        fault_rows.append(row)
        fault_json[k] = dict(zip(
            ['fault', 'add_related', 'fdr_39', 'fdr_31', 'fdr_change', 'f1_39', 'f1_31', 'f1_change',
             'fdet_39', 'fdet_31', 'fdet_mean_change', 'detected_39', 'detected_31',
             'fdiag_39', 'fdiag_31'], row))

    print(f"\n  Add-related faults:")
    print(f"  {'Fault':<6} {'FDR 39':>7} {'FDR 31':>7} {'FDetT 39':>14} {'FDetT 31':>14}")
    for row in fault_rows:
        if row[1] == 'yes':
            print(f"  {row[0]:<6} {fmt(row[2], 3):>7} {fmt(row[3], 3):>7} {row[8]:>14} {row[9]:>14}")

    # ---- Outputs ---------------------------------------------------------
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    write_sheet(wb, 'Checks', ['Check', 'Result'], [
        ['Inputs, Exp 2', feats['n_full']],
        ['Inputs, no add', feats['n_noadd']],
        ['Removed', ', '.join(feats['removed'])],
        ['Added (should be empty)', ', '.join(feats['added'])],
        ['Feature check', 'OK' if feats['ok'] else 'UNEXPECTED'],
        ['Same test windows', 'yes' if same_windows else 'NO'],
        ['No-add inputs', ', '.join(feats['noadd_features'])],
    ])
    write_sheet(wb, 'Summary', ['Metric', LABEL_FULL, LABEL_NOADD, 'Change (31 - 39)'], summary_rows)
    write_sheet(wb, 'Per-Fault Comparison', [
        'Fault', 'add-related', 'FDR 39', 'FDR 31', 'FDR change', 'F1 39', 'F1 31', 'F1 change',
        'FDetT 39', 'FDetT 31', 'FDetT mean change', 'Detected 39', 'Detected 31',
        'FDiagT 39', 'FDiagT 31',
    ], fault_rows, highlight=lambda r: r[1] == 'yes')

    both = {LABEL_FULL: m_full, LABEL_NOADD: m_noadd}
    for sheet in (_sheet_model_comparison, _sheet_per_class_f1, _sheet_alarm_analysis,
                  _sheet_per_class_fdr, _sheet_fault_detection_time, _sheet_fault_diagnosis_time):
        sheet(wb, both)
    wb.save(out_xlsx)
    print(f"\n  Saved: {out_xlsx}")

    save_json({
        'model': args.model,
        'checks': {k: v for k, v in feats.items() if k != 'noadd_features'} | {'same_test_windows': same_windows},
        'summary': {key: {'39': h_full[key], '31': h_noadd[key]} for key, _ in HEADLINE},
        'per_fault': fault_json,
    }, out_xlsx.with_suffix('.json'))


if __name__ == '__main__':
    main()
