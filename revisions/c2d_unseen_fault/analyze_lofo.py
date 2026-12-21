#!/usr/bin/env python3
"""
Reviewer 2, comment 2(d): what does the model do with a fault it never saw?

Compares, on the same test windows:
  full model  the Exp 2 model, trained on all 27 faults
  LOFO model  run_lofo.py's model, trained without the held-out fault

For the held-out fault's windows after onset (true label = held-out fault):
  alarm rate                 1 - P(NOC) > 0.90 (the manuscript's alarm rule)
  called normal              predicted class is NOC
  confidently normal         P(NOC) > 0.90 (the failure the reviewer describes)
  called the held-out fault  only possible for the full model
  called another fault       a wrong known fault, and how often with > 0.90 confidence
  mean max probability
  detection time per run     first alarm after onset (as in evaluate.py)
plus which known classes the unseen fault is assigned to, and alarm rate over time
since onset.

For everything else (normal windows and the other 26 faults) it checks that
removing one fault did not change the model's behaviour much: FAR, per-fault FDR,
and accuracy on windows that are not the held-out fault.

Output (in the LOFO results dir): lofo_analysis_<model>.xlsx / .json / .png

Usage:
    python revisions/c2d_unseen_fault/analyze_lofo.py
    python revisions/c2d_unseen_fault/analyze_lofo.py --holdout 1 --model wavelet_kan
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import openpyxl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from revisions.common import (
    BASELINE_CONFIG, ALARM_THRESHOLD, FAULT_START, resolve, config_results_dir,
    load_eval, load_predictions, same_test_windows, per_fault, fmt, save_json, write_sheet,
)
from scripts.evaluate import compute_timing_metrics

HERE = Path(__file__).resolve().parent
CONF = ALARM_THRESHOLD   # 0.90, used for both "confident" and the alarm rule


def class_name(c: int) -> str:
    return 'NOC' if c == 0 else f'IDV{c}'


def held_out_behaviour(p: dict, holdout: int) -> dict:
    """How one model treats the held-out fault's post-onset windows."""
    m = p['y_true'] == holdout
    prob = p['y_prob'][m].astype(np.float64)
    pred, pmax, p0 = prob.argmax(axis=1), prob.max(axis=1), prob[:, 0]
    other = (pred != 0) & (pred != holdout)
    stats_ = {
        'n_windows':                   int(m.sum()),
        'alarm_rate':                  float(((1.0 - p0) > CONF).mean()),
        'called_normal':               float((pred == 0).mean()),
        'confidently_normal':          float((p0 > CONF).mean()),
        'called_holdout':              float((pred == holdout).mean()),
        'called_other_fault':          float(other.mean()),
        'confidently_other_fault':     float((other & (pmax > CONF)).mean()),
        'mean_max_prob':               float(pmax.mean()),
    }
    # Which classes the windows go to
    classes, counts = np.unique(pred, return_counts=True)
    assigned = []
    for c, n in sorted(zip(classes.tolist(), counts.tolist()), key=lambda t: -t[1]):
        sel = pred == c
        assigned.append({'class': class_name(c), 'share': n / len(pred),
                         'mean_confidence': float(pmax[sel].mean()),
                         'share_confident': float((pmax[sel] > CONF).mean())})
    stats_['assigned_classes'] = assigned

    # Detection time per run, with the same function as evaluate.py
    runs = np.char.startswith(p['Run_ID'].astype(str), f'IDV{holdout}_')
    timing = compute_timing_metrics(p['y_prob'][runs], p['Run_ID'][runs],
                                    p['start_idx'][runs], p['end_idx'][runs]).get(holdout, {})
    stats_['fdet_mean'] = timing.get('fdet_mean')
    stats_['fdet_std'] = timing.get('fdet_std')
    stats_['fdet_detected'] = timing.get('fdet_detected', 0)
    stats_['fdet_total'] = timing.get('fdet_total', 0)
    return stats_


def time_profile(p: dict, holdout: int, smooth: int = 10):
    """Fraction of held-out runs alarming / called normal vs time after onset
    (moving average over `smooth` timesteps)."""
    m = p['y_true'] == holdout
    t = (p['end_idx'][m] - FAULT_START).astype(np.int64)
    p0 = p['y_prob'][m][:, 0].astype(np.float64)
    n = np.bincount(t)
    keep = n > 0
    alarm = np.bincount(t, weights=(1.0 - p0) > CONF)[keep] / n[keep]
    normal = np.bincount(t, weights=p['y_prob'][m].argmax(axis=1) == 0)[keep] / n[keep]
    if smooth > 1:
        kernel = np.ones(smooth)
        norm = np.convolve(np.ones_like(alarm), kernel, mode='same')   # fewer points at the edges
        alarm, normal = (np.convolve(x, kernel, mode='same') / norm for x in (alarm, normal))
    return np.flatnonzero(keep), alarm, normal


def main():
    parser = argparse.ArgumentParser(description='Comment 2(d): analyse the leave-one-fault-out run')
    parser.add_argument('--model', type=str, default='wavelet_kan')
    parser.add_argument('--holdout', type=int, default=1)
    parser.add_argument('--lofo-dir', type=str, default=None,
                        help='Default: revisions/c2d_unseen_fault/results_lofo_IDV<k>')
    parser.add_argument('--baseline-dir', type=str, default=None,
                        help='Full Exp 2 model results dir (default: from configs/config.yaml)')
    args = parser.parse_args()

    k = args.holdout
    lofo_dir = resolve(args.lofo_dir) if args.lofo_dir else HERE / f'results_lofo_IDV{k}'
    full_dir = resolve(args.baseline_dir) if args.baseline_dir else config_results_dir(BASELINE_CONFIG)
    out_base = lofo_dir / f'lofo_analysis_{args.model}'

    p_full, p_lofo = load_predictions(full_dir, args.model), load_predictions(lofo_dir, args.model)
    if not same_test_windows(p_full, p_lofo):
        sys.exit("The full and LOFO runs were not tested on the same windows; cannot compare.")

    print("=" * 90)
    print(f"  Comment 2(d): {args.model}, IDV{k} unseen in training")
    print(f"  Full model: {full_dir}")
    print(f"  LOFO model: {lofo_dir}")
    print("=" * 90)

    # ---- Held-out fault ----------------------------------------------------
    b_full, b_lofo = held_out_behaviour(p_full, k), held_out_behaviour(p_lofo, k)
    rows = [
        ('Post-onset windows', 'n_windows', 0),
        ('Alarm rate (1 - P(NOC) > 0.90)', 'alarm_rate', 4),
        ('Called normal (argmax = NOC)', 'called_normal', 4),
        ('Confidently normal (P(NOC) > 0.90)', 'confidently_normal', 4),
        (f'Called IDV{k}', 'called_holdout', 4),
        ('Called another fault', 'called_other_fault', 4),
        ('Confidently another fault (> 0.90)', 'confidently_other_fault', 4),
        ('Mean max probability', 'mean_max_prob', 4),
        ('FDetT mean (timesteps)', 'fdet_mean', 2),
        ('FDetT std (timesteps)', 'fdet_std', 2),
        ('Runs detected', None, 0),
    ]
    held_rows = []
    print(f"\n  IDV{k} windows after onset     {'full model':>14} {'LOFO (unseen)':>14}")
    for label, key, nd in rows:
        if key is None:
            a = f"{b_full['fdet_detected']}/{b_full['fdet_total']}"
            b = f"{b_lofo['fdet_detected']}/{b_lofo['fdet_total']}"
        else:
            a, b = b_full[key], b_lofo[key]
        held_rows.append([label, a, b])
        print(f"  {label:<38} {fmt(a, nd):>14} {fmt(b, nd):>14}")

    print(f"\n  LOFO model: where the unseen IDV{k} windows go")
    for r in b_lofo['assigned_classes'][:8]:
        print(f"    {r['class']:<6} {r['share']*100:6.2f}% of windows, "
              f"mean confidence {r['mean_confidence']:.3f}, {r['share_confident']*100:5.1f}% above 0.90")

    # ---- Everything else ---------------------------------------------------
    m_full, m_lofo = load_eval(full_dir, args.model), load_eval(lofo_dir, args.model)
    fdr_a, fdr_b = per_fault(m_full, 'per_class_detection_rate'), per_fault(m_lofo, 'per_class_detection_rate')
    other_rows = [[f'IDV{f}', fdr_a[f], fdr_b[f], fdr_b[f] - fdr_a[f]]
                  for f in sorted(fdr_a) if f != k and f in fdr_b]
    deltas = np.array([r[3] for r in other_rows])
    not_k = p_full['y_true'] != k
    acc_full = float((p_full['y_pred'][not_k] == p_full['y_true'][not_k]).mean())
    acc_lofo = float((p_lofo['y_pred'][not_k] == p_lofo['y_true'][not_k]).mean())
    side = {
        'far_full': m_full['false_alarm_rate'], 'far_lofo': m_lofo['false_alarm_rate'],
        'accuracy_excl_holdout_full': acc_full, 'accuracy_excl_holdout_lofo': acc_lofo,
        'other_faults_fdr_max_abs_change': float(np.abs(deltas).max()),
        'other_faults_fdr_mean_abs_change': float(np.abs(deltas).mean()),
        'largest_fdr_changes': sorted(other_rows, key=lambda r: -abs(r[3]))[:5],
    }
    print(f"\n  Side effects on the rest of the test set (full -> LOFO):")
    print(f"    FAR                                 {fmt(side['far_full'])} -> {fmt(side['far_lofo'])}")
    print(f"    Accuracy, windows other than IDV{k:<3} {fmt(acc_full)} -> {fmt(acc_lofo)}")
    print(f"    Other 26 faults, |FDR change|       mean {side['other_faults_fdr_mean_abs_change']:.4f}, "
          f"max {side['other_faults_fdr_max_abs_change']:.4f}")
    for r in side['largest_fdr_changes'][:3]:
        print(f"      {r[0]:<6} {r[1]:.4f} -> {r[2]:.4f}")

    # ---- Plot --------------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for p, label, color, style in [(p_lofo, f'LOFO model (IDV{k} unseen)', 'tab:red', '-'),
                                   (p_full, 'Full model (trained on all faults)', 'tab:blue', '--')]:
        t, alarm, normal = time_profile(p, k)
        axes[0].plot(t, alarm, label=label, color=color, linestyle=style, linewidth=1.2)
        axes[1].plot(t, normal, label=label, color=color, linestyle=style, linewidth=1.2)
    axes[0].set_ylabel('Share of runs alarming')
    axes[1].set_ylabel('Share of runs called NOC')
    axes[1].set_xlabel(f'Timesteps after IDV{k} onset (10-step moving average)')
    for ax in axes:
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc='lower right', fontsize=8)
    fig.suptitle(f'{args.model}: IDV{k} test runs, seen vs unseen in training')
    fig.tight_layout()
    fig.savefig(out_base.with_suffix('.png'), dpi=150)
    plt.close(fig)
    print(f"\n  Saved: {out_base.with_suffix('.png')}")

    # ---- Tables ------------------------------------------------------------
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    write_sheet(wb, f'IDV{k} (held out)', ['Measure', 'Full model', f'LOFO (IDV{k} unseen)'], held_rows)
    write_sheet(wb, 'Assigned classes (LOFO)',
                ['Predicted class', 'Share of windows', 'Mean confidence', 'Share above 0.90'],
                [[r['class'], r['share'], r['mean_confidence'], r['share_confident']]
                 for r in b_lofo['assigned_classes']])
    write_sheet(wb, 'Assigned classes (full)',
                ['Predicted class', 'Share of windows', 'Mean confidence', 'Share above 0.90'],
                [[r['class'], r['share'], r['mean_confidence'], r['share_confident']]
                 for r in b_full['assigned_classes']])
    write_sheet(wb, 'Other faults FDR', ['Fault', 'Full model', 'LOFO model', 'Change'], other_rows)
    write_sheet(wb, 'Side effects', ['Measure', 'Full model', 'LOFO model'], [
        ['FAR', side['far_full'], side['far_lofo']],
        [f'Accuracy, windows other than IDV{k}', acc_full, acc_lofo],
        ['Other faults, mean |FDR change|', None, side['other_faults_fdr_mean_abs_change']],
        ['Other faults, max |FDR change|', None, side['other_faults_fdr_max_abs_change']],
    ])
    wb.save(out_base.with_suffix('.xlsx'))
    print(f"  Saved: {out_base.with_suffix('.xlsx')}")

    save_json({'model': args.model, 'holdout': k, 'full_model': b_full, 'lofo_model': b_lofo,
               'side_effects': side}, out_base.with_suffix('.json'))


if __name__ == '__main__':
    main()
