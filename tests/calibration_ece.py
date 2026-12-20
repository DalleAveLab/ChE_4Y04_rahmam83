#!/usr/bin/env python3
"""
Calibration check (Reviewer 2, comment 2b): Expected Calibration Error (ECE)
and reliability diagrams, computed post hoc from saved predictions.npz.

Two calibration views are reported, one per decision rule in the manuscript:

  1. Top-label (diagnosis view)
       confidence = max_k P(k | window)        (the predicted class's probability)
       outcome    = 1 if predicted class == true class, else 0

  2. Detection score (alarm view)
       confidence = 1 - P(NOC | window)        (the score thresholded at 0.90)
       outcome    = 1 if the window is truly faulty (y_true != 0), else 0

For each view, windows are grouped into bins by confidence, and within each bin
the mean confidence is compared with the observed frequency of the outcome:

    ECE = sum_b (n_b / N) * | outcome_rate_b - mean_confidence_b |
    MCE = max_b             | outcome_rate_b - mean_confidence_b |

ECE = 0 means perfectly calibrated. Positive (confidence - outcome) gaps mean
over-confidence; negative gaps mean under-confidence.

Outputs (in tests/calibration_ece/):
  calibration_summary.csv            one row per model and view
  <model>_bins.csv                   per-bin table (the numbers behind the diagram)
  <model>_reliability.png            reliability diagrams for both views

Usage:
    python tests/calibration_ece.py                          # all models
    python tests/calibration_ece.py --model wavelet_kan,mlp
    python tests/calibration_ece.py --binning mass           # equal-count bins
    python tests/calibration_ece.py --results-dir results_N200_tr160_v0_te40
    python tests/calibration_ece.py --self-test              # verify the ECE code on synthetic data
"""

import sys
import csv
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from configs.config_loader import load_config

ALL_VARIANTS = [
    'efficient_kan', 'fourier_kan', 'wavelet_kan', 'fast_kan',
    'mlp', 'cnn', 'rnn', 'lstm',
]
CONFIG_PATH = ROOT / 'configs' / 'config.yaml'
OUT_DIR     = Path(__file__).parent / 'calibration_ece'
HIGH_CONF   = 0.90   # matches the manuscript's diagnosis / alarm cut-off


# ======================================================================
# Core calibration functions
# ======================================================================
def bin_assignments(conf: np.ndarray, n_bins: int, strategy: str) -> np.ndarray:
    """
    Return a bin index (0 .. n_bins-1) for every window.

    width : equal-width bins over [0, 1]   (standard ECE, Guo et al. 2017)
    mass  : equal-count bins               (each bin holds ~N/n_bins windows;
                                            avoids one bin holding most of the data)
    """
    if strategy == 'width':
        # conf == 1.0 would land in bin n_bins, so clip it into the last bin
        return np.minimum((conf * n_bins).astype(np.int64), n_bins - 1)

    if strategy == 'mass':
        order = np.argsort(conf, kind='stable')
        idx = np.empty(len(conf), dtype=np.int64)
        for b, chunk in enumerate(np.array_split(order, n_bins)):
            idx[chunk] = b
        return idx

    raise ValueError(f"Unknown binning strategy: {strategy}")


def reliability_table(conf: np.ndarray, outcome: np.ndarray,
                      n_bins: int = 15, strategy: str = 'width') -> list[dict]:
    """
    Per-bin calibration statistics.

    conf    : (N,) predicted probability of the event, in [0, 1]
    outcome : (N,) 1 if the event happened, else 0
    Returns a list of dicts (empty bins are skipped):
        lo, hi, n, mean_conf, outcome_rate, gap (= mean_conf - outcome_rate)
    """
    conf    = np.asarray(conf, dtype=np.float64)
    outcome = np.asarray(outcome, dtype=np.float64)
    idx = bin_assignments(conf, n_bins, strategy)

    # Sum confidences and outcomes per bin in one pass each
    counts   = np.bincount(idx, minlength=n_bins)
    sum_conf = np.bincount(idx, weights=conf,    minlength=n_bins)
    sum_out  = np.bincount(idx, weights=outcome, minlength=n_bins)

    rows = []
    for b in range(n_bins):
        if counts[b] == 0:
            continue
        in_bin = idx == b
        mean_conf    = sum_conf[b] / counts[b]
        outcome_rate = sum_out[b] / counts[b]
        rows.append({
            'bin':          b,
            'lo':           float(conf[in_bin].min()) if strategy == 'mass' else b / n_bins,
            'hi':           float(conf[in_bin].max()) if strategy == 'mass' else (b + 1) / n_bins,
            'n':            int(counts[b]),
            'mean_conf':    float(mean_conf),
            'outcome_rate': float(outcome_rate),
            'gap':          float(mean_conf - outcome_rate),
        })
    return rows


def calibration_errors(rows: list[dict]) -> dict:
    """ECE (count-weighted mean |gap|) and MCE (worst-bin |gap|) from a reliability table."""
    n_total = sum(r['n'] for r in rows)
    ece = sum(r['n'] / n_total * abs(r['gap']) for r in rows)
    mce = max(abs(r['gap']) for r in rows)
    return {'ece': ece, 'mce': mce}


# ======================================================================
# Per-model evaluation
# ======================================================================
def evaluate_model(preds_path: Path, n_bins: int, strategy: str) -> dict:
    data   = np.load(preds_path, allow_pickle=True)
    y_prob = data['y_prob']
    y_true = data['y_true']

    pred = y_prob.argmax(axis=1)
    conf = y_prob.max(axis=1)
    correct = (pred == y_true)

    views = {
        # Diagnosis view: is the predicted class right as often as its confidence says?
        'top_label': (conf, correct.astype(np.float64)),
        # Alarm view: among windows scored s = 1 - P(NOC), is a fraction s truly faulty?
        'detection': (1.0 - y_prob[:, 0], (y_true != 0).astype(np.float64)),
    }

    result = {'n_windows': len(y_true), 'accuracy': float(correct.mean()),
              'mean_conf': float(conf.mean()), 'views': {}}

    for name, (c, o) in views.items():
        rows = reliability_table(c, o, n_bins=n_bins, strategy=strategy)
        errs = calibration_errors(rows)
        result['views'][name] = {
            'rows': rows,
            'ece': errs['ece'],
            'mce': errs['mce'],
            # Signed overall gap: >0 over-confident, <0 under-confident
            'overall_gap': float(c.mean() - o.mean()),
        }

    # Reviewer's specific point: how many WRONG predictions are still above 0.90?
    wrong = ~correct
    result['frac_wrong_above_090'] = float((conf[wrong] > HIGH_CONF).mean()) if wrong.any() else 0.0
    result['n_wrong_above_090']    = int((conf[wrong] > HIGH_CONF).sum())
    return result


# ======================================================================
# Outputs
# ======================================================================
def plot_reliability(model: str, result: dict, strategy: str, out_path: Path):
    titles = {
        'top_label': ('Top-label (diagnosis view)', 'Confidence = max P(k)', 'Accuracy'),
        'detection': ('Detection score (alarm view)', 'Score = 1 - P(NOC)', 'Fraction truly faulty'),
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5),
                             gridspec_kw={'height_ratios': [3, 1]}, sharex='col')

    for col, view in enumerate(['top_label', 'detection']):
        v = result['views'][view]
        rows = v['rows']
        centers = np.array([(r['lo'] + r['hi']) / 2 for r in rows])
        widths  = np.array([r['hi'] - r['lo'] for r in rows])
        widths  = np.maximum(widths, 0.01)  # equal-mass bins near 1.0 can be very narrow
        mconf   = np.array([r['mean_conf'] for r in rows])
        rate    = np.array([r['outcome_rate'] for r in rows])
        counts  = np.array([r['n'] for r in rows])

        title, xlabel, ylabel = titles[view]
        ax = axes[0, col]
        ax.bar(centers, rate, width=widths, edgecolor='black', linewidth=0.5,
               color='steelblue', alpha=0.8, label='Observed')
        # Gap between what the model claimed and what happened, per bin
        ax.bar(centers, mconf - rate, bottom=rate, width=widths, edgecolor='crimson',
               linewidth=0.5, color='crimson', alpha=0.3, hatch='//', label='Gap to confidence')
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Perfect calibration')
        ax.axvline(HIGH_CONF, color='gray', linestyle=':', linewidth=1, label='0.90 cut-off')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}\nECE = {v['ece']*100:.2f}%   MCE = {v['mce']*100:.2f}%", fontsize=10)
        ax.legend(fontsize=8, loc='upper left')
        ax.grid(True, alpha=0.3)

        # Window counts per bin (log scale: most windows sit near 0 or 1)
        axc = axes[1, col]
        axc.bar(centers, counts, width=widths, color='gray', edgecolor='black', linewidth=0.5)
        axc.set_yscale('log')
        axc.set_xlabel(xlabel)
        axc.set_ylabel('Windows')
        axc.grid(True, alpha=0.3)

    fig.suptitle(f"Reliability diagrams: {model}  ({strategy} bins, test set)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def write_bins_csv(model: str, result: dict, out_path: Path):
    with open(out_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['view', 'bin', 'lo', 'hi', 'n', 'mean_conf', 'outcome_rate', 'gap'])
        for view, v in result['views'].items():
            for r in v['rows']:
                w.writerow([view, r['bin'], f"{r['lo']:.4f}", f"{r['hi']:.4f}", r['n'],
                            f"{r['mean_conf']:.5f}", f"{r['outcome_rate']:.5f}", f"{r['gap']:+.5f}"])


def write_summary_csv(results: dict, out_path: Path):
    with open(out_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'view', 'n_windows', 'accuracy', 'mean_conf',
                    'ECE_%', 'MCE_%', 'overall_gap_%', 'frac_wrong_above_0.90', 'n_wrong_above_0.90'])
        for model, res in results.items():
            for view, v in res['views'].items():
                w.writerow([model, view, res['n_windows'], f"{res['accuracy']:.4f}",
                            f"{res['mean_conf']:.4f}", f"{v['ece']*100:.3f}", f"{v['mce']*100:.3f}",
                            f"{v['overall_gap']*100:+.3f}", f"{res['frac_wrong_above_090']:.4f}",
                            res['n_wrong_above_090']])


# ======================================================================
# Self-test: check the ECE code on synthetic data with a known answer
# ======================================================================
def self_test():
    rng = np.random.default_rng(0)
    n = 1_000_000
    conf = rng.uniform(0.0, 1.0, n)

    # Case 1: perfectly calibrated. The event happens with probability = confidence.
    outcome = (rng.uniform(size=n) < conf).astype(float)
    ece_cal = calibration_errors(reliability_table(conf, outcome))['ece']

    # Case 2: over-confident by exactly 0.10. The event happens with probability conf - 0.10.
    true_p = np.clip(conf - 0.10, 0.0, 1.0)
    outcome = (rng.uniform(size=n) < true_p).astype(float)
    ece_over = calibration_errors(reliability_table(conf, outcome))['ece']
    # Expected: gap is 0.10 everywhere except conf < 0.10 (gap = conf there),
    # so ECE = 0.9 * 0.10 + integral_0^0.1 c dc = 0.09 + 0.005 = 0.095
    expected_over = 0.095

    # Case 3: equal-mass binning must agree on the calibrated case
    outcome = (rng.uniform(size=n) < conf).astype(float)
    ece_mass = calibration_errors(reliability_table(conf, outcome, strategy='mass'))['ece']

    print("Self-test (synthetic data, N = 1,000,000)")
    print(f"  Perfectly calibrated     ECE = {ece_cal*100:.3f}%   (expected ~0%)")
    print(f"  Over-confident by 0.10   ECE = {ece_over*100:.3f}%   (expected ~{expected_over*100:.1f}%)")
    print(f"  Calibrated, mass bins    ECE = {ece_mass*100:.3f}%   (expected ~0%)")

    ok = ece_cal < 0.005 and abs(ece_over - expected_over) < 0.005 and ece_mass < 0.005
    print("  PASS" if ok else "  FAIL")
    return ok


# ======================================================================
# Main
# ======================================================================
def main():
    parser = argparse.ArgumentParser(description='Post-hoc ECE and reliability diagrams')
    parser.add_argument('--model', type=str, default=','.join(ALL_VARIANTS),
                        help='Comma-separated model names (default: all 8)')
    parser.add_argument('--results-dir', type=str, default=None,
                        help='Results directory (default: derived from configs/config.yaml)')
    parser.add_argument('--n-bins', type=int, default=15)
    parser.add_argument('--binning', choices=['width', 'mass'], default='width')
    parser.add_argument('--self-test', action='store_true',
                        help='Only run the synthetic-data check and exit')
    args = parser.parse_args()

    if args.self_test:
        sys.exit(0 if self_test() else 1)

    results_dir = Path(args.results_dir) if args.results_dir else ROOT / load_config(str(CONFIG_PATH)).results_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models = [m.strip() for m in args.model.split(',')]

    print(f"Results dir: {results_dir}")
    print(f"Binning:     {args.n_bins} {args.binning} bins\n")
    print(f"{'Model':<14} {'Acc':>7} {'MeanConf':>9} | {'ECE top':>8} {'MCE top':>8} {'gap top':>8} "
          f"| {'ECE det':>8} {'MCE det':>8} {'gap det':>8} | {'wrong>0.9':>9}")
    print('-' * 112)

    results = {}
    for model in models:
        preds_path = results_dir / model / 'predictions.npz'
        if not preds_path.exists():
            print(f"{model:<14} predictions.npz not found, skipping")
            continue
        res = evaluate_model(preds_path, args.n_bins, args.binning)
        results[model] = res

        t, d = res['views']['top_label'], res['views']['detection']
        print(f"{model:<14} {res['accuracy']:>7.4f} {res['mean_conf']:>9.4f} | "
              f"{t['ece']*100:>7.2f}% {t['mce']*100:>7.2f}% {t['overall_gap']*100:>+7.2f}% | "
              f"{d['ece']*100:>7.2f}% {d['mce']*100:>7.2f}% {d['overall_gap']*100:>+7.2f}% | "
              f"{res['frac_wrong_above_090']*100:>8.1f}%")

        suffix = '' if args.binning == 'width' else '_mass'
        write_bins_csv(model, res, OUT_DIR / f'{model}_bins{suffix}.csv')
        plot_reliability(model, res, args.binning, OUT_DIR / f'{model}_reliability{suffix}.png')

    if results:
        suffix = '' if args.binning == 'width' else '_mass'
        write_summary_csv(results, OUT_DIR / f'calibration_summary{suffix}.csv')
        print(f"\nSaved per-model bins, reliability diagrams and summary to: {OUT_DIR}")
        print("gap = mean confidence - observed rate  (+ over-confident, - under-confident)")


if __name__ == '__main__':
    main()
