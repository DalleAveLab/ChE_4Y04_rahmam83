#!/usr/bin/env python3
"""
Shared helpers for the reviewer-revision scripts in revisions/.

Nothing here imports torch, so the analysis scripts run on any machine that
has the saved predictions.npz and eval_metrics.json files.
"""

import sys
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.config_loader import load_config  # noqa: E402

BASELINE_CONFIG = ROOT / 'configs' / 'config.yaml'
PARAMS_DIR      = ROOT / 'revisions' / 'params'
ALARM_THRESHOLD = 0.90   # alarm when 1 - P(NOC) > 0.90, as in scripts/evaluate.py
FAULT_START     = 600    # fault inserted at this sample index in every run


# ======================================================================
# Paths and loading
# ======================================================================
def resolve(path) -> Path:
    """Treat relative paths as relative to the repo root, so scripts work from any folder."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def config_results_dir(config_path) -> Path:
    return resolve(load_config(str(resolve(config_path))).results_dir)


def config_processed_dir(config_path) -> Path:
    return resolve(load_config(str(resolve(config_path))).output_dir)


def load_eval(results_dir, model: str) -> dict:
    path = Path(results_dir) / model / 'eval_metrics.json'
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Has this model been trained and evaluated?")
    with open(path, 'r') as f:
        return json.load(f)


def load_predictions(results_dir, model: str) -> dict:
    path = Path(results_dir) / model / 'predictions.npz'
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Has this model been trained?")
    with np.load(path, allow_pickle=True) as d:
        return {k: d[k] for k in d.files}


def fault_of_run(run_id) -> int:
    """'IDV12_Run7' -> 12"""
    return int(str(run_id).split('_')[0][3:])


def same_test_windows(a: dict, b: dict) -> bool:
    """True if two predictions.npz dicts cover the same windows in the same order."""
    return (len(a['y_true']) == len(b['y_true'])
            and np.array_equal(a['y_true'], b['y_true'])
            and np.array_equal(a['Run_ID'], b['Run_ID'])
            and np.array_equal(a['end_idx'], b['end_idx']))


# ======================================================================
# Headline metrics (pooled the same way as the Overall rows of model_evaluation.xlsx)
# ======================================================================
def pooled_timing(timing_metrics: dict, exclude=(15,)) -> dict:
    """Pool per-fault timing results over all faults except `exclude`."""
    fdet, fdiag = [], []
    n_det = n_runs = n_first_correct = 0
    n_diag_w = n_correct_w = n_post_w = 0
    for k, t in timing_metrics.items():
        if int(k) in exclude:
            continue
        fdet  += t.get('fdet_times', [])
        fdiag += t.get('fdiag_times', [])
        n_det           += t.get('fdet_detected', 0)
        n_runs          += t.get('fdiag_total', 0)
        n_first_correct += t.get('first_diag_correct', 0)
        n_diag_w        += t.get('n_diag_windows', 0)
        n_correct_w     += t.get('n_correct_windows', 0)
        n_post_w        += t.get('n_post_fault_windows', 0)

    return {
        'fdet_mean':        float(np.mean(fdet))  if fdet  else None,
        'fdet_std':         float(np.std(fdet))   if fdet  else None,
        'fdet_detected':    n_det,
        'runs':             n_runs,
        'fdiag_mean':       float(np.mean(fdiag)) if fdiag else None,
        'fdiag_std':        float(np.std(fdiag))  if fdiag else None,
        'correct_diag_pct': 100.0 * n_correct_w / n_diag_w if n_diag_w else None,
        # FDCP: % of runs whose first confident (> 0.90) diagnosis is the true fault.
        # Excluding IDV15 this reproduces the manuscript's Table 4 (EfficientKAN 90.7%).
        'fdcp':             100.0 * n_first_correct / n_runs if n_runs else None,
        'coverage_pct':     100.0 * n_diag_w / n_post_w if n_post_w else None,
    }


# (key, label) in display order
HEADLINE = [
    ('accuracy',     'Accuracy'),
    ('macro_f1',     'Macro F1'),
    ('far',          'FAR'),
    ('fdr',          'FDR'),
    ('fdet_all',     'FDetT, all faults (timesteps)'),
    ('fdet_excl15',  'FDetT, excl. IDV15 (timesteps)'),
    ('fdiag_excl15', 'FDiagT, excl. IDV15 (timesteps)'),
    ('fdcp',         'FDCP, excl. IDV15 (%)'),
    ('correct_diag', 'Correct diag. windows, excl. IDV15 (%)'),
]
HEADLINE_LABELS = dict(HEADLINE)


def headline_metrics(m: dict) -> dict:
    """Scalar metrics reported in the manuscript tables, from one eval_metrics.json."""
    tm = m.get('timing_metrics', {})
    t_all = pooled_timing(tm, exclude=())
    t_ex  = pooled_timing(tm, exclude=(15,))
    return {
        'accuracy':     m['accuracy'],
        'macro_f1':     m['macro_f1'],
        'far':          m.get('false_alarm_rate'),
        'fdr':          m.get('detection_rate'),
        'fdet_all':     t_all['fdet_mean'],
        'fdet_excl15':  t_ex['fdet_mean'],
        'fdiag_excl15': t_ex['fdiag_mean'],
        'fdcp':         t_ex['fdcp'],
        'correct_diag': t_ex['correct_diag_pct'],
    }


def per_fault(m: dict, key: str) -> dict:
    """{fault_int: value} for a per-class dict in eval_metrics.json, faults only (no NOC)."""
    return {int(k): v for k, v in m.get(key, {}).items() if int(k) != 0}


# ======================================================================
# Output helpers
# ======================================================================
def fmt(v, nd=4) -> str:
    if v is None:
        return '-'
    if isinstance(v, (float, np.floating)):
        return f'{v:.{nd}f}'
    return str(v)


def to_builtin(obj):
    """Make numpy scalars/arrays JSON-serialisable."""
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(to_builtin(obj), f, indent=2)
    print(f"  Saved: {path}")


def write_sheet(wb, title: str, headers: list, rows: list, highlight=None, number_format='0.0000'):
    """Add a simple table sheet: blue header row, optional row highlight(row) -> bool."""
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    ws = wb.create_sheet(title[:31])
    for c, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.font = Font(bold=True, color='FFFFFF')
        cell.fill = PatternFill('solid', fgColor='4472C4')
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)

    for r, row in enumerate(rows, 2):
        for c, v in enumerate(row, 1):
            cell = ws.cell(row=r, column=c, value=to_builtin(v))
            if isinstance(v, (float, np.floating)):
                cell.number_format = number_format
        if highlight is not None and highlight(row):
            for c in range(1, len(row) + 1):
                ws.cell(row=r, column=c).fill = PatternFill('solid', fgColor='FCE4D6')

    for c in range(1, len(headers) + 1):
        width = max(len(str(ws.cell(row=r, column=c).value or '')) for r in range(1, len(rows) + 2))
        ws.column_dimensions[get_column_letter(c)].width = min(max(10, width + 2), 45)
    return ws
