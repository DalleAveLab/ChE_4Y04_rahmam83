# Reviewer revisions: comments 2(d), 4 and 5 (Reviewer 2)

Everything for these three comments lives in this folder. No existing file in the repo is changed. The scripts here import the existing training and evaluation code, and the existing scripts are run with `--config`. Every output goes into a `results_*` subfolder, which the repo's `.gitignore` already excludes.

All runs use **WavKAN** (`wavelet_kan`, the best Exp 2 model by accuracy and macro F1) with the tuned Exp 2 hyperparameters. Nothing is re-tuned. Run every command from the repo root.

```
revisions/
├── common.py                    shared helpers (no torch)
├── setup_params.py              collects tuned hyperparameters into params/
├── params/<model>/best_params.json
├── c5_no_add/                   comment 5: drop add(1)-add(8)
│   ├── config_no_add.yaml
│   └── compare_no_add.py
├── c4_seeds/                    comment 4: seeds, CIs, paired tests
│   ├── run_seeds.py
│   ├── summarize_seeds.py
│   ├── bootstrap_ci.py          no training
│   └── paired_tests.py          no training
└── c2d_unseen_fault/            comment 2(d): leave-one-fault-out
    ├── run_lofo.py
    └── analyze_lofo.py
```

## 0. Setup (once, on the training machine)

```bash
python revisions/setup_params.py
```

This copies `best_params` from each Exp 2 `results_N200_tr160_v0_te40/<model>/metrics.json` into `revisions/params/`. If the Exp 1 `results_N50_tr30_v10_te10/<model>/best_params.json` files are present, it checks they match and stops if they don't. The committed `params/` were made on the laptop, where only the four ANN baselines could be cross-checked (all four matched). Rerun it on the desktop to cross-check the KANs.

Requires the Exp 2 windows in `data/processed_N200_tr160_v0_te40/windows/` and the Exp 2 results in `results_N200_tr160_v0_te40/`.

## 1. Comment 5: inputs without add(1)-add(8). Do this first.

Same pipeline, seed and split as Exp 2. The only difference is that the 8 additional measurements (`Feed A/D/E/A and C temp`, `Reactor cooling inlet temp/flow`, `Condenser cooling inlet temp/flow`) are dropped. That leaves 31 inputs: XMEAS(1-22) plus the 9 XMVs that are not constant in Mode 1.

```bash
python scripts/run_pipeline.py   --config revisions/c5_no_add/config_no_add.yaml
python scripts/create_windows.py --config revisions/c5_no_add/config_no_add.yaml
python scripts/train_best.py --model wavelet_kan --config revisions/c5_no_add/config_no_add.yaml --params-dir revisions/params
python scripts/evaluate.py   --model wavelet_kan --config revisions/c5_no_add/config_no_add.yaml
python revisions/c5_no_add/compare_no_add.py
```

- `run_pipeline` extracts the H5 file again into `data/processed_noadd_N200_tr160_v0_te40/`. Check free disk space first: `data/processed_N200_tr160_v0_te40/` is 14 GB, and this folder will be somewhat smaller (31 rather than 39 inputs).
- `compare_no_add.py` first checks that exactly the 8 add variables were removed and that the test windows are identical to Exp 2. It then writes `revisions/c5_no_add/results_N200_tr160_v0_te40/comparison_wavelet_kan.xlsx/.json`: headline metrics, and per-fault FDR, F1, FDetT and FDiagT side by side. Faults IDV 3, 4, 5, 9, 10, 11 and 12 are highlighted.
- **Decision point:** if results change a lot, the team may move the main results to 31 inputs. Then steps 2 and 3 should use the no-add windows. Add `--config revisions/c5_no_add/config_no_add.yaml` to `run_seeds.py` / `run_lofo.py`, and point the analysis scripts at the no-add results with `--baseline-dir`.

## 2. Comment 4: seeds, confidence intervals, paired tests

**Training-seed variability** (5 WavKAN training runs; finished seeds are skipped on restart):

```bash
python revisions/c4_seeds/run_seeds.py                # seeds 42,1,2,3,4
python revisions/c4_seeds/summarize_seeds.py
```

- The seed controls weight initialisation and mini-batch order. The data split stays fixed, so the spread measures training variance only.
- Seed 42 uses the published configuration, so it also serves as a **reproducibility check**. `summarize_seeds.py` compares it with the Exp 2 run window by window. Training uses `use_deterministic_algorithms(True, warn_only=True)`, so some GPU operations may not be bit-identical. On CPU the rerun was identical.
- Output: `results_seeds/seed_summary_wavelet_kan.xlsx/.json` with per-seed metrics, mean, std and 95% t-interval. It also shows which other Exp 2 models fall inside the WavKAN seed range (a difference inside that range is within training noise), and per-fault FDR/FDetT across seeds.

**No training needed** (run any time, takes seconds):

```bash
python revisions/c4_seeds/bootstrap_ci.py     # 95% CIs by resampling the 40 test runs per fault
python revisions/c4_seeds/paired_tests.py     # Friedman (8 models) + Wilcoxon WavKAN vs MLP/RNN/LSTM/CNN
```

Outputs are in `revisions/c4_seeds/results_stats/`. Read them alongside the seed results:

- The bootstrap intervals cover **test-set sampling only**, and they are very narrow (about ±0.0005 in accuracy) because the test set has about 2M windows. Nearly every model difference therefore "excludes 0". That says nothing about whether the difference would survive retraining. The seed spread answers that. The reviewer's point is that retraining moves results more than the gaps between models.
- `paired_tests.py` uses the 27 faults as paired units, comparing one trained model per architecture. Like the bootstrap, it does not include training variance.
- A Wilcoxon test across seeds isn't useful with 5 seeds: the smallest possible two-sided p is 0.0625.

Definitions used (they match the manuscript tables):
- FAR/FDR use the 0.90 alarm threshold.
- **FDCP** is the percentage of runs whose first confident (> 0.90) diagnosis is the true fault, pooled over faults excluding IDV15. This reproduces Table 4's 90.7% for EfficientKAN.

## 3. Comment 2(d): leave-one-fault-out (IDV1 unseen)

```bash
python revisions/c2d_unseen_fault/run_lofo.py --holdout 1
python revisions/c2d_unseen_fault/analyze_lofo.py --holdout 1
```

- `run_lofo.py` retrains WavKAN exactly as in Exp 2, but drops every training window from the IDV1 runs (prefix `IDV1_`, so IDV10-19 are kept). It tests on the full, unchanged Exp 2 test set. The output layer keeps all 29 classes, and IDV1 is simply never a target. Peak memory is about the same as an Exp 2 training run.
- `analyze_lofo.py` compares the LOFO model with the Exp 2 model on the IDV1 test windows:
  - alarm rate
  - how often IDV1 is called normal, and called normal with > 0.90 confidence (the reviewer's concern)
  - which known faults it is mistaken for, and with what confidence
  - detection time per run

  It also checks that FAR and the other 26 faults barely change. Outputs are `results_lofo_IDV1/lofo_analysis_wavelet_kan.xlsx/.json/.png`.
- Why IDV1: Exp 2 detects it almost perfectly (FDR 0.999, FDetT 1.8), so a drop reflects the fault being unseen. It also does not act through add(1)-add(8), so it doesn't overlap with comment 5.

## Compute

Each training run costs about one Exp 2 WavKAN run (8.6M training windows, up to 100 epochs, patience 10):
- comment 5: 1 run, plus re-extracting the H5
- comment 4: 5 runs
- 2(d): 1 run

Everything else runs on saved predictions.

## Testing done before handover (laptop, CPU)

- The full chain of every script was run on a tiny extract: 3 runs per IDV from the raw H5, 2 epochs.
- The no-add config produced exactly 31 inputs, with the 8 add columns matched by name.
- The seed-42 rerun was identical to `train_best.py`, and resuming skips finished seeds.
- LOFO dropped only the IDV1 runs.
- `bootstrap_ci.py` and `paired_tests.py` were run on the real Exp 2 predictions. The point estimates match `eval_metrics.json` exactly.

## Not code (manuscript/response)

- The Abstract's "on every reported metric" claim is contradicted by the current Exp 2 numbers, whatever the seeds show. That needs a text change.
- The EfficientKAN values in Tables A.12/A.13 (FAR 0.0011, FDCP 93.4%) were not found in any results folder on the laptop; the only EfficientKAN run has FAR 0.0017 and FDCP 90.7%. Trace which run produced the appendix tables.

## Getting results back

`results_*/` folders, `*.npz` and `*.xlsx` are gitignored. To sync the small summaries through git, force-add the JSON files, e.g. `git add -f revisions/c4_seeds/results_seeds/seed_summary_wavelet_kan.json`. Otherwise copy the folders across by hand.
