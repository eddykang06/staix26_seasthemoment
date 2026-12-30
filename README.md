# STAI-X Challenge 2026: MoE Pipeline + XGBoost Expert

A Mixture-of-Experts forecasting pipeline submitted to the [2026 STAI-X Challenge](https://statsupai.org/STAIX2026/challenge.html), hosted by the Harvard Departments of Statistics and Biostatistics. The task is to predict `rate_per_10000_ed_visits`, the suspected nonfatal overdose emergency department (ED) visit rate per 10,000 total ED visits, for held-out rows across 6 time periods × 51 jurisdictions × 3 drug categories. The data combines tabular, text and image inputs from a real public health dataset. The metric is block-averaged MAE across `all_drugs`, `all_opioids` and `all_stimulants`.

My contribution is the XGBoost tree expert in `experts/eddy/`, which produces `expert_eddy.csv` for the final ensemble.

## How it works

```text
data/ ──► Jasmine  (healthcare LightGBM)         ─┐
      ├─► Lenny    (multimodal transformer)       ├─► inverse-MAE weighting ──► submission.csv
      ├─► William  (statistics + temporal models) │   (per drug category)
      └─► Eddy     (tuned XGBoost)               ─┘
```

## Layout

```text
SEAStheMoment_STAIX26_submission.ipynb   # Runs all experts and blends them
data/                                    # Challenge data
experts/
├── eddy/
│   ├── run_expert.py                    # Expert entrypoint
│   └── src/
│       ├── data_loader.py               # Train/val/sample loading + PNG sidecars
│       ├── features.py                  # Multimodal feature engineering
│       ├── predict.py                   # Train → predict → CSV
│       ├── config.py                    # Tuned XGBoost hyperparameters
│       └── tuning.py                    # Time-grouped CV for tuning
├── jasmine/                             # Healthcare LightGBM expert
├── lenny/                               # Multimodal transformer expert
└── william/                             # Classical statistics expert
```

## Quick start

Requires Python 3.10+ (the transformer expert needs a GPU, the XGBoost expert runs on CPU).

```bash
git clone https://github.com/eddykang06/staix26_seasthemoment.git
cd staix26_seasthemoment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run the full pipeline:

```bash
jupyter lab SEAStheMoment_STAIX26_submission.ipynb
```

## Training

The XGBoost expert fits one regression model per drug category on these features:

- **Tabular:** region, period ordering, weather interactions and Google Trends aggregates
- **Text:** regex counts of drug, opioid, stimulant and statistical mentions in health department releases
- **Image:** MAT-density PNGs summarized into intensity statistics and hotspot counts
- **Temporal:** state-level 3- and 12-period rolling mean and std

```bash
python experts/eddy/run_expert.py data expert_eddy.csv
```

On Kaggle, use `/kaggle/input/staix-challenge` as the data path.

## Eval

Hyperparameters are tuned per category by minimizing mean out-of-fold MAE over 4 time-grouped folds, which limits temporal leakage and favors generalization to future periods. See `experts/eddy/src/tuning.py`.
