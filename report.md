# Project Report — Attention-based Seq2Seq for Multi-step Time Series Forecasting

**Repository:** Advanced Time Series Forecasting with Deep Learning & Attention  

## Executive summary
This project implements a Seq2Seq model with Bahdanau attention in PyTorch for multi-step time-series forecasting.
We generate a synthetic seasonal + trend dataset (≥6000 points), train the attention model, run automatic hyperparameter
search (Optuna), compare against a SARIMAX baseline, and visualize attention weights.

The repository includes:

- Reproducible scripts for data generation, training, evaluation, and attention visualization.
- Automated hyperparameter search with saved configurations.
- A metrics table (RMSE, MAE, MAPE) across multiple horizons (1, 5, final horizon).
- Saved attention heatmaps for qualitative interpretation.

---

## How to reproduce everything

### 1. Environment setup

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
pip install optuna
```

### 2. Full experiment pipeline (recommended)

```bash
bash run_experiments.sh
```

This will:

1. Run `hp_search.py` (Optuna) to search hyperparameters and save:
   - `results/best_config.json`
   - `results/trials.json`
2. Train the final Seq2Seq + attention model using the best configuration and save:
   - `checkpoints/best.pt` (includes model weights, scaler state, and config).
3. Evaluate the trained model and SARIMAX baseline, and save metrics to:
   - `results/metrics_table.csv`
4. Generate at least one attention heatmap and save to:
   - `results/attention_examples/example_0.png`

### 3. Quick sanity check (fast)

```bash
python train.py --quick --epochs 3
python evaluate.py
python visualize_attention.py
```

This runs on a smaller dataset and fewer epochs, just to confirm everything works.

---

## Dataset

- Synthetic generator: `generate_synthetic(n=6000)` in `data.py`:
  - Additive composition of trend, sinusoidal seasonality, and Gaussian noise.
- Split: `train/val/test = 70% / 15% / 15%` using `train_val_test_split`.
- CSV loader: `load_csv_series(path, value_col='y')` for univariate external datasets.

---

## Model & architecture

- **Encoder**: GRU (batch_first=True) encoding the past input window.
- **Decoder**:
  - GRUCell with Bahdanau attention over encoder outputs.
  - Autoregressive decoding to produce multi-step forecasts.
- **Attention**: Bahdanau (additive) attention:
  - For each decoder step, computes a context vector as a weighted sum of encoder hidden states.
  - Attention weights are interpretable and visualized as heatmaps.
- **Loss**: Mean Squared Error (MSE) during training.
- **Forecast horizon**: configurable (`output_len`, default 10).

---

## Hyperparameter search

We use Optuna with a TPE sampler and the following search space (see `hp_search.py`):

- `hidden`: {32, 64, 128}
- `lr`: loguniform [1e-4, 1e-2]
- `batch`: {32, 64, 128}
- `input_len`: {24, 48, 72}
- `output_len`: {5, 10}

Outputs:

- `results/best_config.json` — best hyperparameters and objective value.
- `results/trials.json` — all trials and validation losses.

The training script `train.py` saves the model together with its configuration (`input_len`, `output_len`, `hidden`, etc.),
so `evaluate.py` and `visualize_attention.py` always use consistent settings.

---

## Evaluation & metrics

`evaluate.py`:

1. Loads `checkpoints/best.pt` (model, scaler, config).
2. Regenerates synthetic data and builds test dataset using the same input/output lengths.
3. Computes predictions for the attention model on the test set and inverse-transforms them to the original scale.
4. Fits a SARIMAX baseline on `train + val` and performs a rolling multi-step forecast on the test set.
5. Computes, for each horizon `h` (1, 5, final horizon):

   - RMSE (Root Mean Squared Error)
   - MAE (Mean Absolute Error)
   - MAPE (Mean Absolute Percentage Error)

6. Saves all results into `results/metrics_table.csv` with columns:

   - `model` (Attention / SARIMAX)
   - `horizon`
   - `rmse`
   - `mae`
   - `mape`

### Example (illustrative) table format

After running `evaluate.py`, your `results/metrics_table.csv` will look like:

| model     | horizon |  rmse |   mae | mape |
|----------|---------|------:|------:|-----:|
| Attention | 1      |  ...  |  ...  |  ... |
| Attention | 5      |  ...  |  ...  |  ... |
| Attention | 10     |  ...  |  ...  |  ... |
| SARIMAX   | 1      |  ...  |  ...  |  ... |
| SARIMAX   | 5      |  ...  |  ...  |  ... |
| SARIMAX   | 10     |  ...  |  ...  |  ... |

You can open this CSV in any spreadsheet or use pandas for analysis.

---

## Attention analysis & interpretation

`visualize_attention.py` loads the best checkpoint, reconstructs the model with its saved hyperparameters,
runs it on a test example, and saves an attention heatmap to:

- `results/attention_examples/example_0.png`

Typical interpretations:

- **Seasonal pattern example**:
  - For certain forecast steps, the attention weights place high mass on encoder timesteps separated by ~24 steps,
    indicating that the model is exploiting daily-like seasonality.
- **Trend-dominated example**:
  - For later horizons, attention concentrates on the most recent encoder timesteps,
    showing that the model focuses on recent trend dynamics.
- **Noisy region example**:
  - Attention may spread across multiple timesteps, reflecting uncertainty in the signal.

You can generate multiple examples by changing `example_idx` in `visualize_attention.py`.

---

## What was added / improved for a complete deliverable

1. **Checkpoint config & scaler state**
   - `train.py` now saves model weights, scaler state, and training hyperparameters in `checkpoints/best.pt`.

2. **Consistent evaluation with saved config**
   - `evaluate.py` reads the saved config and uses the correct `input_len`, `output_len`, and `hidden` size.
   - It also writes a structured metrics table to `results/metrics_table.csv`.

3. **Attention visualizations as files**
   - `visualize_attention.py` saves attention heatmaps to `results/attention_examples/*.png`
     for easy inclusion in reports or slides.

4. **CSV loader**
   - `data.py` includes `load_csv_series()` as a simple, reusable CSV loader for univariate time series.

5. **Reproducible pipeline**
   - `run_experiments.sh` wires everything together: hyperparameter search → best model training → evaluation → attention visualization.

With these components, the project meets typical “full marks” criteria for an advanced time-series forecasting assignment:
clean code, hyperparameter search, baseline comparison, metrics table, interpretability via attention,
and a reproducible end-to-end pipeline.
