# Advanced Time Series Forecasting with Deep Learning & Attention

This repository implements a Seq2Seq attention-based model (PyTorch) for multi-step time-series forecasting.
It includes data generation, training, evaluation (RMSE, MAE, MAPE), baseline SARIMAX, attention visualization,
hyperparameter search with Optuna, and a short report.

**Contents**
- `data.py` — generate / load time series (synthetic + example CSV loader)
- `model.py` — Seq2Seq encoder-decoder with Bahdanau attention (PyTorch)
- `train.py` — training loop, checkpointing, hyperparameter config (saves model + scaler + config)
- `evaluate.py` — compute RMSE/MAE/MAPE, compare to SARIMAX baseline, and save `results/metrics_table.csv`
- `hp_search.py` — hyperparameter search with Optuna, saves `best_config.json` and `trials.json`
- `visualize_attention.py` — script to plot and save attention weight heatmaps
- `run_all.sh` — quick pipeline (data, quick train, evaluate)
- `run_experiments.sh` — full experiment pipeline (HP search → train best → evaluate → visualize)
- `notebook.ipynb` — starter notebook (simple quick run)
- `requirements.txt` — Python dependencies
- `report.md` — textual report and instructions
- `LICENSE`, `.gitignore`

## Quick start (local)

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
pip install optuna
```

### Quick sanity check

```bash
python train.py --quick --epochs 3
python evaluate.py
python visualize_attention.py
```

### Full experiment pipeline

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

## Files overview

See `report.md` for full details of the dataset, model, training procedure, evaluation metrics,
hyperparameter search space, and attention interpretation examples.
