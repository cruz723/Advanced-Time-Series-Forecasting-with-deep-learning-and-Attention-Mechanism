"""hp_search.py

Hyperparameter search using Optuna (random/TPE). This script runs short trials by default.
It saves best params to `results/best_config.json` and full trials to `results/trials.json`.

Usage:
    pip install -r requirements.txt
    pip install optuna
    python hp_search.py --trials 50 --quick    # quick mode uses reduced data/epochs
"""

import os
import json
import argparse
import optuna
import torch
import numpy as np
from torch.utils.data import DataLoader
import torch.nn as nn

from data import generate_synthetic, TimeSeriesDataset, train_val_test_split
from model import Seq2Seq


def objective(trial, quick=False):
    # Hyperparameters to search
    hidden = trial.suggest_categorical('hidden', [32, 64, 128])
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    batch = trial.suggest_categorical('batch', [32, 64, 128])
    input_len = trial.suggest_categorical('input_len', [24, 48, 72])
    output_len = trial.suggest_categorical('output_len', [5, 10])
    epochs = 3 if quick else 12

    df = generate_synthetic(2000 if quick else 6000)
    train_df, val_df, _ = train_val_test_split(df)
    train_ds = TimeSeriesDataset(train_df, input_len=input_len, output_len=output_len)
    val_ds = TimeSeriesDataset(val_df, input_len=input_len, output_len=output_len, scaler=train_ds.scaler)
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Seq2Seq(input_size=1, hidden_size=hidden, output_len=output_len).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_val = float('inf')

    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad()
            pred, _ = model(x, tgt=y, teacher_forcing=True)
            loss = loss_fn(pred, y)
            loss.backward()
            opt.step()

        # validation
        model.eval()
        running = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                pred, _ = model(x)
                running += loss_fn(pred, y).item() * x.size(0)
        val_loss = running / len(val_loader.dataset)
        if val_loss < best_val:
            best_val = val_loss
    return best_val


def run_search(args):
    os.makedirs('results', exist_ok=True)
    sampler = optuna.samplers.TPESampler()
    study = optuna.create_study(direction='minimize', sampler=sampler)
    func = lambda trial: objective(trial, quick=args.quick)
    study.optimize(func, n_trials=args.trials, n_jobs=1)

    best = study.best_params
    with open('results/best_config.json', 'w') as f:
        json.dump({'best_params': best, 'best_value': study.best_value}, f, indent=2)

    # save trials
    trials = []
    for t in study.trials:
        trials.append({'params': t.params, 'value': t.value})
    with open('results/trials.json', 'w') as f:
        json.dump(trials, f, indent=2)
    print('Best params saved to results/best_config.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--trials', type=int, default=20)
    p.add_argument('--quick', action='store_true')
    args = p.parse_args()
    run_search(args)
