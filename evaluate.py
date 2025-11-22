"""evaluate.py

Evaluate saved checkpoint on test set and compare with SARIMAX baseline.
Saves a metrics table to results/metrics_table.csv.
"""

import os
import math
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

from data import generate_synthetic, TimeSeriesDataset, train_val_test_split
from model import Seq2Seq


def mape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (np.where(y_true == 0, 1e-8, y_true)))) * 100


def load_checkpoint(path='checkpoints/best.pt'):
    d = torch.load(path, map_location='cpu')
    return d


def build_scaler_from_state(scaler_state):
    scaler = StandardScaler()
    scaler.mean_ = np.array(scaler_state.get('mean_', [0.0]))
    scaler.scale_ = np.array(scaler_state.get('scale_', [1.0]))
    return scaler


def evaluate(checkpoint_path='checkpoints/best.pt', save_csv=True):
    os.makedirs('results', exist_ok=True)

    # 1. Load checkpoint
    ckpt = load_checkpoint(checkpoint_path)

    config = ckpt.get('config', {})  # may be empty for older checkpoints
    input_len = int(config.get('input_len', 48))
    output_len = int(config.get('output_len', 10))
    hidden = int(config.get('hidden', 64))

    # 2. Build scaler
    scaler_state = ckpt.get('scaler_state', None)
    if scaler_state is None and 'scaler' in ckpt:
        scaler_state = {
            'mean_': ckpt['scaler'].get('mean_', [0.0]),
            'scale_': ckpt['scaler'].get('scale_', [1.0]),
        }
    scaler = build_scaler_from_state(scaler_state) if scaler_state is not None else StandardScaler()

    # 3. Rebuild data and dataset
    df = generate_synthetic(6000)
    train_df, val_df, test_df = train_val_test_split(df)
    test_ds = TimeSeriesDataset(test_df, input_len=input_len, output_len=output_len, scaler=scaler)

    # 4. Load model with correct hyperparameters
    device = torch.device('cpu')
    model = Seq2Seq(input_size=1, hidden_size=hidden, output_len=output_len)
    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()

    preds = []
    truths = []
    with torch.no_grad():
        for i in range(len(test_ds)):
            x, y = test_ds[i]
            x = x.unsqueeze(0).to(device)
            pred, _ = model(x)
            pred = pred.squeeze(0).cpu().numpy()
            # inverse scale
            pred_inv = scaler.inverse_transform(pred.reshape(-1, 1)).flatten()
            y_inv = scaler.inverse_transform(y.numpy().reshape(-1, 1)).flatten()
            preds.append(pred_inv)
            truths.append(y_inv)
    preds = np.array(preds)
    truths = np.array(truths)

    # 5. Compute metrics for multiple horizons for Attention model
    horizons = [1, 5, output_len]  # e.g. 1,5,10 if output_len=10
    metrics_rows = []

    for h in horizons:
        idx = h - 1 if h <= output_len else output_len - 1
        ytrue = truths[:, idx]
        ypred = preds[:, idx]
        rmse = math.sqrt(mean_squared_error(ytrue, ypred))
        mae = mean_absolute_error(ytrue, ypred)
        mape_v = mape(ytrue, ypred)
        print(f'Attention Horizon {h}: RMSE={rmse:.4f}, MAE={mae:.4f}, MAPE={mape_v:.2f}%')
        metrics_rows.append(
            {
                'model': 'Attention',
                'horizon': h,
                'rmse': rmse,
                'mae': mae,
                'mape': mape_v,
            }
        )

    # 6. SARIMAX baseline (fit on train + val, forecast rolling)
    print('\nFitting SARIMAX baseline (this may take a short time)...')
    tv_df = pd.concat([train_df, val_df])

    try:
        base_mod = sm.tsa.SARIMAX(
            tv_df['y'],
            order=(1, 0, 0),
            seasonal_order=(1, 0, 0, 24),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        base_res = base_mod.fit(disp=False)

        sarima_preds = []
        for i in range(len(test_df) - input_len - output_len + 1):
            hist = tv_df['y'].values.tolist() + test_df['y'].values[:i].tolist()
            mod = sm.tsa.SARIMAX(
                hist,
                order=(1, 0, 0),
                seasonal_order=(1, 0, 0, 24),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res2 = mod.filter(base_res.params)
            f = res2.forecast(steps=output_len)
            sarima_preds.append(f.values)

        sarima_preds = np.array(sarima_preds)
        sar_true = truths[: len(sarima_preds)]
        sar_pred = sarima_preds

        for h in horizons:
            idx = h - 1 if h <= output_len else output_len - 1
            ytrue = sar_true[:, idx]
            ypred = sar_pred[:, idx]
            rmse = math.sqrt(mean_squared_error(ytrue, ypred))
            mae = mean_absolute_error(ytrue, ypred)
            mape_v = mape(ytrue, ypred)
            print(f'SARIMAX Horizon {h}: RMSE={rmse:.4f}, MAE={mae:.4f}, MAPE={mape_v:.2f}%')
            metrics_rows.append(
                {
                    'model': 'SARIMAX',
                    'horizon': h,
                    'rmse': rmse,
                    'mae': mae,
                    'mape': mape_v,
                }
            )
    except Exception as e:
        print('SARIMAX baseline failed:', e)

    # 7. Save metrics table
    if save_csv and len(metrics_rows) > 0:
        df_metrics = pd.DataFrame(metrics_rows)
        df_metrics.sort_values(by=['model', 'horizon'], inplace=True)
        csv_path = os.path.join('results', 'metrics_table.csv')
        df_metrics.to_csv(csv_path, index=False)
        print(f'\nSaved metrics table to {csv_path}')


if __name__ == '__main__':
    evaluate()
