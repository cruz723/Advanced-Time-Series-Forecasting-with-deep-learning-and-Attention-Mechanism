"""data.py

Utilities to create synthetic seasonal + trend time series and to prepare PyTorch datasets.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset


def generate_synthetic(n=6000, freq=1.0, seed=42):
    """Generate a simple synthetic time series with trend + seasonality + noise."""
    np.random.seed(seed)
    t = np.arange(n)
    trend = 0.001 * t
    seasonal = 2.0 * np.sin(2 * np.pi * t / 24)  # daily-like seasonality
    noise = 0.5 * np.random.randn(n)
    series = 10 + trend + seasonal + noise
    return pd.DataFrame({'y': series})


def load_csv_series(path, value_col='y'):
    """Simple CSV loader for univariate time series.

    Expects a column `value_col` (default 'y').
    Returns a DataFrame with a single column 'y'.
    """
    df = pd.read_csv(path)
    if value_col not in df.columns:
        raise ValueError(f"Column '{value_col}' not found in CSV.")
    return pd.DataFrame({'y': df[value_col].values})


class TimeSeriesDataset(Dataset):
    """Sliding-window dataset for univariate time series."""

    def __init__(self, series, input_len=48, output_len=10, scaler=None):
        self.input_len = input_len
        self.output_len = output_len

        if isinstance(series, (pd.Series, pd.DataFrame)):
            self.series = series['y'].values.flatten()
        else:
            self.series = np.asarray(series).flatten()

        if scaler is None:
            self.scaler = StandardScaler()
            self.scaler.fit(self.series.reshape(-1, 1))
        else:
            self.scaler = scaler

        scaled = self.scaler.transform(self.series.reshape(-1, 1)).flatten()
        self.data = scaled

    def __len__(self):
        return len(self.data) - self.input_len - self.output_len + 1

    def __getitem__(self, idx):
        x = self.data[idx: idx + self.input_len]
        y = self.data[idx + self.input_len: idx + self.input_len + self.output_len]
        return (
            torch.tensor(x, dtype=torch.float32).unsqueeze(-1),
            torch.tensor(y, dtype=torch.float32),
        )


def train_val_test_split(df, train_frac=0.7, val_frac=0.15):
    n = len(df)
    ntrain = int(n * train_frac)
    nval = int(n * (train_frac + val_frac))
    return df.iloc[:ntrain].copy(), df.iloc[ntrain:nval].copy(), df.iloc[nval:].copy()


if __name__ == '__main__':
    df = generate_synthetic(6000)
    df.to_csv('synthetic_series.csv', index=False)
    print('Saved synthetic_series.csv')
