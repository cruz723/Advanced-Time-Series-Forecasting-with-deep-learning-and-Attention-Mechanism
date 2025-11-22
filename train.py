"""train.py

Train the Seq2Seq model on synthetic data. Saves checkpoints to ./checkpoints.
"""

import os
import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn as nn

from data import generate_synthetic, TimeSeriesDataset, train_val_test_split
from model import Seq2Seq


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--input_len', type=int, default=48)
    p.add_argument('--output_len', type=int, default=10)
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--quick', action='store_true', help='quick run with small data')
    return p.parse_args()


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(args):
    set_seed(42)
    os.makedirs('checkpoints', exist_ok=True)

    # Use smaller dataset for quick runs
    df = generate_synthetic(6000 if not args.quick else 1000)
    train_df, val_df, _ = train_val_test_split(df)

    train_ds = TimeSeriesDataset(train_df, input_len=args.input_len, output_len=args.output_len)
    val_ds = TimeSeriesDataset(val_df, input_len=args.input_len, output_len=args.output_len, scaler=train_ds.scaler)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Seq2Seq(input_size=1, hidden_size=args.hidden, output_len=args.output_len).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()
    best_val = float('inf')

    # Save config into checkpoint
    config = {
        'epochs': args.epochs,
        'batch': args.batch,
        'input_len': args.input_len,
        'output_len': args.output_len,
        'hidden': args.hidden,
        'lr': args.lr,
        'quick': args.quick,
    }

    for ep in range(args.epochs):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x = x.to(device)  # (B, T, 1)
            y = y.to(device)  # (B, out)
            opt.zero_grad()
            pred, _ = model(x, tgt=y, teacher_forcing=True)
            loss = loss_fn(pred, y)
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)
        train_loss = running / len(train_loader.dataset)

        # Validation
        model.eval()
        running = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                pred, _ = model(x, tgt=None, teacher_forcing=False)
                running += loss_fn(pred, y).item() * x.size(0)
        val_loss = running / len(val_loader.dataset)
        print(f'Epoch {ep+1}/{args.epochs}  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}')

        # Save best checkpoint (with config + clean scaler state)
        if val_loss < best_val:
            best_val = val_loss
            scaler_state = {
                'mean_': train_ds.scaler.mean_.tolist(),
                'scale_': train_ds.scaler.scale_.tolist(),
            }
            torch.save(
                {
                    'model_state': model.state_dict(),
                    'scaler_state': scaler_state,
                    'config': config,
                },
                'checkpoints/best.pt',
            )
    print('Training finished. Best val loss:', best_val)


if __name__ == '__main__':
    args = parse_args()
    train(args)
