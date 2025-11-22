"""visualize_attention.py

Load a checkpoint and produce attention heatmap for a single test example.
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from data import generate_synthetic, TimeSeriesDataset, train_val_test_split
from model import Seq2Seq


def plot_attention(attn, enc_len=48, save_path=None, show=True):
    # attn: (output_len, enc_len)
    plt.figure(figsize=(8, 4))
    plt.imshow(attn, aspect='auto', origin='lower')
    plt.xlabel('Encoder timesteps')
    plt.ylabel('Decoder timesteps (output)')
    plt.title('Attention weights')
    plt.colorbar()
    plt.tight_layout()
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
    if show:
        plt.show()
    plt.close()


def main(checkpoint_path='checkpoints/best.pt', example_idx=0):
    ckpt = torch.load(checkpoint_path, map_location='cpu')

    config = ckpt.get('config', {})
    input_len = int(config.get('input_len', 48))
    output_len = int(config.get('output_len', 10))
    hidden = int(config.get('hidden', 64))

    scaler_state = ckpt.get('scaler_state', None)
    scaler = None
    if scaler_state is not None:
        scaler = StandardScaler()
        scaler.mean_ = np.array(scaler_state.get('mean_', [0.0]))
        scaler.scale_ = np.array(scaler_state.get('scale_', [1.0]))

    df = generate_synthetic(6000)
    train_df, val_df, test_df = train_val_test_split(df)
    test_ds = TimeSeriesDataset(test_df, input_len=input_len, output_len=output_len, scaler=scaler)

    model = Seq2Seq(input_size=1, hidden_size=hidden, output_len=output_len)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    x, _ = test_ds[example_idx]
    with torch.no_grad():
        _, att = model(x.unsqueeze(0))
    att = att.squeeze(0).cpu().numpy()  # (out, enc_T)

    save_path = os.path.join('results', 'attention_examples', f'example_{example_idx}.png')
    plot_attention(att, enc_len=input_len, save_path=save_path, show=True)
    print(f'Attention heatmap saved to {save_path}')


if __name__ == '__main__':
    main()
