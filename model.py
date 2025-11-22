"""model.py

Bahdanau attention + Seq2Seq model in PyTorch for time series forecasting.
"""

import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=1):
        super().__init__()
        self.rnn = nn.GRU(input_size, hidden_size, num_layers=num_layers, batch_first=True)

    def forward(self, x):
        # x: (B, T, C)
        outputs, h = self.rnn(x)  # outputs: (B, T, H)
        return outputs, h  # h: (num_layers, B, H)


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.W1 = nn.Linear(hidden_size, hidden_size)
        self.W2 = nn.Linear(hidden_size, hidden_size)
        self.V = nn.Linear(hidden_size, 1)

    def forward(self, enc_outputs, dec_hidden):
        # enc_outputs: (B, T, H), dec_hidden: (num_layers, B, H) -> use last layer
        dec_h = dec_hidden[-1].unsqueeze(1)  # (B, 1, H)
        score = torch.tanh(self.W1(enc_outputs) + self.W2(dec_h))  # (B, T, H)
        score = self.V(score).squeeze(-1)  # (B, T)
        weights = torch.softmax(score, dim=1)  # (B, T)
        context = torch.bmm(weights.unsqueeze(1), enc_outputs).squeeze(1)  # (B, H)
        return context, weights


class Decoder(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, output_len=10, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.rnn_cell = nn.GRUCell(input_size + hidden_size, hidden_size)
        self.fc = nn.Linear(hidden_size, 1)
        self.output_len = output_len
        self.attn = BahdanauAttention(hidden_size)

    def forward(self, enc_outputs, enc_hidden, teacher_forcing=None, tgt=None):
        batch_size = enc_outputs.size(0)
        device = enc_outputs.device
        hidden = enc_hidden[-1]  # (B, H)
        inputs = torch.zeros(batch_size, 1, device=device)  # start token = 0
        outputs = []
        attn_weights = []

        for t in range(self.output_len):
            context, weights = self.attn(enc_outputs, hidden.unsqueeze(0))
            rnn_input = torch.cat([inputs.squeeze(-1), context], dim=1)  # (B, 1+H)
            hidden = self.rnn_cell(rnn_input, hidden)
            out = self.fc(hidden)
            outputs.append(out.squeeze(-1))
            attn_weights.append(weights)

            if teacher_forcing is not None and teacher_forcing and (t < (tgt.shape[1] if tgt is not None else 0)):
                inputs = tgt[:, t].unsqueeze(-1)
            else:
                inputs = out.unsqueeze(-1)

        outputs = torch.stack(outputs, dim=1)       # (B, output_len)
        attn_weights = torch.stack(attn_weights, dim=1)  # (B, output_len, enc_T)
        return outputs, attn_weights


class Seq2Seq(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, output_len=10):
        super().__init__()
        self.enc = Encoder(input_size=input_size, hidden_size=hidden_size)
        self.dec = Decoder(input_size=input_size, hidden_size=hidden_size, output_len=output_len)

    def forward(self, x, tgt=None, teacher_forcing=False):
        enc_outs, h = self.enc(x)
        outputs, attn = self.dec(enc_outs, h, teacher_forcing=teacher_forcing, tgt=tgt)
        return outputs, attn
