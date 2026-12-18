"""LSTMStreamflow - identical to the reference (Cell 8): same layers, sizes and parameter names,
so pretrained weights load with ``strict=True`` into the fine-tuning model."""
from __future__ import annotations

import torch.nn as nn


class LSTMStreamflow(nn.Module):
    """Your MTL architecture with the auxiliary (SWE) branch removed."""

    def __init__(self, input_size, hidden_size, num_layers, horizon, dropout=0.2):
        super().__init__()
        self.horizon = horizon
        self.lstm_shared = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                                   dropout=dropout if num_layers > 1 else 0.0)
        th = max(4, hidden_size // 2)
        self.lstm_stream = nn.LSTM(hidden_size, th, 1, batch_first=True)
        self.head_stream = nn.Linear(th, horizon)

    def forward(self, x):
        sh, _ = self.lstm_shared(x)
        ss, _ = self.lstm_stream(sh)
        return self.head_stream(ss[:, -1, :])


def count_params(model, trainable_only=False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
