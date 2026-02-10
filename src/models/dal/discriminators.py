from __future__ import annotations

import torch
import torch.nn as nn


class MLPDiscriminator(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_labels: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
