"""
Recurrent architectures for TEP fault classification.

Input shape : (batch, time, features) = (B, window_size, 52)
Output shape: (batch, n_classes) raw logits

We provide three interchangeable architectures so the project can compare
RNN variants on the same data — a standard ablation for an academic report.

  - LSTMClassifier   : stacked unidirectional LSTM + temporal attention
  - GRUClassifier    : stacked GRU (lighter, faster)
  - BiLSTMClassifier : bidirectional LSTM + attention (default)

All three share the same interface and pooling strategy, so training code can
treat them identically.
"""
from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Attention pooling over the time dimension
# ---------------------------------------------------------------------------
class TemporalAttention(nn.Module):
    """Additive attention that produces a single context vector per sequence.

    Given RNN outputs H of shape (B, T, D), we learn weights a of shape (B, T)
    that softmax to 1 along time, and return sum_t a_t * H_t of shape (B, D).
    Letting the model focus on the timesteps that matter for classification
    tends to outperform naive last-step or mean pooling on TEP.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, T, D)
        scores = self.attn(h).squeeze(-1)           # (B, T)
        weights = torch.softmax(scores, dim=1)      # (B, T)
        context = torch.bmm(weights.unsqueeze(1), h).squeeze(1)  # (B, D)
        return context


# ---------------------------------------------------------------------------
# Base class to reduce boilerplate across three very-similar architectures
# ---------------------------------------------------------------------------
class _RNNClassifier(nn.Module):
    def __init__(
        self,
        n_features: int,
        n_classes: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        rnn_cls: type,
        bidirectional: bool,
    ) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.hidden_size = hidden_size

        # Dropout is only effective between layers, so PyTorch ignores it when
        # num_layers == 1. Set to 0 in that case to silence the warning.
        rnn_dropout = dropout if num_layers > 1 else 0.0

        self.rnn = rnn_cls(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=rnn_dropout,
            bidirectional=bidirectional,
        )

        out_dim = hidden_size * (2 if bidirectional else 1)
        self.attention = TemporalAttention(out_dim)
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim // 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        out, _ = self.rnn(x)        # (B, T, D_out)
        ctx = self.attention(out)   # (B, D_out)
        return self.classifier(ctx)


# ---------------------------------------------------------------------------
# Three concrete variants
# ---------------------------------------------------------------------------
class LSTMClassifier(_RNNClassifier):
    def __init__(self, n_features: int = 52, n_classes: int = 21,
                 hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.3) -> None:
        super().__init__(n_features, n_classes, hidden_size, num_layers, dropout,
                         rnn_cls=nn.LSTM, bidirectional=False)


class GRUClassifier(_RNNClassifier):
    def __init__(self, n_features: int = 52, n_classes: int = 21,
                 hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.3) -> None:
        super().__init__(n_features, n_classes, hidden_size, num_layers, dropout,
                         rnn_cls=nn.GRU, bidirectional=False)


class BiLSTMClassifier(_RNNClassifier):
    def __init__(self, n_features: int = 52, n_classes: int = 21,
                 hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.3) -> None:
        super().__init__(n_features, n_classes, hidden_size, num_layers, dropout,
                         rnn_cls=nn.LSTM, bidirectional=True)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
ModelType = Literal["lstm", "gru", "bilstm"]

_REGISTRY = {
    "lstm":   LSTMClassifier,
    "gru":    GRUClassifier,
    "bilstm": BiLSTMClassifier,
}


def build_model(model_type: ModelType, **kwargs) -> nn.Module:
    """Build a model by name. Unknown keys raise a clear error."""
    if model_type not in _REGISTRY:
        raise ValueError(f"Unknown model type {model_type!r}. "
                         f"Choose from: {list(_REGISTRY)}")
    return _REGISTRY[model_type](**kwargs)


def count_parameters(model: nn.Module) -> int:
    """Return the number of *trainable* parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
