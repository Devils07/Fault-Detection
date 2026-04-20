"""Tests for model architectures.

Run:   pytest tests/test_models.py -v
"""
import pytest
import torch

from src.models import (
    BiLSTMClassifier,
    GRUClassifier,
    LSTMClassifier,
    build_model,
    count_parameters,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
BATCH = 4
WINDOW = 50        # smaller than default 100 to keep tests fast
FEATURES = 52
CLASSES = 21


@pytest.fixture
def dummy_batch():
    torch.manual_seed(0)
    return torch.randn(BATCH, WINDOW, FEATURES)


# ---------------------------------------------------------------------------
# Output shape & type
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model_cls", [LSTMClassifier, GRUClassifier, BiLSTMClassifier])
def test_forward_shape(model_cls, dummy_batch):
    model = model_cls(n_features=FEATURES, n_classes=CLASSES, hidden_size=32, num_layers=1)
    out = model(dummy_batch)
    assert out.shape == (BATCH, CLASSES)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all(), "model produced NaN/inf"


# ---------------------------------------------------------------------------
# Gradient flow (catches accidental detach() or missing requires_grad)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model_type", ["lstm", "gru", "bilstm"])
def test_gradient_flow(model_type, dummy_batch):
    model = build_model(model_type, n_features=FEATURES, n_classes=CLASSES,
                        hidden_size=32, num_layers=1)
    targets = torch.randint(0, CLASSES, (BATCH,))
    loss = torch.nn.functional.cross_entropy(model(dummy_batch), targets)
    loss.backward()

    params_with_grad = [p for p in model.parameters() if p.grad is not None]
    assert len(params_with_grad) > 0, "no params received gradients"
    # At least one gradient should be non-zero
    assert any(p.grad.abs().sum() > 0 for p in params_with_grad)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def test_build_model_unknown():
    with pytest.raises(ValueError, match="Unknown model type"):
        build_model("transformer")


def test_bidirectional_has_more_params():
    """BiLSTM should have ~2x the RNN-layer params of plain LSTM."""
    lstm   = LSTMClassifier(hidden_size=32, num_layers=1)
    bilstm = BiLSTMClassifier(hidden_size=32, num_layers=1)
    assert count_parameters(bilstm) > count_parameters(lstm)
