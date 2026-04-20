"""Tests for the TEP dataset class using synthetic parquet files.

These tests don't require the real TEP data — they build tiny parquet files
that mimic the TEP schema, so the test suite runs in milliseconds on any machine.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import TEPWindowDataset


# ---------------------------------------------------------------------------
# Synthetic data builder
# ---------------------------------------------------------------------------
def make_synthetic_parquet(path: Path, fault_numbers, n_runs=3, run_length=200, seed=0):
    """Create a parquet file shaped exactly like the real TEP data."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in fault_numbers:
        for run in range(1, n_runs + 1):
            for t in range(1, run_length + 1):
                row = {
                    "faultNumber": f,
                    "simulationRun": run,
                    "sample": t,
                    **{f"xmeas_{i+1}": rng.normal() for i in range(41)},
                    **{f"xmv_{i+1}":   rng.normal() for i in range(11)},
                }
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)
    return path


@pytest.fixture
def synthetic_data(tmp_path):
    ff = tmp_path / "fault_free.parquet"
    fa = tmp_path / "faulty.parquet"
    make_synthetic_parquet(ff, fault_numbers=[0], n_runs=3, run_length=200)
    make_synthetic_parquet(fa, fault_numbers=[1, 2, 4], n_runs=3, run_length=200, seed=1)
    return ff, fa


# ---------------------------------------------------------------------------
# Shape & label sanity checks
# ---------------------------------------------------------------------------
def test_output_shape(synthetic_data):
    ff, fa = synthetic_data
    ds = TEPWindowDataset([ff, fa], window_size=50, stride=20, split="train")
    x, y = ds[0]
    assert x.shape == (50, 52)
    assert x.dtype.is_floating_point
    assert 0 <= y.item() < ds.n_classes


def test_class_count(synthetic_data):
    ff, fa = synthetic_data
    ds = TEPWindowDataset([ff, fa], window_size=50, stride=20, split="train")
    # 0 (normal) + 1, 2, 4 = 4 classes
    assert ds.n_classes == 4
    assert set(ds.fault_to_class.keys()) == {0, 1, 2, 4}


def test_fault_onset_respected(synthetic_data):
    """Windows from faulty runs must start after the fault-onset offset."""
    _, fa = synthetic_data
    ds = TEPWindowDataset([fa], window_size=50, stride=10, split="train")
    for w in ds.windows:
        if w.label != 0:
            assert w.window_start >= 20, "faulty window starts before fault onset"


def test_scaler_reuse(synthetic_data):
    """Test-set scaler must be the same object as training-set scaler."""
    ff, fa = synthetic_data
    train = TEPWindowDataset([ff, fa], window_size=50, stride=20, split="train")
    test  = TEPWindowDataset([ff, fa], window_size=50, stride=20, split="test",
                             scaler=train.scaler)
    assert test.scaler is train.scaler


def test_included_faults_filter(synthetic_data):
    ff, fa = synthetic_data
    ds = TEPWindowDataset([ff, fa], window_size=50, stride=20, split="train",
                          included_faults=[1])
    # Only normal (0) + fault 1
    assert set(ds.fault_to_class.keys()) == {0, 1}


def test_max_samples_per_class(synthetic_data):
    ff, fa = synthetic_data
    cap = 5
    ds = TEPWindowDataset([ff, fa], window_size=50, stride=10, split="train",
                          max_samples_per_class=cap)
    for label, count in ds.class_distribution().items():
        assert count <= cap, f"class {label} has {count} > {cap}"
