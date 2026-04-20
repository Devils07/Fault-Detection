"""
PyTorch Dataset for the Tennessee Eastman Process.

Samples are sliding windows of length `window_size` over each simulation run.
Each window is labeled with the faultNumber of its parent run.

In the original dataset:
  - Fault-free Training: 500 runs x 500 timesteps
  - Fault-free Testing:  500 runs x 960 timesteps
  - Faulty Training:     500 runs x 500 timesteps per fault x 20 faults
  - Faulty Testing:      500 runs x 960 timesteps per fault x 20 faults
  - In *faulty* runs, the fault is introduced after a burn-in period (sample 20 for
    training, sample 160 for testing). We discard pre-fault samples from faulty runs
    so every window in a faulty run actually reflects fault conditions.

This produces a classic multi-class classification setup: given a window, predict
one of 21 classes (0 = normal, 1..20 = fault type).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from torch.utils.data import Dataset


# Fault-onset offsets (in timesteps) as defined by the TEP simulation
FAULT_ONSET_TRAIN = 20
FAULT_ONSET_TEST = 160


def _get_scaler(kind: str):
    return {
        "standard": StandardScaler,
        "minmax":   MinMaxScaler,
        "robust":   RobustScaler,
    }[kind]()


@dataclass
class WindowIndex:
    """Pointer into the flat array: which run, where it starts, and its label."""
    run_start: int   # inclusive row index
    window_start: int  # offset within the run
    label: int


class TEPWindowDataset(Dataset):
    """Sliding-window dataset for TEP sensor data.

    Parameters
    ----------
    parquet_paths : list of Path
        Parquet files to load (fault-free and/or faulty).
    window_size : int
        Number of consecutive timesteps per sample.
    stride : int
        Step between window starts within a run.
    split : {'train', 'test'}
        Controls the fault-onset offset applied to faulty runs.
    scaler : fitted scaler or None
        If None, a new scaler is fit on the loaded data. Pass the scaler from
        the training set when creating the validation/test set.
    included_faults : list of int or None
        If given, only these fault numbers (plus 0) are kept.
    max_samples_per_class : int or None
        Subsample windows per class for faster experimentation.
    seed : int
        Seed for subsampling.
    """

    def __init__(
        self,
        parquet_paths: List[Path],
        window_size: int = 100,
        stride: int = 20,
        split: str = "train",
        scaler=None,
        scaler_kind: str = "standard",
        included_faults: Optional[List[int]] = None,
        max_samples_per_class: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        assert split in {"train", "test"}
        self.window_size = window_size
        self.stride = stride
        self.split = split

        # --- Load and concatenate parquet files -------------------------------
        frames = [pd.read_parquet(p) for p in parquet_paths]
        df = pd.concat(frames, ignore_index=True)

        if included_faults is not None:
            keep = set(included_faults) | {0}
            df = df[df["faultNumber"].isin(keep)].reset_index(drop=True)

        # --- Identify sensor columns and scale --------------------------------
        self.sensor_cols = [c for c in df.columns if c.startswith(("xmeas_", "xmv_"))]
        assert len(self.sensor_cols) == 52, f"Expected 52 sensors, got {len(self.sensor_cols)}"

        sensor_data = df[self.sensor_cols].values.astype(np.float32)
        if scaler is None:
            scaler = _get_scaler(scaler_kind)
            sensor_data = scaler.fit_transform(sensor_data).astype(np.float32)
        else:
            sensor_data = scaler.transform(sensor_data).astype(np.float32)
        self.scaler = scaler

        # Sort by (faultNumber, simulationRun, sample) so each run is contiguous
        df["_orig_idx"] = np.arange(len(df))
        df_sorted = df.sort_values(["faultNumber", "simulationRun", "sample"])
        order = df_sorted["_orig_idx"].values
        self.data = sensor_data[order]
        df_sorted = df_sorted.reset_index(drop=True)

        # --- Build window index ----------------------------------------------
        self._build_windows(df_sorted, max_samples_per_class, seed)

        # Map fault numbers to contiguous class IDs (0..n_classes-1)
        # Always keep 0 as class 0 ("normal") if present.
        fault_numbers = sorted(df_sorted["faultNumber"].unique().tolist())
        self.fault_to_class = {f: i for i, f in enumerate(fault_numbers)}
        self.class_to_fault = {i: f for f, i in self.fault_to_class.items()}
        self.n_classes = len(fault_numbers)

    # ------------------------------------------------------------------
    def _build_windows(
        self,
        df_sorted: pd.DataFrame,
        max_samples_per_class: Optional[int],
        seed: int,
    ) -> None:
        """Enumerate valid windows across all runs and subsample if requested."""
        rng = np.random.default_rng(seed)
        windows: List[WindowIndex] = []

        # Group by (faultNumber, simulationRun) == one simulation run
        grouped = df_sorted.groupby(["faultNumber", "simulationRun"], sort=False)
        for (fault, _run), g in grouped:
            run_len = len(g)
            run_start = g.index[0]

            # For faulty runs, skip the pre-fault burn-in period
            if fault == 0:
                first_offset = 0
            else:
                first_offset = FAULT_ONSET_TRAIN if self.split == "train" else FAULT_ONSET_TEST

            if run_len - first_offset < self.window_size:
                continue

            max_start = run_len - self.window_size
            for start in range(first_offset, max_start + 1, self.stride):
                windows.append(WindowIndex(run_start=run_start,
                                           window_start=start,
                                           label=int(fault)))

        # Subsample per class if requested (balances training & speeds things up)
        if max_samples_per_class is not None:
            by_class: dict[int, list[int]] = {}
            for i, w in enumerate(windows):
                by_class.setdefault(w.label, []).append(i)
            selected: list[int] = []
            for _label, idxs in by_class.items():
                if len(idxs) > max_samples_per_class:
                    idxs = rng.choice(idxs, size=max_samples_per_class, replace=False).tolist()
                selected.extend(idxs)
            selected.sort()
            windows = [windows[i] for i in selected]

        self.windows = windows

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        w = self.windows[idx]
        start = w.run_start + w.window_start
        end = start + self.window_size
        x = self.data[start:end]                                # (T, F)
        y = self.fault_to_class[w.label]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)

    # ------------------------------------------------------------------
    def class_distribution(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for w in self.windows:
            counts[w.label] = counts.get(w.label, 0) + 1
        return dict(sorted(counts.items()))
