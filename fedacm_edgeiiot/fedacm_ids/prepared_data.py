"""Read the immutable arrays and split prepared outside the simulator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_prepared(
    path: Path, *, dataset: str, seed: int, test_fraction: float, validation_fraction: float, evaluation_split: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]:
    metadata = json.loads((path / "metadata.json").read_text())
    if metadata["format_version"] != 1 or metadata["dataset"] != dataset or metadata["seed"] != seed:
        raise ValueError(f"{path} does not match the prepared format, dataset {dataset} or seed {seed}")
    profile = metadata["profile"]
    if profile not in {"test", "validation", "stage1"}:
        raise ValueError(f"Unknown prepared profile {profile!r} in {path}")
    validation = profile == "validation"
    if (
        test_fraction != 0.2 or validation_fraction != (0.16 if validation else 0.0)
        or evaluation_split != ("validation" if validation else "test")
    ):
        raise ValueError(f"{path} requires the evaluation configuration for profile {profile!r}")
    X = np.load(path / "X.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(path / "y.npy", mmap_mode="r", allow_pickle=False)
    partition = np.load(path / "partition.npy", mmap_mode="r", allow_pickle=False)
    if X.dtype != np.float32 or y.dtype != np.int64 or partition.dtype != np.uint8:
        raise ValueError(f"Unexpected array dtype in {path}")
    if X.ndim != 2 or y.shape != (len(X),) or partition.shape != (len(X),) or np.any(partition > 2):
        raise ValueError(f"Inconsistent prepared arrays in {path}")
    train_idx = np.flatnonzero(partition == 0 if validation else partition != 2)
    val_idx = np.flatnonzero(partition == 1) if validation else np.empty(0, dtype=np.int64)
    test_idx = np.flatnonzero(partition == 2)
    return X, y, train_idx, val_idx, test_idx, tuple(metadata["fit_classes"] or ())
