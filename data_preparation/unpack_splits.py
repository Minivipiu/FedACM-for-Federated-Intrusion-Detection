#!/usr/bin/env python3
"""Inspect, unpack, and SHA-256-verify archived split indices.

Each file in ``artifacts/splits/<dataset>_splits.npz`` packs the exact
0/1/2 partition vector (0=sub-train, 1=validation, 2=test) for all 15 paired
seeds using 2 bits per source row (4 rows per byte). Every source dataset has
zero rows dropped, so entry ``i`` corresponds directly to 0-based source CSV
row ``i`` (identical across ``test``, ``validation``, and ``stage1`` profiles).

Examples
--------
Verify every archived split against ``artifacts/manifests/``::

    python data_preparation/unpack_splits.py --verify

Unpack ``partition.npy`` and explicit index arrays for one dataset and seed::

    python data_preparation/unpack_splits.py --dataset rtiot22 --seed 42 --output-dir /tmp/splits_out
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = REPO_ROOT / "artifacts" / "splits"
MANIFESTS_DIR = REPO_ROOT / "artifacts" / "manifests"
DATASETS = ("edgeiiot", "rtiot22", "xiiotid")


def unpack_partition(packed: np.ndarray, num_rows: int) -> np.ndarray:
    """Unpack 2-bit-packed partition codes (0=train, 1=val, 2=test) into uint8."""
    out = np.empty(len(packed) * 4, dtype=np.uint8)
    out[0::4] = packed & 0x03
    out[1::4] = (packed >> 2) & 0x03
    out[2::4] = (packed >> 4) & 0x03
    out[3::4] = (packed >> 6) & 0x03
    return out[:num_rows]


def npy_sha256(array: np.ndarray) -> str:
    """Compute the exact SHA-256 digest of ``np.save(..., allow_pickle=False)``."""
    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def load_split(dataset: str, seed: int) -> np.ndarray:
    archive_path = SPLITS_DIR / f"{dataset}_splits.npz"
    with np.load(archive_path, allow_pickle=False) as archive:
        num_rows = int(archive["num_rows"])
        key = f"seed_{seed}"
        if key not in archive:
            available = [int(k.removeprefix("seed_")) for k in archive.files if k.startswith("seed_")]
            raise KeyError(f"Seed {seed} not found in {archive_path}. Available: {sorted(available)}")
        return unpack_partition(archive[key], num_rows)


def verify_all() -> int:
    checked = 0
    for dataset in DATASETS:
        archive_path = SPLITS_DIR / f"{dataset}_splits.npz"
        with np.load(archive_path, allow_pickle=False) as archive:
            num_rows = int(archive["num_rows"])
            seeds = sorted(int(k.removeprefix("seed_")) for k in archive.files if k.startswith("seed_"))
            for seed in seeds:
                partition = unpack_partition(archive[f"seed_{seed}"], num_rows)
                digest = npy_sha256(partition)
                manifest_path = MANIFESTS_DIR / dataset / f"seed-{seed}" / "test" / "metadata.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                expected = manifest["numpy_sha256"]["partition.npy"]
                if digest != expected:
                    raise AssertionError(f"{dataset} seed {seed}: SHA-256 mismatch ({digest} != {expected})")
                counts = {
                    "train": int(np.count_nonzero(partition == 0)),
                    "validation": int(np.count_nonzero(partition == 1)),
                    "test": int(np.count_nonzero(partition == 2)),
                }
                if counts != manifest["split"]["rows"]:
                    raise AssertionError(f"{dataset} seed {seed}: row counts mismatch ({counts})")
                checked += 1
    print(f"Verified {checked} dataset-seed splits: all SHA-256 digests and split row counts match artifacts/manifests/.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify all archived splits against manifest SHA-256s.")
    parser.add_argument("--dataset", choices=DATASETS, help="Dataset to unpack.")
    parser.add_argument("--seed", type=int, help="Seed to unpack.")
    parser.add_argument("--output-dir", type=Path, help="Destination directory for unpacked partition.npy and index arrays.")
    args = parser.parse_args()

    if args.verify:
        return verify_all()
    if args.dataset is None or args.seed is None:
        parser.error("Provide --verify or both --dataset and --seed.")

    partition = load_split(args.dataset, args.seed)
    train_idx = np.flatnonzero(partition == 0)
    val_idx = np.flatnonzero(partition == 1)
    test_idx = np.flatnonzero(partition == 2)
    print(
        f"{args.dataset} seed {args.seed}: total={len(partition):,} "
        f"(sub-train={len(train_idx):,}, val={len(val_idx):,}, test={len(test_idx):,}) "
        f"partition.npy sha256={npy_sha256(partition)}"
    )
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        np.save(args.output_dir / "partition.npy", partition, allow_pickle=False)
        np.save(args.output_dir / "subtrain_indices.npy", train_idx, allow_pickle=False)
        np.save(args.output_dir / "validation_indices.npy", val_idx, allow_pickle=False)
        np.save(args.output_dir / "test_indices.npy", test_idx, allow_pickle=False)
        print(f"Wrote partition.npy and index arrays to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
