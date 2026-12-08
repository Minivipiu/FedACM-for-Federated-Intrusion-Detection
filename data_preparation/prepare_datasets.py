#!/usr/bin/env python3
"""Build shared, split-aware NumPy inputs from the published FedACM sources.

This script implements the exact grouped splitting and preprocessing pipeline
described in Section 4.2 of the manuscript and Section 1 of the Supplementary
Material:
  1. Verifies each source CSV against its published SHA-256 checksum
     (``artifacts/datasets/sources.json``).
  2. Drops schema-excluded identifiers, timestamps, raw payload strings, and
     auxiliary label columns.
  3. Hashes canonical predictor rows and stratifies whole duplicate groups into
     approximate 64% / 16% / 20% train / validation / test partitions with zero
     cross-split canonical groups.
  4. Fits median imputation (with missingness indicators), one-hot encoding
     (unknown categories -> all zeros), zero-variance filtering, and scaling
     (MinMaxScaler on Edge-IIoTset and RT-IoT2022; StandardScaler on X-IIoTID)
     strictly on the fitting subset of each profile (``validation``: 64%
     sub-train; ``test``: 80% sub-train + validation; ``stage1``: stage-1
     classes of the 80% training split).
  5. Writes immutable ``X.npy``, ``y.npy``, ``partition.npy``, ``source_row.npy``
     and ``metadata.json`` under ``datasets/prepared/<dataset>/seed-<seed>/<profile>/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import tomllib
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "datasets"
DEFAULT_SOURCES = REPO_ROOT / "artifacts" / "datasets" / "sources.json"
SPLIT_NAMES = ("train", "validation", "test")
SPLIT_FRACTIONS = np.array([0.64, 0.16, 0.20])
PROFILES = ("test", "validation", "stage1")
BATCH_ROWS = 100_000


@dataclass(frozen=True)
class Dataset:
    target: str
    categorical: tuple[str, ...]
    excluded: frozenset[str]
    standardize: bool = False


DATASETS = {
    "edgeiiot": Dataset(
        "Attack_type",
        ("http.request.method", "mqtt.conack.flags", "mqtt.protoname"),
        frozenset({
            "Attack_label", "frame.time", "ip.src_host", "ip.dst_host", "arp.dst.proto_ipv4",
            "arp.src.proto_ipv4", "icmp.checksum", "icmp.transmit_timestamp", "http.file_data",
            "http.request.uri.query", "http.referer", "http.request.full_uri", "http.request.version",
            "tcp.ack_raw", "tcp.checksum", "tcp.options", "tcp.payload", "udp.stream",
            "dns.qry.name", "mqtt.msg", "mqtt.topic", "mbtcp.trans_id",
        }),
    ),
    "rtiot22": Dataset("Attack_type", ("proto", "service"), frozenset({"", "Unnamed: 0"})),
    "xiiotid": Dataset(
        "class2", ("Protocol", "Service", "Conn_state"),
        frozenset({
            "Date", "Timestamp", "Scr_IP", "Des_IP", "class1", "class3",
            "anomaly_alert", "OSSEC_alert", "OSSEC_alert_level",
        }),
        standardize=True,
    ),
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def integer_list(values: np.ndarray) -> list[int]:
    return values.astype(np.int64).tolist()


def read_source(path: Path, dataset: Dataset) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    header = pd.read_csv(path, nrows=0).columns
    excluded = [name for name in header if name in dataset.excluded]
    selected = [name for name in header if name not in dataset.excluded]
    frame = pd.read_csv(
        path, usecols=selected, dtype={key: "string" for key in (*dataset.categorical, dataset.target)},
        low_memory=False,
    )
    target = frame.pop(dataset.target).str.strip()
    usable = target.notna() & target.ne("")
    source_rows = np.flatnonzero(usable.to_numpy(dtype=bool))
    frame = frame.loc[usable].reset_index(drop=True)
    names, y = np.unique(target.loc[usable].to_numpy(dtype=str), return_inverse=True)
    numeric = [col for col in frame.columns if col not in dataset.categorical]
    for col in numeric:
        values = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        values[~np.isfinite(values)] = np.nan
        values[values == 0] = 0.0
        frame[col] = values
    for col in dataset.categorical:
        frame[col] = frame[col].str.strip().fillna("").replace("", "__missing__").astype(object)

    details = {
        "source_rows": len(usable),
        "rows_without_target_removed": len(usable) - len(y),
        "classes": names.tolist(),
        "class_counts": dict(zip(names.tolist(), integer_list(np.bincount(y)), strict=True)),
        "schema_exclusions": excluded,
        "numeric_missing_or_nonfinite": {
            name: count for name in numeric if (count := int(frame[name].isna().sum()))
        },
        "categorical_columns": list(dataset.categorical),
    }
    return frame, y.astype(np.int64, copy=False), source_rows, details


def nearest_cut(cumulative: np.ndarray, target: float) -> int:
    index = min(int(np.searchsorted(cumulative, target)), len(cumulative) - 1)
    if index and target - cumulative[index - 1] <= cumulative[index] - target:
        return index
    return index + 1


def split_groups(hashes: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, dict]:
    # Stratify groups by their dominant class and place boundaries by row count.
    # Select a seeded allocation by class balance alone, before fitting features.
    distinct, groups, sizes = np.unique(hashes, return_inverse=True, return_counts=True)
    groups = groups.reshape(-1)
    num_classes = int(y.max()) + 1
    class_by_group = np.zeros((len(distinct), num_classes), dtype=np.int32)
    np.add.at(class_by_group, (groups, y), 1)
    dominant = class_by_group.argmax(axis=1)
    strata = [np.flatnonzero(dominant == label) for label in range(num_classes)]
    class_counts = np.bincount(y)
    target = SPLIT_FRACTIONS[:, None] * class_counts
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(8):
        partition = np.empty(len(distinct), dtype=np.uint8)
        for stratum in strata:
            if not len(stratum):
                continue
            order = rng.permutation(stratum)
            cumulative = np.cumsum(sizes[order])
            cut_train = nearest_cut(cumulative, cumulative[-1] * SPLIT_FRACTIONS[0])
            cut_val = nearest_cut(cumulative, cumulative[-1] * sum(SPLIT_FRACTIONS[:2]))
            if len(order) >= 3:
                cut_train = int(np.clip(cut_train, 1, len(order) - 2))
                cut_val = int(np.clip(cut_val, cut_train + 1, len(order) - 1))
            partition[order[:cut_train]] = 0
            partition[order[cut_train:cut_val]] = 1
            partition[order[cut_val:]] = 2
        by_class = np.array([class_by_group[partition == part].sum(axis=0) for part in range(3)])
        relative_error = np.abs(by_class - target) / class_counts
        score = (int(np.count_nonzero(by_class == 0)), float(relative_error.max()), float(relative_error.mean()))
        if best is None or score < best[0]:
            best = (score, partition, by_class)
    score, chosen, by_class = best
    if score[0]:
        raise ValueError(f"Seed {seed} could not place all classes in all splits while preserving duplicate groups")
    split = chosen[groups]
    split_membership = np.full(len(distinct), 3, dtype=np.uint8)
    np.minimum.at(split_membership, groups, split)
    if not np.array_equal(split_membership[groups], split):
        raise AssertionError("A duplicate group spans several partitions")
    return split, {
        "rule": "Hash of retained canonical predictors without label, stratified by dominant class",
        "target_fractions": dict(zip(SPLIT_NAMES, SPLIT_FRACTIONS.tolist(), strict=True)),
        "rows": dict(zip(SPLIT_NAMES, integer_list(by_class.sum(axis=1)), strict=True)),
        "class_counts": dict(zip(SPLIT_NAMES, by_class.tolist(), strict=True)),
        "exact_predictor_groups": len(distinct),
        "extra_rows_in_exact_groups": int(len(y) - len(distinct)),
        "groups_with_conflicting_labels": int(np.count_nonzero(np.count_nonzero(class_by_group, axis=1) > 1)),
        "largest_group": int(sizes.max()),
        "groups_crossing_partitions": 0,
    }


def initial_classes(name: str) -> tuple[int, ...]:
    app = REPO_ROOT / f"fedacm_{name}" / "pyproject.toml"
    config = tomllib.loads(app.read_text())["tool"]["flwr"]["app"]["config"]
    first_stage = config["class-stages"].split(";")[0]
    return tuple(int(item) for item in first_stage.split(","))


def fitted_transform(
    frame: pd.DataFrame, fit: np.ndarray, dataset: Dataset
) -> tuple[Pipeline, list[str], dict]:
    numeric = [name for name in frame.columns if name not in dataset.categorical]
    numeric_imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    categorical_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    columns = ColumnTransformer([
        ("numeric", numeric_imputer, numeric),
        ("categorical", categorical_encoder, list(dataset.categorical)),
    ], verbose_feature_names_out=False)
    subset = frame.iloc[fit]
    variance = VarianceThreshold(threshold=0.0)
    scaler = StandardScaler() if dataset.standardize else MinMaxScaler()
    fit_values = columns.fit_transform(subset)
    filtered = variance.fit_transform(fit_values)
    del fit_values
    kept = columns.get_feature_names_out()[variance.get_support()]
    scaler.fit(filtered)
    imputer = columns.named_transformers_["numeric"]
    encoder = columns.named_transformers_["categorical"]
    return Pipeline([("columns", columns), ("variance", variance), ("scale", scaler)]), kept.tolist(), {
        "numeric_imputation": "fit medians and indicators for columns with missing values in the fit subset",
        "numeric_medians": dict(zip(numeric, imputer.statistics_.tolist(), strict=True)),
        "numeric_missing_indicators": [numeric[int(i)] for i in imputer.indicator_.features_],
        "categorical_encoding": "one-hot fitted on fit rows, unknown categories use all-zero indicators",
        "categories": dict(zip(dataset.categorical, [cats.tolist() for cats in encoder.categories_], strict=True)),
        "variance_threshold": 0.0,
        "supervised_selection": None,
        "scaler": type(scaler).__name__,
        "scale": scaler.scale_.tolist(),
        "center_or_min": (scaler.mean_ if dataset.standardize else scaler.data_min_).tolist(),
        "features": kept.tolist(),
    }


def write_profile(
    dest: Path, frame: pd.DataFrame, y: np.ndarray, split: np.ndarray, row_ids: np.ndarray,
    dataset: Dataset, name: str, seed: int, profile: str, first_stage: tuple[int, ...], source_metadata: dict,
) -> None:
    if dest.exists():
        raise FileExistsError(f"Prepared artifact already exists: {dest}")
    train = split == 0 if profile == "validation" else split != 2
    fit = np.flatnonzero(train & np.isin(y, first_stage) if profile == "stage1" else train)
    if np.unique(y[fit]).size < 2:
        raise ValueError("The fit scope must contain at least two classes")
    transform, features, recipe = fitted_transform(frame, fit, dataset)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Publish only complete artifacts. The final path is immutable per run.
    with tempfile.TemporaryDirectory(prefix=".preparing-", dir=dest.parent) as tmp:
        temp = Path(tmp) / "artifact"
        temp.mkdir()
        mapped = np.lib.format.open_memmap(
            temp / "X.npy", mode="w+", dtype=np.float32, shape=(len(y), len(features)),
        )
        final_hashes = np.empty(len(y), dtype=np.uint64)
        for start in range(0, len(y), BATCH_ROWS):
            end = min(start + BATCH_ROWS, len(y))
            values = np.asarray(transform.transform(frame.iloc[start:end]), dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"{name} produced non-finite features in rows {start}–{end}")
            values[values == 0] = 0.0
            mapped[start:end] = values
            final_hashes[start:end] = pd.util.hash_pandas_object(pd.DataFrame(values), index=False).to_numpy()
        mapped.flush()
        del mapped

        np.save(temp / "y.npy", y, allow_pickle=False)
        np.save(temp / "partition.npy", split, allow_pickle=False)
        np.save(temp / "source_row.npy", row_ids, allow_pickle=False)
        test_or_val = split == (1 if profile == "validation" else 2)
        representation_overlap = int(np.count_nonzero(np.isin(final_hashes[test_or_val], np.unique(final_hashes[train]))))
        hashes = {path.name: sha256(path) for path in temp.glob("*.npy")}
        stats = {
            **source_metadata,
            "format_version": 1,
            "dataset": name,
            "seed": seed,
            "profile": profile,
            "fit_classes": list(first_stage) if profile == "stage1" else None,
            "fit_rows": len(fit),
            "fit_class_counts": integer_list(np.bincount(y[fit], minlength=int(y.max()) + 1)),
            "training_rows": int(train.sum()),
            "evaluation_rows": int(test_or_val.sum()),
            "evaluation_vectors_also_in_training_after_transform": representation_overlap,
            "preprocessing": recipe,
            "numpy_sha256": hashes,
        }
        write_json(temp / "metadata.json", stats)
        temp.rename(dest)
    print(f"{name} seed {seed} {profile}: {len(y):,} rows, {len(features)} features, {len(fit):,} fit rows -> {dest}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=["test", "validation"])
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT)
    parser.add_argument("--sources-file", type=Path, default=None)
    args = parser.parse_args()
    if any(seed < 0 for seed in args.seeds):
        parser.error("--seeds expects nonnegative integers")
    raw = args.data_dir.resolve() / "raw"
    prepared = args.data_dir.resolve() / "prepared"
    sources_path = args.sources_file
    if sources_path is None:
        sources_path = raw / "sources.json" if (raw / "sources.json").exists() else DEFAULT_SOURCES
    sources = json.loads(sources_path.read_text())
    for name in DATASETS if args.dataset == "all" else (args.dataset,):
        profiles = list(dict.fromkeys(args.profiles))
        seeds = list(dict.fromkeys(args.seeds))
        source = sources[name]
        first_stage = initial_classes(name)
        pending = {seed: [] for seed in seeds}
        for seed in seeds:
            for profile in profiles:
                path = prepared / name / f"seed-{seed}" / profile
                if not path.exists():
                    pending[seed].append(profile)
                    continue
                existing = json.loads((path / "metadata.json").read_text())
                fit_classes = list(first_stage) if profile == "stage1" else None
                if existing["source"]["sha256"] != source["sha256"] or existing["fit_classes"] != fit_classes:
                    raise ValueError(f"{path} was prepared from different data or with a different stage schedule")
        if not any(pending.values()):
            print(f"{name}: requested artifacts already exist", flush=True)
            continue
        data = DATASETS[name]
        source_path = raw / source["file"]
        if not source_path.exists():
            raise FileNotFoundError(
                f"Raw source CSV not found at {source_path}. Download the public dataset "
                f"from {source['release']} and place it at {source_path}."
            )
        if sha256(source_path) != source["sha256"]:
            raise ValueError(f"Source SHA-256 mismatch: {source_path}")
        frame, y, row_ids, details = read_source(source_path, data)
        print(f"{name}: profiled {len(y):,} rows and {frame.shape[1]} retained raw predictors", flush=True)
        raw_hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy()
        for seed, requested in pending.items():
            if not requested:
                continue
            split, report = split_groups(raw_hashes, y, seed)
            source_metadata = {
                "source": source, "input": details, "split": report,
                "versions": {package: version(package) for package in ("numpy", "pandas", "scikit-learn")},
            }
            for profile in requested:
                dest = prepared / name / f"seed-{seed}" / profile
                write_profile(dest, frame, y, split, row_ids, data, name, seed, profile, first_stage, source_metadata)


if __name__ == "__main__":
    main()
