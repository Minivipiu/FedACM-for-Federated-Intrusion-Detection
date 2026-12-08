from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from fedacm_ids.config import as_bool
from fedacm_ids.prepared_data import load_prepared
try:
    from fedacm_ids._fast_cpu import get_native_lib as _get_native_lib
except Exception:
    def _get_native_lib():
        return None

# Native fused CPU kernels use 256-row scratch chunks and >=4-row AVX-512 GEMM
# dispatch; outside [4, 256] (e.g., batch_size > 256), fall back cleanly to PyTorch.
_NATIVE_MIN_BATCH_SIZE = 4
_NATIVE_MAX_BATCH_SIZE = 256


TARGET_COLUMN = "Attack"

LABEL_NAMES: Dict[int, str] = {
    0: "Backdoor",
    1: "DDoS_HTTP",
    2: "DDoS_ICMP",
    3: "DDoS_TCP",
    4: "DDoS_UDP",
    5: "Fingerprinting",
    6: "MITM",
    7: "Normal",
    8: "Password",
    9: "Port_Scanning",
    10: "Ransomware",
    11: "SQL_injection",
    12: "Uploading",
    13: "Vulnerability_scanner",
    14: "XSS",
}

DEFAULT_CLASS_STAGES: Tuple[Tuple[int, ...], ...] = (
    (7, 1, 2, 3, 4),
    (5, 9, 13),
    (0, 8, 10),
    (11, 12, 14),
    (6,),
)


@dataclass
class DatasetBundle:
    X: np.ndarray
    y: np.ndarray
    class_ids: Tuple[int, ...]
    num_features: int
    num_outputs: int
    train_indices_by_class: Dict[int, np.ndarray]
    test_indices_by_class: Dict[int, np.ndarray]
    # Validation subset carved out of the training partition. Empty unless
    # ``validation-fraction`` is set, i.e. unless a tuning run is in progress.
    val_indices_by_class: Dict[int, np.ndarray] = field(default_factory=dict)
    # The map every evaluation path reads. It is ``test_indices_by_class`` for a
    # normal run and ``val_indices_by_class`` for a hyperparameter-search run, so
    # that the held-out test partition is never touched during model selection.
    eval_indices_by_class: Dict[int, np.ndarray] = field(default_factory=dict)
    fit_classes: tuple[int, ...] = ()
    partition_plans: dict[tuple[int, int, float, int], tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)


dataset_cache: dict[tuple[str, float, float, str, int], DatasetBundle] = {}
partition_cache: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = {}
_partition_epoch: tuple | None = None
num_classes: int | None = None
num_features: int | None = None
class_ids_global: Tuple[int, ...] | None = None


def resolve_device(config: dict) -> torch.device:
    """Use the CUDA device visible to this process or its assigned Ray worker."""
    requested = str(config.get("device", "auto")).lower()
    if requested == "cpu":
        return torch.device("cpu")
    if requested not in {"auto", "cuda"}:
        raise ValueError(f"Unknown device {requested!r}. Expected auto, cpu or cuda.")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if requested == "cuda":
        raise RuntimeError("CUDA requested but unavailable. For Flower clients, reserve GPU resources in Ray.")
    return torch.device("cpu")


def set_random_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _as_int(config: dict, key: str, default: int) -> int:
    return int(config.get(key, default))


def _as_float(config: dict, key: str, default: float) -> float:
    return float(config.get(key, default))


def _load_arrays(dataset_path: str) -> tuple[np.ndarray, np.ndarray]:
    path = Path(dataset_path)
    x_cache = path.with_name(f"{path.stem}_X.npy")
    y_cache = path.with_name(f"{path.stem}_y.npy")

    if x_cache.exists() and y_cache.exists():
        # Workers share file-backed pages. Any NaN cleanup is private to the worker.
        X = np.load(x_cache, mmap_mode="c").astype(np.float32, copy=False)
        y = np.load(y_cache, mmap_mode="r").astype(np.int64, copy=False)
        return np.nan_to_num(X, copy=False), y

    import pandas as pd

    df = pd.read_csv(path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Dataset must contain target column '{TARGET_COLUMN}'")

    X = df.drop(columns=[TARGET_COLUMN]).to_numpy(dtype=np.float32)
    y = df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    return np.nan_to_num(X), y


def load_and_preprocess_dataset(
    dataset_path: str,
    test_fraction: float = 0.2,
    seed: int = 42,
    validation_fraction: float = 0.0,
    evaluation_split: str = "test",
) -> tuple[DatasetBundle, int, int]:
    """Load EdgeIIoT arrays and create a reusable global train/test split."""
    global class_ids_global, num_classes, num_features

    key = (
        dataset_path,
        float(test_fraction),
        float(validation_fraction),
        str(evaluation_split),
        int(seed),
    )
    if key in dataset_cache:
        bundle = dataset_cache[key]
        num_features, num_classes, class_ids_global = bundle.num_features, bundle.num_outputs, bundle.class_ids
        return bundle, bundle.num_outputs, bundle.num_features

    if not dataset_path:
        raise ValueError("Set dataset-path to a prepared dataset directory or use the suite launcher")
    path = Path(dataset_path)
    split = str(evaluation_split).strip().lower()
    fit_classes = ()
    if path.is_dir():
        X, y, train_idx, val_idx, test_idx, fit_classes = load_prepared(
            path, dataset="edgeiiot", seed=seed, test_fraction=test_fraction,
            validation_fraction=validation_fraction,
            evaluation_split=split,
        )
    else:
        # Legacy numeric input is retained for reproducing historical runs.
        from sklearn.model_selection import train_test_split

        X, y = _load_arrays(dataset_path)
        indices = np.arange(len(y))
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_fraction,
            random_state=seed,
            stratify=y,
        )

        val_idx = np.array([], dtype=train_idx.dtype)
        if validation_fraction > 0.0:
            remaining = 1.0 - float(test_fraction)
            if remaining <= 0.0:
                raise ValueError("test-fraction must leave room for a training partition")
            relative = float(validation_fraction) / remaining
            if not 0.0 < relative < 1.0:
                raise ValueError(
                    f"validation-fraction={validation_fraction} is not a valid share of the "
                    f"{remaining:.2f} training partition"
                )
            train_idx, val_idx = train_test_split(
                train_idx,
                test_size=relative,
                random_state=seed,
                stratify=y[train_idx],
            )

    class_ids = tuple(int(c) for c in np.unique(y))

    def _group_by_class(idx: np.ndarray) -> Dict[int, np.ndarray]:
        if len(idx) == 0:
            return {cid: np.empty(0, dtype=idx.dtype) for cid in class_ids}
        lbls = y[idx]
        order = np.argsort(lbls, kind="stable")
        sorted_lbls = lbls[order]
        sorted_idx = idx[order]
        starts = np.searchsorted(sorted_lbls, class_ids, side="left")
        ends = np.searchsorted(sorted_lbls, class_ids, side="right")
        return {cid: sorted_idx[s:e] for cid, s, e in zip(class_ids, starts, ends)}

    train_indices_by_class = _group_by_class(train_idx)
    test_indices_by_class = _group_by_class(test_idx)
    val_indices_by_class = _group_by_class(val_idx)

    if split not in {"test", "validation"}:
        raise ValueError(f"evaluation-split must be 'test' or 'validation', got '{split}'")
    if split == "validation":
        if validation_fraction <= 0.0:
            raise ValueError("evaluation-split='validation' requires validation-fraction > 0")
        eval_indices_by_class = val_indices_by_class
    else:
        eval_indices_by_class = test_indices_by_class

    bundle = DatasetBundle(
        X=X,
        y=y,
        class_ids=class_ids,
        num_features=X.shape[1],
        num_outputs=max(class_ids) + 1,
        train_indices_by_class=train_indices_by_class,
        test_indices_by_class=test_indices_by_class,
        val_indices_by_class=val_indices_by_class,
        eval_indices_by_class=eval_indices_by_class,
        fit_classes=fit_classes,
    )
    dataset_cache[key] = bundle

    num_features = bundle.num_features
    num_classes = bundle.num_outputs
    class_ids_global = class_ids

    print(
        f"[Data] EdgeIIoT loaded: samples={len(y)}, "
        f"features={bundle.num_features}, classes={len(class_ids)}"
    )
    return bundle, bundle.num_outputs, bundle.num_features


def parse_class_stages(
    class_stages: str | None,
    class_ids: Sequence[int] | None = None,
) -> Tuple[Tuple[int, ...], ...]:
    """Parse class-stage groups from a semicolon/comma string."""
    available = set(class_ids or LABEL_NAMES.keys())
    groups: list[tuple[int, ...]] = []

    if class_stages:
        for block in class_stages.split(";"):
            parsed = tuple(
                int(token.strip())
                for token in block.split(",")
                if token.strip()
            )
            valid = tuple(class_id for class_id in parsed if class_id in available)
            if valid:
                groups.append(valid)
    elif set(DEFAULT_CLASS_STAGES[0]).issubset(available):
        groups = [tuple(c for c in group if c in available) for group in DEFAULT_CLASS_STAGES]
    else:
        sorted_ids = sorted(available)
        groups = [tuple(chunk) for chunk in np.array_split(sorted_ids, min(5, len(sorted_ids)))]

    seen = {class_id for group in groups for class_id in group}
    missing = tuple(class_id for class_id in sorted(available) if class_id not in seen)
    if missing:
        groups.append(missing)

    return tuple(group for group in groups if group)


def known_classes_until_stage(
    stages: Sequence[Sequence[int]],
    stage: int,
) -> Tuple[int, ...]:
    stage = max(0, min(stage, len(stages) - 1))
    known: list[int] = []
    for group in stages[: stage + 1]:
        known.extend(int(class_id) for class_id in group)
    return tuple(dict.fromkeys(known))


def new_classes_for_stage(stages: Sequence[Sequence[int]], stage: int) -> Tuple[int, ...]:
    stage = max(0, min(stage, len(stages) - 1))
    return tuple(int(class_id) for class_id in stages[stage])


def _client_visible_classes(
    stage: int,
    partition_id: int,
    stages: Sequence[Sequence[int]],
    exposure_mode: str,
    recurrent_class_prob: float,
    seed: int,
) -> Tuple[int, ...]:
    new_classes = set(new_classes_for_stage(stages, stage))

    if exposure_mode == "cumulative":
        return known_classes_until_stage(stages, stage)

    if exposure_mode == "disjoint" or stage == 0:
        return tuple(class_id for class_id in known_classes_until_stage(stages, stage) if class_id in new_classes)

    rng = np.random.default_rng(seed + 1009 * stage + 9176 * partition_id)
    old_classes = [
        class_id
        for class_id in known_classes_until_stage(stages, stage - 1)
        if rng.random() < recurrent_class_prob
    ]
    visible = list(new_classes) + old_classes
    ordered_seen = known_classes_until_stage(stages, stage)
    return tuple(class_id for class_id in ordered_seen if class_id in set(visible))


def _dirichlet_client_indices(
    indices: np.ndarray,
    num_partitions: int,
    partition_id: int,
    alpha: float,
    seed: int,
    plans: dict[tuple[int, int, float, int], tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    if len(indices) == 0:
        return indices

    # The source arrays belong to this DatasetBundle and live as long as its plans.
    key = (id(indices), num_partitions, alpha, seed)
    plan = plans.get(key)
    if plan is None:
        rng = np.random.default_rng(seed)
        shuffled = np.array(indices, copy=True)
        rng.shuffle(shuffled)
        if num_partitions > 1:
            proportions = rng.dirichlet(np.repeat(max(alpha, 1e-3), num_partitions))
            cuts = (np.cumsum(proportions) * len(shuffled)).astype(int)[:-1]
        else:
            cuts = np.empty(0, dtype=int)
        plan = (shuffled, cuts)
        plans[key] = plan
    shuffled, cuts = plan
    start = int(cuts[partition_id - 1]) if partition_id else 0
    stop = int(cuts[partition_id]) if partition_id < len(cuts) else len(shuffled)
    return shuffled[start:stop]


def _limit_indices(indices: np.ndarray, limit: int, seed: int) -> np.ndarray:
    if limit <= 0 or len(indices) <= limit:
        return indices
    rng = np.random.default_rng(seed)
    selected = rng.choice(indices, size=limit, replace=False)
    return np.sort(selected)


def _load_stage_split(
    partition_id: int,
    num_partitions: int,
    dataset_path: str,
    stage: int,
    run_config: dict,
    *,
    need_train: bool,
    need_eval: bool,
) -> tuple[
    Optional[np.ndarray], Optional[np.ndarray],
    Optional[np.ndarray], Optional[np.ndarray],
    Tuple[int, ...], Tuple[int, ...], Tuple[int, ...],
]:
    seed = _as_int(run_config, "seed", 42)
    test_fraction = _as_float(run_config, "test-fraction", 0.2)
    alpha = _as_float(run_config, "partition-alpha", 0.2)
    recurrent_prob = _as_float(run_config, "recurrent-class-prob", 0.35)
    exposure_mode = str(run_config.get("exposure-mode", "dynamic-recurrent"))
    max_train = _as_int(run_config, "max-train-samples-per-client", 0)
    max_test = _as_int(run_config, "max-test-samples-per-client", 0)
    empty_fallback = as_bool(run_config, "empty-client-fallback", False)

    bundle, _, _ = load_and_preprocess_dataset(
        dataset_path,
        test_fraction,
        seed,
        validation_fraction=_as_float(run_config, "validation-fraction", 0.0),
        evaluation_split=str(run_config.get("evaluation-split", "test")),
    )
    stages = parse_class_stages(str(run_config.get("class-stages", "")), bundle.class_ids)
    stage = max(0, min(int(stage), len(stages) - 1))

    cache_key = (
        dataset_path,
        partition_id,
        num_partitions,
        stage,
        str(run_config.get("class-stages", "")),
        exposure_mode,
        alpha,
        recurrent_prob,
        test_fraction,
        _as_float(run_config, "validation-fraction", 0.0),
        str(run_config.get("evaluation-split", "test")),
        seed,
        max_train,
        max_test,
        empty_fallback,
    )
    global _partition_epoch
    epoch = (id(bundle), stage)
    if epoch != _partition_epoch:
        partition_cache.clear()
        bundle.partition_plans.clear()
        _partition_epoch = epoch

    cached = partition_cache.get(cache_key)
    if cached is not None:
        X_tr, X_te, y_tr, y_te, vis, kn, nw = cached
        if (not need_train or X_tr is not None) and (not need_eval or X_te is not None):
            return cached
    else:
        X_tr = X_te = y_tr = y_te = None
        vis = _client_visible_classes(stage, partition_id, stages, exposure_mode, recurrent_prob, seed)
        kn = known_classes_until_stage(stages, stage)
        nw = new_classes_for_stage(stages, stage)

    # Always compute index plans for whichever splits are needed, preserving exact RNG draws!
    if need_train and X_tr is None:
        train_parts: list[np.ndarray] = []
        for class_id in vis:
            class_indices = bundle.train_indices_by_class.get(class_id, np.array([], dtype=np.int64))
            client_indices = _dirichlet_client_indices(
                class_indices, num_partitions, partition_id, alpha,
                seed + 7919 * stage + 131 * class_id, bundle.partition_plans,
            )
            train_parts.append(client_indices)
        train_indices = np.concatenate(train_parts) if train_parts else np.array([], dtype=np.int64)
        if empty_fallback and len(train_indices) == 0 and vis:
            fallback = bundle.train_indices_by_class[vis[0]]
            train_indices = fallback[: min(len(fallback), 1)]
        train_indices = _limit_indices(train_indices, max_train, seed + 3331 * stage + partition_id)
        rng = np.random.default_rng(seed + 17 * stage + partition_id)
        rng.shuffle(train_indices)
        X_tr = bundle.X[train_indices].astype(np.float32, copy=False)
        y_tr = bundle.y[train_indices].astype(np.int64, copy=False)

    if need_eval and X_te is None:
        # Advance the shuffle RNG identically to load_stage_partition (which shuffles train_indices first).
        train_len = len(y_tr) if y_tr is not None else None
        if train_len is None:
            train_parts_len = 0
            for class_id in vis:
                class_indices = bundle.train_indices_by_class.get(class_id, np.array([], dtype=np.int64))
                train_parts_len += len(_dirichlet_client_indices(
                    class_indices, num_partitions, partition_id, alpha,
                    seed + 7919 * stage + 131 * class_id, bundle.partition_plans,
                ))
            if empty_fallback and train_parts_len == 0 and vis:
                train_parts_len = min(len(bundle.train_indices_by_class[vis[0]]), 1)
            if max_train > 0 and train_parts_len > max_train:
                train_parts_len = max_train
            train_len = train_parts_len

        test_parts: list[np.ndarray] = []
        for class_id in kn:
            class_indices = bundle.eval_indices_by_class.get(class_id, np.array([], dtype=np.int64))
            client_indices = _dirichlet_client_indices(
                class_indices, num_partitions, partition_id, alpha,
                seed + 123457 + 131 * class_id, bundle.partition_plans,
            )
            test_parts.append(client_indices)
        test_indices = np.concatenate(test_parts) if test_parts else np.array([], dtype=np.int64)
        if empty_fallback and len(test_indices) == 0 and kn:
            fallback = bundle.eval_indices_by_class[kn[0]]
            test_indices = fallback[: min(len(fallback), 1)]
        test_indices = _limit_indices(test_indices, max_test, seed + 7331 * stage + partition_id)
        rng = np.random.default_rng(seed + 17 * stage + partition_id)
        # Consume exact same RNG state as rng.shuffle(train_indices) on an array of length train_len.
        if train_len > 1:
            rng.shuffle(np.empty(train_len, dtype=np.int8))
        rng.shuffle(test_indices)
        X_te = bundle.X[test_indices].astype(np.float32, copy=False)
        y_te = bundle.y[test_indices].astype(np.int64, copy=False)

    result = (X_tr, X_te, y_tr, y_te, vis, kn, nw)
    partition_cache[cache_key] = result
    return result


def load_stage_train_partition(
    partition_id: int,
    num_partitions: int,
    dataset_path: str,
    stage: int,
    run_config: dict,
) -> tuple[np.ndarray, np.ndarray, Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    """Return only current-stage train arrays for one client (avoids materializing eval split)."""
    X_tr, _, y_tr, _, vis, kn, nw = _load_stage_split(
        partition_id, num_partitions, dataset_path, stage, run_config,
        need_train=True, need_eval=False,
    )
    return X_tr, y_tr, vis, kn, nw


def load_stage_eval_partition(
    partition_id: int,
    num_partitions: int,
    dataset_path: str,
    stage: int,
    run_config: dict,
) -> tuple[np.ndarray, np.ndarray, Tuple[int, ...], Tuple[int, ...]]:
    """Return only all-seen eval arrays for one client (avoids materializing train split)."""
    _, X_te, _, y_te, _, kn, nw = _load_stage_split(
        partition_id, num_partitions, dataset_path, stage, run_config,
        need_train=False, need_eval=True,
    )
    return X_te, y_te, kn, nw


def load_stage_partition(
    partition_id: int,
    num_partitions: int,
    dataset_path: str,
    stage: int,
    run_config: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    """Return current-stage train data and all-seen test data for one client."""
    return _load_stage_split(
        partition_id, num_partitions, dataset_path, stage, run_config,
        need_train=True, need_eval=True,
    )


class TabularFedACM(nn.Module):
    """MLP encoder with an auxiliary classifier head."""

    def __init__(self, input_dim: int, output_dim: int, embedding_dim: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, embedding_dim),
        )
        self.classifier = nn.Linear(embedding_dim, output_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(x))


def get_model(embedding_dim: int = 32) -> TabularFedACM:
    if num_features is None or num_classes is None:
        raise ValueError("Dataset metadata must be loaded before creating the model.")
    return TabularFedACM(num_features, num_classes, embedding_dim)


def get_model_params(model: nn.Module) -> List[np.ndarray]:
    return [value.detach().cpu().numpy() for value in model.state_dict().values()]


def set_model_params(model: nn.Module, params: Sequence[np.ndarray]) -> nn.Module:
    state_values = list(model.state_dict().values())
    if len(params) != len(state_values):
        raise ValueError(f"Expected {len(state_values)} arrays, received {len(params)}")
    with torch.no_grad():
        for dst, value in zip(state_values, params):
            dst.copy_(torch.as_tensor(value, dtype=dst.dtype))
    return model


def _pack_flat_params(params: Sequence[torch.Tensor]) -> torch.Tensor:
    total = sum(p.numel() for p in params)
    flat = torch.empty(total, dtype=torch.float32)
    offset = 0
    for p in params:
        sz = p.numel()
        flat[offset:offset + sz].copy_(p.detach().reshape(-1))
        offset += sz
    return flat


def _pack_flat_arrays(arrays: Sequence[np.ndarray]) -> np.ndarray:
    return np.ascontiguousarray(np.concatenate([np.asarray(a, dtype=np.float32).ravel() for a in arrays]))


class _BatchedTensorDataset(TensorDataset):
    def __init__(self, X: torch.Tensor, y: torch.Tensor, *, sequential: bool):
        super().__init__(X, y)
        self.sequential = sequential

    def __getitems__(self, indices):
        if self.sequential:
            return tuple(tensor[indices[0]:indices[-1] + 1] for tensor in self.tensors)
        # DataLoader still controls sampling and consumes the same RNG draws.
        index = torch.as_tensor(indices, dtype=torch.long)
        return tuple(tensor.index_select(0, index) for tensor in self.tensors)

    @staticmethod
    def collate(batch):
        return batch


def make_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    shuffle = shuffle and len(y) > 0
    dataset = _BatchedTensorDataset(torch.from_numpy(X), torch.from_numpy(y), sequential=not shuffle)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=dataset.collate)


def _prototype_margin_loss(
    embeddings: torch.Tensor,
    prototypes: torch.Tensor,
    target_positions: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    distances = torch.cdist(embeddings, prototypes)
    positive = distances[torch.arange(len(target_positions), device=embeddings.device), target_positions]
    positive_mask = F.one_hot(target_positions, num_classes=distances.shape[1]).bool()
    negative = torch.min(distances.masked_fill(positive_mask, float("inf")), dim=1).values
    return F.relu(margin + positive - negative).mean()


class _TabularCPUAdam:
    """Adam for the dense float32 MLP, whose parameters share one step counter."""

    def __init__(self, params, learning_rate):
        self.params = params
        self.learning_rate = learning_rate
        self.first = [torch.zeros_like(p) for p in params]
        self.second = [torch.zeros_like(p) for p in params]
        self.steps = 0

    def zero_grad(self):
        for param in self.params:
            param.grad = None

    @torch.no_grad()
    def step(self):
        grads = [param.grad for param in self.params]
        # Match the float32 step tensors and operation order of foreach Adam.
        self.steps = min(self.steps + 1, 2**24)
        beta1, beta2 = 0.9, 0.999
        torch._foreach_lerp_(self.first, grads, 1 - beta1)
        torch._foreach_mul_(self.second, beta2)
        torch._foreach_addcmul_(self.second, grads, grads, 1 - beta2)
        denom = torch._foreach_sqrt(self.second)
        torch._foreach_div_(denom, (1 - beta2**self.steps)**0.5)
        torch._foreach_add_(denom, 1e-8)
        step_size = -self.learning_rate / (1 - beta1**self.steps)
        torch._foreach_addcdiv_(self.params, self.first, denom, step_size)


@torch.no_grad()
def _train_tabular_cpu_py(
    model: TabularFedACM,
    samples: torch.Tensor,
    labels_all: torch.Tensor,
    batch_size: int,
    sequential: bool,
    epochs: int,
    learning_rate: float,
    fedprox_mu: float,
    memory_proto_t: Optional[torch.Tensor],
    prototype_positions: Optional[torch.Tensor],
    use_alignment: bool,
    use_margin: bool,
    lambda_proto: float,
    lambda_margin: float,
    prototype_margin: float,
    kd_ids_t: Optional[torch.Tensor],
    lambda_kd: float,
    temperature: float,
    unseen_mask: Optional[torch.Tensor] = None,
    replay_features_t: Optional[torch.Tensor] = None,
    replay_labels_t: Optional[torch.Tensor] = None,
    pseudo_weight: float = 1.0,
    ewc_lambda: float = 0.0,
    ewc_anchor: Optional[Sequence[torch.Tensor]] = None,
    ewc_fisher: Optional[Sequence[torch.Tensor]] = None,
) -> bool:
    n_samples = len(samples)
    if n_samples == 0:
        return True
    num_epochs = max(1, int(epochs))
    model_params = list(model.parameters())
    total_params = sum(p.numel() for p in model_params)

    # Pack weights into a single flat buffer so FedProx/EWC and Adam run in one pass.
    flat_p = torch.empty(total_params, dtype=torch.float32)
    flat_g = torch.empty(total_params, dtype=torch.float32)
    flat_m = torch.zeros(total_params, dtype=torch.float32)
    flat_v = torch.zeros(total_params, dtype=torch.float32)
    flat_denom = torch.empty(total_params, dtype=torch.float32)
    p_views = []
    g_views = []
    offset = 0
    for p in model_params:
        sz = p.numel()
        pv = flat_p[offset:offset + sz].view(p.shape)
        pv.copy_(p)
        p_views.append(pv)
        g_views.append(flat_g[offset:offset + sz].view(p.shape))
        offset += sz
    W1, b1, W2, b2, W3, b3, W4, b4 = p_views
    gW1, gb1, gW2, gb2, gW3, gb3, gW4, gb4 = g_views

    use_kd = kd_ids_t is not None and lambda_kd > 0
    flat_g0 = flat_p.clone() if (fedprox_mu > 0 or use_kd) else None
    if flat_g0 is not None:
        g0_views = []
        offset = 0
        for p in model_params:
            sz = p.numel()
            g0_views.append(flat_g0[offset:offset + sz].view(p.shape))
            offset += sz
        tW1, tb1, tW2, tb2, tW3, tb3, tW4, tb4 = g0_views

    # Precompute prototype position lookup once for all samples.
    all_positions = None
    all_matched = False
    any_matched = False
    if use_alignment or use_margin:
        all_positions = prototype_positions.index_select(0, labels_all).contiguous()
        all_matched = bool((all_positions >= 0).all().item())
        any_matched = all_matched or bool((all_positions >= 0).any().item())

    native = _get_native_lib()
    if native is not None:
        samples_c = samples.contiguous()
        labels_c = labels_all.contiguous()
        proto_c = memory_proto_t.contiguous() if memory_proto_t is not None else None
        kd_c = kd_ids_t.contiguous() if kd_ids_t is not None else None
        unseen_c = unseen_mask.to(torch.uint8).contiguous() if unseen_mask is not None else None
        rf_c = replay_features_t.contiguous() if replay_features_t is not None else None
        rl_c = replay_labels_t.contiguous() if replay_labels_t is not None else None
        has_ewc = (ewc_lambda > 0.0 and ewc_anchor is not None and ewc_fisher is not None)
        ewc_a_flat = _pack_flat_params(ewc_anchor) if has_ewc else None
        ewc_f_flat = _pack_flat_params(ewc_fisher) if has_ewc else None
        native.train_tabular_cpu_cpp(
            flat_p.data_ptr(),
            samples_c.data_ptr(),
            labels_c.data_ptr(),
            n_samples,
            samples_c.shape[1],
            b1.shape[0],
            b2.shape[0],
            b3.shape[0],
            b4.shape[0],
            batch_size,
            1 if sequential else 0,
            num_epochs,
            learning_rate,
            fedprox_mu,
            proto_c.data_ptr() if proto_c is not None else 0,
            proto_c.shape[0] if proto_c is not None else 0,
            all_positions.data_ptr() if all_positions is not None else 0,
            1 if all_matched else 0,
            1 if any_matched else 0,
            1 if use_alignment else 0,
            1 if use_margin else 0,
            lambda_proto,
            lambda_margin,
            prototype_margin,
            kd_c.data_ptr() if kd_c is not None else 0,
            len(kd_c) if kd_c is not None else 0,
            lambda_kd if use_kd else 0.0,
            temperature,
            flat_g0.data_ptr() if flat_g0 is not None else 0,
            unseen_c.data_ptr() if unseen_c is not None else 0,
            rf_c.data_ptr() if rf_c is not None else 0,
            rl_c.data_ptr() if rl_c is not None else 0,
            len(rl_c) if rl_c is not None else 0,
            pseudo_weight,
            ewc_lambda if has_ewc else 0.0,
            ewc_a_flat.data_ptr() if ewc_a_flat is not None else 0,
            ewc_f_flat.data_ptr() if ewc_f_flat is not None else 0,
        )
        for p, pv in zip(model_params, p_views):
            p.copy_(pv)
        return True

    # Pure-PyTorch fallback supports standard FedACM/FedAvg/FedProx/FedProto/LwF (returns False for EWC/Replay/MaskCE).
    if unseen_mask is not None or replay_features_t is not None or ewc_lambda > 0.0:
        return False

    # Pure-PyTorch fallback teacher probability cache for full-size batches when epochs > 1.
    teacher_probs_all = None
    if use_kd and num_epochs > 1 and n_samples >= batch_size:
        teacher_probs_all = torch.empty((n_samples, len(kd_ids_t)), dtype=torch.float32)
        for first in range(0, n_samples, batch_size):
            batch = samples[first:first + batch_size]
            count = len(batch)
            if count < batch_size:
                batch = torch.cat((batch, samples[:batch_size - count]))
            th1 = torch.addmm(tb1, batch, tW1.t()).relu_()
            th2 = torch.addmm(tb2, th1, tW2.t()).relu_()
            te = torch.addmm(tb3, th2, tW3.t())
            tz = torch.addmm(tb4, te, tW4.t())
            teacher_probs_all[first:first + count] = F.softmax(tz[:, kd_ids_t] / temperature, dim=1)[:count]

    # Preallocate full-batch scratch buffers.
    out_dim = b4.shape[0]
    emb_dim = b3.shape[0]
    feat_buf = torch.empty((batch_size, samples.shape[1]), dtype=torch.float32)
    h1_buf = torch.empty((batch_size, b1.shape[0]), dtype=torch.float32)
    h2_buf = torch.empty((batch_size, b2.shape[0]), dtype=torch.float32)
    e_buf = torch.empty((batch_size, emb_dim), dtype=torch.float32)
    z_buf = torch.empty((batch_size, out_dim), dtype=torch.float32)
    go_ce_buf = torch.empty((batch_size, out_dim), dtype=torch.float32)
    ge_buf = torch.empty((batch_size, emb_dim), dtype=torch.float32)
    ga2_buf = torch.empty((batch_size, b2.shape[0]), dtype=torch.float32)
    gd1_buf = torch.empty((batch_size, b1.shape[0]), dtype=torch.float32)
    arange_full = torch.arange(batch_size, dtype=torch.long)
    prox_updates = torch.empty(total_params, dtype=torch.float32) if fedprox_mu > 0 else None

    native_dropout = torch.ops.aten.native_dropout
    native_dropout_backward = torch.ops.aten.native_dropout_backward
    log_softmax = torch.ops.aten._log_softmax
    log_softmax_bwd = torch.ops.aten._log_softmax_backward_data
    cdist_bwd = torch.ops.aten._cdist_backward
    drop_scale = 1.0 / 0.9
    inv_t = 1.0 / temperature
    kd_t2 = temperature * temperature
    kd_scale_num = lambda_kd * kd_t2
    proto_factor_num = 2.0 / emb_dim
    half_mu = 0.5 * fedprox_mu
    beta1, beta2 = 0.9, 0.999
    one_m_b1 = 1.0 - beta1
    one_m_b2 = 1.0 - beta2
    b1_pow = 1.0
    b2_pow = 1.0
    steps = 0

    for _ in range(num_epochs):
        # Match DataLoader + RandomSampler RNG draws identically.
        torch.empty((), dtype=torch.int64).random_()
        if not sequential:
            sampler_seed = int(torch.empty((), dtype=torch.int64).random_().item())
            gen = torch.Generator()
            gen.manual_seed(sampler_seed)
            perm = torch.randperm(n_samples, generator=gen)

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            bs = end - start
            full = bs == batch_size
            if sequential:
                features = samples[start:end]
                labels = labels_all[start:end]
                idx = None
            else:
                idx = perm[start:end]
                if full:
                    torch.index_select(samples, 0, idx, out=feat_buf)
                    features = feat_buf
                else:
                    features = samples.index_select(0, idx)
                labels = labels_all.index_select(0, idx)

            h1 = h1_buf if full else h1_buf[:bs]
            h2 = h2_buf if full else h2_buf[:bs]
            e = e_buf if full else e_buf[:bs]
            z = z_buf if full else z_buf[:bs]
            ge = ge_buf if full else ge_buf[:bs]
            ga2 = ga2_buf if full else ga2_buf[:bs]
            gd1 = gd1_buf if full else gd1_buf[:bs]
            go_ce = go_ce_buf if full else go_ce_buf[:bs]
            ar_b = arange_full if full else arange_full[:bs]

            # Forward pass
            torch.addmm(b1, features, W1.t(), out=h1)
            a1 = F.relu(h1)
            d1, drop_mask = native_dropout(a1, 0.1, True)
            torch.addmm(b2, d1, W2.t(), out=h2)
            a2 = F.relu(h2)
            torch.addmm(b3, a2, W3.t(), out=e)
            torch.addmm(b4, e, W4.t(), out=z)

            # CE gradient w.r.t. z
            lsm = log_softmax(z, 1, False)
            go_ce.zero_()
            go_ce[ar_b, labels] = -1.0 / bs
            gz = log_softmax_bwd(go_ce, lsm, 1, torch.float32)

            # KD gradient w.r.t. z
            if use_kd:
                if teacher_probs_all is not None and full:
                    tprobs = teacher_probs_all[start:end] if sequential else teacher_probs_all.index_select(0, idx)
                else:
                    th1 = torch.addmm(tb1, features, tW1.t()).relu_()
                    th2 = torch.addmm(tb2, th1, tW2.t()).relu_()
                    te = torch.addmm(tb3, th2, tW3.t())
                    tz = torch.addmm(tb4, te, tW4.t())
                    tprobs = F.softmax(tz[:, kd_ids_t] / temperature, dim=1)
                sl = z.index_select(1, kd_ids_t)
                lsm_kd = log_softmax(sl / temperature, 1, False)
                g_lsm_kd = (-tprobs) * (kd_scale_num / bs)
                g_sl = log_softmax_bwd(g_lsm_kd, lsm_kd, 1, torch.float32) / temperature
                gz.index_add_(1, kd_ids_t, g_sl)

            # Classifier backward
            torch.mm(gz.t(), e, out=gW4)
            torch.sum(gz, 0, out=gb4)
            torch.mm(gz, W4, out=ge)

            # Proto + Margin gradients w.r.t. e
            if any_matched:
                if all_matched:
                    tpos = all_positions[start:end] if sequential else all_positions.index_select(0, idx)
                    m_cnt = bs
                    me = e
                else:
                    pos_b = all_positions[start:end] if sequential else all_positions.index_select(0, idx)
                    rows = (pos_b >= 0).nonzero(as_tuple=True)[0]
                    m_cnt = rows.numel()
                    if m_cnt:
                        tpos = pos_b.index_select(0, rows)
                        me = e.index_select(0, rows)
                if m_cnt:
                    g_matched = None
                    if use_alignment:
                        g_matched = (me - memory_proto_t.index_select(0, tpos)) * (proto_factor_num / m_cnt) * lambda_proto
                    if use_margin:
                        dists = torch.cdist(me, memory_proto_t)
                        ar_m = ar_b if m_cnt == bs else arange_full[:m_cnt]
                        pd = dists[ar_m, tpos]
                        d_masked = dists.clone()
                        d_masked[ar_m, tpos] = float("inf")
                        nd, nidx = d_masked.min(dim=1)
                        ar_act = ((prototype_margin + pd - nd) > 0).nonzero(as_tuple=True)[0]
                        if ar_act.numel():
                            val = torch.tensor(lambda_margin, dtype=torch.float32) / float(m_cnt)
                            gd = torch.zeros_like(dists)
                            gd[ar_act, tpos.index_select(0, ar_act)] = val
                            gd[ar_act, nidx.index_select(0, ar_act)] = -val
                            if m_cnt > 25 or memory_proto_t.shape[0] > 25:
                                ratio = torch.where(dists == 0, torch.zeros_like(dists), gd / dists)
                                g_marg = me * ratio.sum(dim=-1, keepdim=True) - torch.mm(ratio, memory_proto_t)
                            else:
                                g_marg = cdist_bwd(gd, me, memory_proto_t, 2.0, dists)
                            g_matched = g_marg if g_matched is None else (g_matched + g_marg)
                    if g_matched is not None:
                        if all_matched:
                            ge.add_(g_matched)
                        else:
                            ge.index_add_(0, rows, g_matched)

            # Encoder backward
            torch.mm(ge.t(), a2, out=gW3)
            torch.sum(ge, 0, out=gb3)
            torch.mm(ge, W3, out=ga2)
            ga2.masked_fill_(h2 <= 0, 0.0)

            torch.mm(ga2.t(), d1, out=gW2)
            torch.sum(ga2, 0, out=gb2)
            torch.mm(ga2, W2, out=gd1)
            ga1 = native_dropout_backward(gd1, drop_mask, drop_scale)
            ga1.masked_fill_(h1 <= 0, 0.0)

            torch.mm(ga1.t(), features, out=gW1)
            torch.sum(ga1, 0, out=gb1)

            # FedProx proximal gradient (same float32 op order)
            if fedprox_mu > 0:
                torch.sub(flat_p, flat_g0, out=prox_updates)
                prox_updates.mul_(2.0)
                prox_updates.mul_(half_mu)
                flat_g.add_(prox_updates)

            # Flat Adam update (same float32 op order as _TabularCPUAdam)
            if steps < 16777216:
                steps += 1
                b1_pow *= beta1
                b2_pow *= beta2
            flat_m.lerp_(flat_g, one_m_b1)
            flat_v.mul_(beta2)
            flat_v.addcmul_(flat_g, flat_g, value=one_m_b2)
            torch.sqrt(flat_v, out=flat_denom)
            flat_denom.div_((1.0 - b2_pow) ** 0.5)
            flat_denom.add_(1e-8)
            step_size = -learning_rate / (1.0 - b1_pow)
            flat_p.addcdiv_(flat_m, flat_denom, value=step_size)

    for p, pv in zip(model_params, p_views):
        p.copy_(pv)
    return True


def train_fedacm(
    model: nn.Module,
    trainloader: DataLoader,
    epochs: int,
    device: torch.device,
    learning_rate: float,
    fedprox_mu: float,
    memory_class_ids: np.ndarray,
    memory_prototypes: np.ndarray,
    lambda_proto: float,
    lambda_margin: float,
    lambda_kd: float,
    kd_temperature: float,
    prototype_margin: float,
    kd_class_ids: Optional[np.ndarray] = None,
    ewc_lambda: float = 0.0,
    ewc_anchor: Optional[Sequence[torch.Tensor]] = None,
    ewc_fisher: Optional[Sequence[torch.Tensor]] = None,
    seen_classes: Optional[Sequence[int]] = None,
    pseudo_features: Optional[np.ndarray] = None,
    pseudo_labels: Optional[np.ndarray] = None,
    pseudo_weight: float = 1.0,
) -> nn.Module:
    model.to(device)
    model.train()

    model_params = list(model.parameters())
    # Check fast CPU path before allocating Adam/teacher copies!
    id_to_pos = {int(class_id): pos for pos, class_id in enumerate(memory_class_ids.tolist())}
    use_alignment = bool(id_to_pos) and len(memory_prototypes) > 0 and lambda_proto > 0
    has_margin = bool(id_to_pos) and len(memory_prototypes) > 0 and lambda_margin > 0
    use_margin = has_margin and len(id_to_pos) >= 2
    if use_alignment or use_margin:
        memory_proto_t = torch.as_tensor(memory_prototypes, dtype=torch.float32, device=device)

    prototype_positions = None
    if use_alignment or use_margin:
        prototype_positions = torch.full((model.classifier.out_features,), -1, dtype=torch.long)
        for class_id, position in id_to_pos.items():
            prototype_positions[class_id] = position

    kd_ids_np = memory_class_ids if kd_class_ids is None else kd_class_ids
    has_kd = lambda_kd > 0 and len(kd_ids_np) > 0
    kd_ids_t = torch.as_tensor(kd_ids_np, dtype=torch.long, device=device) if has_kd else None
    temperature = max(kd_temperature, 1e-6) if has_kd else 1.0

    has_ewc = (
        ewc_lambda > 0
        and ewc_anchor is not None
        and ewc_fisher is not None
        and len(ewc_anchor) == len(model_params)
        and len(ewc_fisher) == len(model_params)
    )
    has_replay = pseudo_features is not None and len(pseudo_features) > 0

    if (type(model) is TabularFedACM and device.type == "cpu" and learning_rate >= 0
            and isinstance(trainloader.dataset, _BatchedTensorDataset)
            and trainloader.batch_size is not None
            and _NATIVE_MIN_BATCH_SIZE <= int(trainloader.batch_size) <= _NATIVE_MAX_BATCH_SIZE
            and all(p.requires_grad and p.dtype == torch.float32 for p in model_params)):
        samples, labels_all = trainloader.dataset.tensors[:2]
        unseen_t = None
        if seen_classes is not None:
            unseen_t = torch.ones(model.classifier.out_features, dtype=torch.bool)
            unseen_t[list(seen_classes)] = False
        rf_t = torch.as_tensor(pseudo_features, dtype=torch.float32) if has_replay else None
        rl_t = torch.as_tensor(pseudo_labels, dtype=torch.long) if has_replay else None
        handled = _train_tabular_cpu_py(
            model=model,
            samples=samples,
            labels_all=labels_all,
            batch_size=trainloader.batch_size,
            sequential=trainloader.dataset.sequential,
            epochs=epochs,
            learning_rate=learning_rate,
            fedprox_mu=fedprox_mu,
            memory_proto_t=memory_proto_t if (use_alignment or use_margin) else None,
            prototype_positions=prototype_positions,
            use_alignment=use_alignment,
            use_margin=use_margin,
            lambda_proto=lambda_proto,
            lambda_margin=lambda_margin,
            prototype_margin=prototype_margin,
            kd_ids_t=kd_ids_t,
            lambda_kd=lambda_kd,
            temperature=temperature,
            unseen_mask=unseen_t,
            replay_features_t=rf_t,
            replay_labels_t=rl_t,
            pseudo_weight=pseudo_weight,
            ewc_lambda=ewc_lambda if has_ewc else 0.0,
            ewc_anchor=ewc_anchor if has_ewc else None,
            ewc_fisher=ewc_fisher if has_ewc else None,
        )
        if handled:
            return model

    criterion = nn.CrossEntropyLoss()
    if (type(model) is TabularFedACM and device.type == "cpu" and learning_rate >= 0
            and all(p.requires_grad and p.dtype == torch.float32 for p in model_params)):
        optimizer = _TabularCPUAdam(model_params, learning_rate)
    else:
        optimizer = torch.optim.Adam(model_params, lr=learning_rate, foreach=True)
    if seen_classes is not None:
        unseen = torch.ones(model.classifier.out_features, dtype=torch.bool, device=device)
        unseen[list(seen_classes)] = False
    if has_replay:
        replay_features = torch.as_tensor(pseudo_features, dtype=torch.float32, device=device)
        replay_labels = torch.as_tensor(pseudo_labels, dtype=torch.long, device=device)
        replay_position = 0
    else:
        replay_features = None

    teacher = copy.deepcopy(model).eval() if has_kd else None

    global_params = []
    if fedprox_mu > 0:
        global_params = (list(teacher.parameters()) if teacher is not None
                         else [param.detach().clone() for param in model_params])

    if has_ewc:
        ewc_state = [(anchor.to(device), fisher.to(device)) for anchor, fisher in zip(ewc_anchor, ewc_fisher)]

    # Cache the fixed teacher output while reusing the original sampler.
    teacher_batch_size = trainloader.batch_size
    if (teacher is not None and device.type == "cpu" and epochs > 1
            and isinstance(trainloader.dataset, _BatchedTensorDataset)
            and teacher_batch_size and len(trainloader.dataset) >= teacher_batch_size):
        original = trainloader.dataset
        samples, labels = original.tensors
        probabilities = torch.empty((len(samples), len(kd_ids_np)), dtype=samples.dtype)
        with torch.no_grad():
            for first in range(0, len(samples), teacher_batch_size):
                batch = samples[first:first + teacher_batch_size]
                count = len(batch)
                # Keep the fixed batch shape used by the CPU matrix operations.
                if count < teacher_batch_size:
                    batch = torch.cat((batch, samples[:teacher_batch_size - count]))
                score = teacher(batch)[:, kd_ids_t] / temperature
                probabilities[first:first + count] = F.softmax(score, dim=1)[:count]
        cached = _BatchedTensorDataset(samples, labels, sequential=original.sequential)
        cached.tensors = (*original.tensors, probabilities)
        trainloader = DataLoader(cached, batch_sampler=trainloader.batch_sampler, collate_fn=cached.collate)

    for _ in range(max(1, int(epochs))):
        for batch in trainloader:
            features, labels = batch[:2]
            if use_alignment or use_margin:
                positions = prototype_positions.index_select(0, labels)
                rows = (positions >= 0).nonzero(as_tuple=True)[0]
                target_positions = positions.index_select(0, rows).to(device)
                rows = rows.to(device)
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()

            embeddings = model.encode(features)
            logits = model.classifier(embeddings)
            ce_logits = logits.masked_fill(unseen, -torch.inf) if seen_classes is not None else logits
            loss = criterion(ce_logits, labels)
            if replay_features is not None:
                count = min(len(labels), len(replay_labels))
                positions = (torch.arange(count, device=device) + replay_position) % len(replay_labels)
                loss = loss + pseudo_weight * criterion(model.classifier(replay_features[positions]), replay_labels[positions])
                replay_position = (replay_position + count) % len(replay_labels)

            if (use_alignment or use_margin) and rows.numel():
                matched_embeddings = embeddings[rows]
            if use_alignment and rows.numel():
                proto_loss = F.mse_loss(matched_embeddings, memory_proto_t[target_positions])
                loss = loss + lambda_proto * proto_loss

            if use_margin and rows.numel():
                margin_loss = _prototype_margin_loss(
                    matched_embeddings, memory_proto_t, target_positions, prototype_margin
                )
                loss = loss + lambda_margin * margin_loss

            if teacher is not None:
                # The final short batch retains its original matrix operation.
                if len(batch) == 3 and len(features) == teacher_batch_size:
                    teacher_probs = batch[2]
                else:
                    with torch.no_grad():
                        teacher_probs = F.softmax(teacher(features)[:, kd_ids_t] / temperature, dim=1)
                student_logits = logits[:, kd_ids_t]
                kd_loss = F.kl_div(
                    F.log_softmax(student_logits / temperature, dim=1),
                    teacher_probs,
                    reduction="batchmean",
                ) * (temperature**2)
                loss = loss + lambda_kd * kd_loss

            if has_ewc:
                ewc_loss = embeddings.new_tensor(0.0)
                for param, (anchor, fisher) in zip(model_params, ewc_state):
                    ewc_loss = ewc_loss + torch.sum(fisher * (param - anchor) ** 2)
                loss = loss + 0.5 * ewc_lambda * ewc_loss

            loss.backward()
            if global_params:
                # The proximal penalty contributes mu * (param - start).
                # Keep the same multiplication order as the reference backward.
                with torch.no_grad():
                    active = [(p, g) for p, g in zip(model_params, global_params) if p.grad is not None]
                    if active:
                        a_params, a_globals = zip(*active)
                        gradients = [param.grad for param in a_params]
                        updates = torch._foreach_sub(list(a_params), list(a_globals))
                        torch._foreach_mul_(updates, 2.0)
                        torch._foreach_mul_(updates, 0.5 * fedprox_mu)
                        torch._foreach_add_(gradients, updates)
                        del updates, gradients
            optimizer.step()

    return model


def estimate_ewc_state(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    max_batches: int = 8,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Estimate a diagonal Fisher approximation for EWC-style local CL."""
    model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss()
    fisher = [torch.zeros_like(param, device=device) for param in model.parameters()]
    batches = 0

    for features, labels in dataloader:
        if batches >= max_batches:
            break
        features = features.to(device)
        labels = labels.to(device)
        model.zero_grad(set_to_none=True)
        loss = criterion(model(features), labels)
        loss.backward()
        for idx, param in enumerate(model.parameters()):
            if param.grad is not None:
                fisher[idx] += param.grad.detach() ** 2
        batches += 1

    if batches > 0:
        fisher = [value / batches for value in fisher]

    anchors = [param.detach().cpu().clone() for param in model.parameters()]
    fisher_cpu = [value.detach().cpu().clone() for value in fisher]
    model.zero_grad(set_to_none=True)
    return anchors, fisher_cpu


def compute_local_concepts(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    output_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if (type(model) is TabularFedACM and device.type == "cpu"
            and isinstance(dataloader.dataset, _BatchedTensorDataset)
            and dataloader.batch_size is not None
            and _NATIVE_MIN_BATCH_SIZE <= int(dataloader.batch_size) <= _NATIVE_MAX_BATCH_SIZE):
        model.eval()
        samples, labels_all = dataloader.dataset.tensors[:2]
        n_samples = len(samples)
        embedding_dim = model.classifier.in_features
        if n_samples == 0:
            return (
                np.array([], dtype=np.int64),
                np.empty((0, embedding_dim), dtype=np.float32),
                np.array([], dtype=np.float32),
                np.array([], dtype=np.float32),
                np.array([], dtype=np.float32),
            )
        native = _get_native_lib()
        if native is not None and output_dim == model.classifier.out_features:
            labels_np = labels_all.contiguous().numpy()
            if np.all((labels_np >= 0) & (labels_np < output_dim)):
                counts = np.bincount(labels_np, minlength=output_dim).astype(np.int64)
                offsets = np.zeros(output_dim + 1, dtype=np.int64)
                np.cumsum(counts, out=offsets[1:])
                emb_bucketed = np.empty((n_samples, embedding_dim), dtype=np.float32)
                ent_bucketed = np.empty(n_samples, dtype=np.float32)
                flat_p = _pack_flat_params(list(model.parameters()))
                samples_c = samples.contiguous()
                perm_t = None
                # Match DataLoader + RandomSampler RNG draws & order when dataloader shuffles!
                torch.empty((), dtype=torch.int64).random_()
                if not dataloader.dataset.sequential:
                    sampler_seed = int(torch.empty((), dtype=torch.int64).random_().item())
                    gen = torch.Generator()
                    gen.manual_seed(sampler_seed)
                    perm_t = torch.randperm(n_samples, generator=gen).contiguous()
                native.concepts_bucketed_cpp(
                    flat_p.data_ptr(),
                    samples_c.data_ptr(),
                    labels_np.ctypes.data,
                    perm_t.data_ptr() if perm_t is not None else 0,
                    n_samples,
                    samples_c.shape[1],
                    model.encoder[0].out_features,
                    model.encoder[3].out_features,
                    embedding_dim,
                    output_dim,
                    int(dataloader.batch_size or 64),
                    offsets.ctypes.data,
                    emb_bucketed.ctypes.data,
                    ent_bucketed.ctypes.data,
                )
                present = np.flatnonzero(counts > 0).astype(np.int64)
                prototypes: list[np.ndarray] = []
                supports: list[float] = []
                dispersions: list[float] = []
                uncertainties: list[float] = []
                for cid in present.tolist():
                    s, e = int(offsets[cid]), int(offsets[cid + 1])
                    ce = emb_bucketed[s:e]
                    proto = np.mean(ce, axis=0)
                    disp = float(np.mean(np.linalg.norm(ce - proto, axis=1)))
                    prototypes.append(proto.astype(np.float32, copy=False))
                    supports.append(float(e - s))
                    dispersions.append(disp)
                    uncertainties.append(float(np.mean(ent_bucketed[s:e])))
                return (
                    present,
                    np.vstack(prototypes).astype(np.float32, copy=False),
                    np.array(supports, dtype=np.float32),
                    np.array(dispersions, dtype=np.float32),
                    np.array(uncertainties, dtype=np.float32),
                )

    model.to(device)
    model.eval()
    embeddings_batches: list[torch.Tensor] = []
    label_batches: list[np.ndarray] = []
    entropy_batches: list[torch.Tensor] = []
    entropy_scale = math.log(max(output_dim, 2))

    with torch.inference_mode():
        for features, labels in dataloader:
            embeddings = model.encode(features.to(device))
            logits = model.classifier(embeddings)
            probabilities = F.softmax(logits, dim=1)
            entropy = -torch.sum(
                probabilities * torch.log(probabilities + 1e-12),
                dim=1,
            ) / entropy_scale
            embeddings_batches.append(embeddings)
            label_batches.append(labels.numpy())
            entropy_batches.append(entropy)

    if not embeddings_batches:
        embedding_dim = getattr(model.classifier, "in_features", 0)
        return (
            np.array([], dtype=np.int64),
            np.empty((0, embedding_dim), dtype=np.float32),
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
        )

    embeddings = torch.cat(embeddings_batches).cpu().numpy().astype(np.float32, copy=False)
    labels = np.concatenate(label_batches).astype(np.int64, copy=False)
    entropies = torch.cat(entropy_batches).cpu().numpy().astype(np.float32, copy=False)

    class_ids = sorted(int(class_id) for class_id in np.unique(labels))
    prototypes: list[np.ndarray] = []
    supports: list[float] = []
    dispersions: list[float] = []
    uncertainties: list[float] = []

    for class_id in class_ids:
        mask = labels == class_id
        class_embeddings = embeddings[mask]
        prototype = np.mean(class_embeddings, axis=0)
        dispersion = float(np.mean(np.linalg.norm(class_embeddings - prototype, axis=1)))
        prototypes.append(prototype.astype(np.float32, copy=False))
        supports.append(float(len(class_embeddings)))
        dispersions.append(dispersion)
        uncertainties.append(float(np.mean(entropies[mask])))

    return (
        np.array(class_ids, dtype=np.int64),
        np.vstack(prototypes).astype(np.float32, copy=False),
        np.array(supports, dtype=np.float32),
        np.array(dispersions, dtype=np.float32),
        np.array(uncertainties, dtype=np.float32),
    )


def _summarize_eval_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    width: int,
    known_classes: Sequence[int],
    new_classes: Sequence[int],
    capture_confusion: bool,
    loss: float,
) -> tuple[float, dict[str, float | list[int]]]:
    labels_seen = list(dict.fromkeys(int(class_id) for class_id in known_classes))
    labels_new = [int(class_id) for class_id in new_classes]
    metric_labels = list(dict.fromkeys(labels_seen + labels_new))
    positions = {class_id: pos for pos, class_id in enumerate(metric_labels)}
    correct = y_true == y_pred
    if all(0 <= label < width for label in metric_labels) and np.all((y_pred >= 0) & (y_pred < width)):
        selected = np.asarray(metric_labels, dtype=np.int64)
        support = np.bincount(y_true, minlength=width)[selected]
        predicted = np.bincount(y_pred, minlength=width)[selected]
        hits = np.bincount(y_true[correct], minlength=width)[selected]
        precision = hits / np.maximum(predicted, 1)
        recall = hits / np.maximum(support, 1)
        f1 = (2 * hits) / np.maximum(support + predicted, 1)
    else:
        from sklearn.metrics import precision_recall_fscore_support

        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=metric_labels, average=None, zero_division=0
        )
    seen = slice(len(labels_seen))
    per_recall, per_f1, per_support = recall[seen], f1[seen], support[seen]
    macro_f1 = float(np.mean(per_f1))
    weighted_f1 = float(np.average(per_f1, weights=per_support)) if per_support.sum() else macro_f1
    metrics: dict[str, float | list[int]] = {
        "accuracy": float(correct.mean()),
        "macro_precision": float(np.mean(precision[seen])),
        "macro_recall": float(np.mean(per_recall)),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }
    if labels_new:
        metrics["new_class_f1"] = float(np.mean(f1[[positions[class_id] for class_id in labels_new]]))
    new_set = set(labels_new)
    old_positions = [positions[class_id] for class_id in labels_seen if class_id not in new_set]
    if old_positions:
        metrics["old_class_f1"] = float(np.mean(f1[old_positions]))

    for class_id, recall_val, f1_value, sup_val in zip(labels_seen, per_recall, per_f1, per_support):
        metrics[f"recall_class_{class_id}"] = float(recall_val)
        metrics[f"f1_class_{class_id}"] = float(f1_value)
        metrics[f"support_class_{class_id}"] = float(sup_val)

    if capture_confusion:
        metrics["confusion"] = np.bincount(y_true * width + y_pred, minlength=width * width).tolist()
    return loss, metrics


def evaluate_fedacm(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    memory_class_ids: np.ndarray,
    memory_prototypes: np.ndarray,
    known_classes: Sequence[int],
    new_classes: Sequence[int],
    inference_mode: str = "prototype",
    capture_confusion: bool = False,
    *, compute_loss: bool = True,
) -> tuple[float, dict[str, float | list[int]]]:
    has_memory = (
        inference_mode == "prototype"
        and len(memory_class_ids) > 0
        and len(memory_prototypes) > 0
    )
    seen_cols = np.array(
        sorted(dict.fromkeys(int(c) for c in known_classes)), dtype=np.int64
    )
    use_seen_mask = (not has_memory) and len(seen_cols) > 0

    if (type(model) is TabularFedACM and device.type == "cpu"
            and isinstance(dataloader.dataset, _BatchedTensorDataset)
            and dataloader.dataset.sequential
            and dataloader.batch_size is not None
            and _NATIVE_MIN_BATCH_SIZE <= int(dataloader.batch_size) <= _NATIVE_MAX_BATCH_SIZE):
        samples, labels_all = dataloader.dataset.tensors[:2]
        n_samples = len(samples)
        if n_samples == 0:
            return 0.0, {
                "accuracy": 0.0,
                "macro_f1": 0.0,
                "weighted_f1": 0.0,
                "macro_precision": 0.0,
                "macro_recall": 0.0,
            }
        native = _get_native_lib()
        if native is not None:
            flat_p = _pack_flat_params(list(model.parameters()))
            samples_c = samples.contiguous()
            labels_c = labels_all.contiguous()
            proto_np = np.ascontiguousarray(memory_prototypes, dtype=np.float32) if has_memory else None
            proto_ids_np = np.ascontiguousarray(memory_class_ids, dtype=np.int64) if has_memory else None
            seen_np = np.ascontiguousarray(seen_cols, dtype=np.int64) if use_seen_mask else None
            y_pred = np.empty(n_samples, dtype=np.int64)
            lb = int(dataloader.batch_size or 64)
            n_batches = (n_samples + lb - 1) // lb
            batch_losses = np.empty(n_batches, dtype=np.float32) if compute_loss else None
            native.eval_forward_cpp(
                flat_p.data_ptr(),
                samples_c.data_ptr(),
                labels_c.data_ptr(),
                0,
                n_samples,
                samples_c.shape[1],
                model.encoder[0].out_features,
                model.encoder[3].out_features,
                model.classifier.in_features,
                model.classifier.out_features,
                1 if has_memory else 0,
                proto_np.ctypes.data if proto_np is not None else 0,
                proto_ids_np.ctypes.data if proto_ids_np is not None else 0,
                len(proto_ids_np) if proto_ids_np is not None else 0,
                seen_np.ctypes.data if seen_np is not None else 0,
                len(seen_np) if seen_np is not None else 0,
                1 if compute_loss else 0,
                lb,
                y_pred.ctypes.data,
                batch_losses.ctypes.data if batch_losses is not None else 0,
            )
            loss = float(np.mean(batch_losses.tolist())) if compute_loss else 0.0
            return _summarize_eval_metrics(
                labels_c.numpy(), y_pred, model.classifier.out_features,
                known_classes, new_classes, capture_confusion, loss,
            )

    model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss()

    losses: list[torch.Tensor] = []
    y_true_batches: list[np.ndarray] = []
    y_pred_batches: list[torch.Tensor] = []

    if has_memory:
        proto_tensor = torch.tensor(memory_prototypes, dtype=torch.float32, device=device)
        proto_class_ids = torch.as_tensor(memory_class_ids, dtype=torch.long, device=device)

    if use_seen_mask:
        seen_cols_t = torch.tensor(seen_cols, dtype=torch.long, device=device)

    with torch.inference_mode():
        for features, labels in dataloader:
            features = features.to(device)
            embeddings = model.encode(features)
            if compute_loss or not has_memory:
                logits = model.classifier(embeddings)
            if compute_loss:
                losses.append(criterion(logits, labels.to(device)))

            if has_memory:
                distances = torch.cdist(embeddings, proto_tensor)
                predictions = proto_class_ids[torch.argmin(distances, dim=1)]
            elif use_seen_mask:
                masked = logits[:, seen_cols_t]
                predictions = seen_cols_t[torch.argmax(masked, dim=1)]
            else:
                predictions = torch.argmax(logits, dim=1)

            y_true_batches.append(labels.cpu().numpy())
            y_pred_batches.append(predictions)

    if not y_true_batches:
        return 0.0, {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
        }

    y_true = np.concatenate(y_true_batches)
    y_pred = torch.cat(y_pred_batches).cpu().numpy()
    loss = float(np.mean(torch.stack(losses).tolist())) if compute_loss else 0.0
    return _summarize_eval_metrics(
        y_true, y_pred, model.classifier.out_features,
        known_classes, new_classes, capture_confusion, loss,
    )


def _global_test_indices(
    bundle: DatasetBundle,
    stages: Sequence[Sequence[int]],
    stage: int,
) -> tuple[np.ndarray, Tuple[int, ...], Tuple[int, ...]]:
    """Pool the global held-out test set over all classes seen up to ``stage``."""
    known = known_classes_until_stage(stages, stage)
    new = new_classes_for_stage(stages, stage)
    parts = [
        bundle.eval_indices_by_class[c]
        for c in known
        if len(bundle.eval_indices_by_class.get(c, [])) > 0
    ]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64), known, new


def build_global_test_arrays(
    bundle: DatasetBundle,
    stages: Sequence[Sequence[int]],
    stage: int,
) -> tuple[np.ndarray, np.ndarray, Tuple[int, ...], Tuple[int, ...]]:
    test_idx, known, new = _global_test_indices(bundle, stages, stage)
    return (
        bundle.X[test_idx].astype(np.float32, copy=False),
        bundle.y[test_idx].astype(np.int64, copy=False),
        known,
        new,
    )


class _GlobalTestBatches:
    """Gather a batch at a time from the file-backed evaluation split."""

    def __init__(self, bundle, indices, batch_size):
        self.bundle = bundle
        self.indices = indices
        self.batch_size = batch_size

    def __len__(self):
        return (len(self.indices) + self.batch_size - 1) // self.batch_size

    def __getitem__(self, batch):
        start = batch * self.batch_size
        rows = self.indices[start:start + self.batch_size]
        return torch.from_numpy(self.bundle.X[rows]), torch.from_numpy(self.bundle.y[rows])


def evaluate_global(
    model_arrays: Sequence[np.ndarray],
    embedding_dim: int,
    bundle: DatasetBundle,
    stages: Sequence[Sequence[int]],
    stage: int,
    memory_class_ids: np.ndarray,
    memory_prototypes: np.ndarray,
    inference_mode: str,
    device: torch.device,
    batch_size: int = 512,
    capture_confusion: bool = False,
) -> dict[str, float | list[int]]:
    """Server-side centralized evaluation of the global model on the pooled test set.

    This complements the per-client federated evaluation. It measures the global
    model and the Attack Concept Memory on a single held-out test set covering
    all classes seen so far, which is the standard class-incremental evaluation
    used in the federated continual-learning literature.
    """
    indices, known, new = _global_test_indices(bundle, stages, stage)
    if len(indices) == 0:
        return {}
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    # compute_loss=False: eval_forward_cpp streams in fixed <=256-row chunks with no
    # loss-buffer writes, matching PyTorch's batch_size (default 512) cdist dispatch.
    if device.type == "cpu" and len(model_arrays) == 8 and batch_size >= _NATIVE_MIN_BATCH_SIZE:
        native = _get_native_lib()
        if native is not None and bundle.X.dtype == np.float32 and bundle.X.flags["C_CONTIGUOUS"]:
            has_memory = (
                inference_mode == "prototype"
                and len(memory_class_ids) > 0
                and len(memory_prototypes) > 0
            )
            seen_cols = np.array(
                sorted(dict.fromkeys(int(c) for c in known)), dtype=np.int64
            )
            use_seen_mask = (not has_memory) and len(seen_cols) > 0
            flat_p = _pack_flat_arrays(model_arrays)
            indices_c = np.ascontiguousarray(indices, dtype=np.int64)
            proto_np = np.ascontiguousarray(memory_prototypes, dtype=np.float32) if has_memory else None
            proto_ids_np = np.ascontiguousarray(memory_class_ids, dtype=np.int64) if has_memory else None
            seen_np = np.ascontiguousarray(seen_cols, dtype=np.int64) if use_seen_mask else None
            y_pred = np.empty(len(indices_c), dtype=np.int64)
            native.eval_forward_cpp(
                flat_p.ctypes.data,
                bundle.X.ctypes.data,
                bundle.y.ctypes.data,
                indices_c.ctypes.data,
                len(indices_c),
                bundle.num_features,
                int(model_arrays[1].shape[0]),
                int(model_arrays[3].shape[0]),
                embedding_dim,
                bundle.num_outputs,
                1 if has_memory else 0,
                proto_np.ctypes.data if proto_np is not None else 0,
                proto_ids_np.ctypes.data if proto_ids_np is not None else 0,
                len(proto_ids_np) if proto_ids_np is not None else 0,
                seen_np.ctypes.data if seen_np is not None else 0,
                len(seen_np) if seen_np is not None else 0,
                0,
                int(batch_size),
                y_pred.ctypes.data,
                0,
            )
            _, metrics = _summarize_eval_metrics(
                bundle.y[indices_c].astype(np.int64, copy=False),
                y_pred,
                bundle.num_outputs,
                known,
                new,
                capture_confusion,
                0.0,
            )
            return metrics
    model = get_model(embedding_dim=embedding_dim)
    set_model_params(model, model_arrays)
    batches = _GlobalTestBatches(bundle, indices, batch_size)
    loader = DataLoader(batches, batch_size=None, collate_fn=_BatchedTensorDataset.collate)
    _, metrics = evaluate_fedacm(
        model,
        loader,
        device,
        np.array(memory_class_ids, dtype=np.int64),
        np.array(memory_prototypes, dtype=np.float32),
        known,
        new,
        inference_mode=inference_mode,
        capture_confusion=capture_confusion,
        compute_loss=False,
    )
    return metrics
