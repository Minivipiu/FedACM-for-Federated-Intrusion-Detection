#!/usr/bin/env python3
"""Centralized static upper-bound reference (manuscript Table 10).

Trains a single ``TabularFedACM`` model on the pooled 80% training split with
all classes available from epoch 1 (30 epochs, Adam lr=0.001, batch size 256)
and evaluates it on the identical held-out test set used by federated runs.

Examples
--------
From the repository root::

    python scripts/centralized_upper_bound.py --dataset rtiot22 --seed 42 --device cpu
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_DATASETS = ("edgeiiot", "rtiot22", "xiiotid")


def _import_task(dataset: str):
    app_dir = str(REPO_ROOT / f"fedacm_{dataset}")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    for mod_name in [m for m in sys.modules if m == "fedacm_ids" or m.startswith("fedacm_ids.")]:
        del sys.modules[mod_name]
    from fedacm_ids import task  # noqa: WPS433

    return task


def fit_reference(args):
    task = _import_task(args.dataset)
    torch.set_num_threads(getattr(args, "threads", 1))
    task.set_random_seed(args.seed)
    prepared = getattr(args, "prepared_dir", REPO_ROOT / "datasets" / "prepared")
    dataset_path = args.dataset_path or str(Path(prepared) / args.dataset / f"seed-{args.seed}" / "test")
    bundle, num_outputs, num_features = task.load_and_preprocess_dataset(
        dataset_path, test_fraction=args.test_fraction, seed=args.seed
    )
    all_classes = list(bundle.class_ids)
    stages = (tuple(all_classes),)

    train_idx = np.concatenate(
        [bundle.train_indices_by_class[c] for c in all_classes if len(bundle.train_indices_by_class.get(c, [])) > 0]
    )
    X_train = bundle.X[train_idx].astype(np.float32, copy=False)
    y_train = bundle.y[train_idx].astype(np.int64, copy=False)

    device = task.resolve_device({"device": args.device})
    model = task.get_model(embedding_dim=args.embedding_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    loader = task.make_loader(X_train, y_train, batch_size=args.batch_size, shuffle=True)

    model.train()
    for _ in range(args.epochs):
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()

    X_test, y_test, known, new = task.build_global_test_arrays(bundle, stages, 0)
    test_loader = task.make_loader(X_test, y_test, batch_size=512, shuffle=False)
    _, metrics = task.evaluate_fedacm(
        model,
        test_loader,
        device,
        np.array([], dtype=np.int64),
        np.empty((0, args.embedding_dim), dtype=np.float32),
        known,
        new,
        inference_mode="softmax",
        capture_confusion=getattr(args, "capture_confusion", False),
    )
    return metrics


def train_reference(dataset: str, config: dict) -> None:
    """Invoke the centralized static reference from scripts/run_experiment.py."""
    started = time.perf_counter()
    args = argparse.Namespace(
        dataset=dataset,
        seed=config["seed"],
        epochs=config.get("central-epochs", 30),
        batch_size=256,
        learning_rate=0.001,
        embedding_dim=config["embedding-dim"],
        dataset_path=config["dataset-path"],
        test_fraction=config["test-fraction"],
        device=config["device"],
        threads=config.get("torch-threads", 1),
        capture_confusion=True,
    )
    result = fit_reference(args)
    print("FEDACM_METRICS " + json.dumps({"phase": "fit", "round": 1, "metrics": {"aggregation_failures": 0}}))
    result = {f"cen_{key}": value for key, value in result.items()}
    result["evaluation_failures"] = 0
    print("FEDACM_METRICS " + json.dumps({"phase": "eval", "round": 1, "metrics": result}))
    print("FEDACM_DONE " + json.dumps({"rounds": 1, "seconds": time.perf_counter() - started}))


def main() -> int:
    parser = argparse.ArgumentParser(description="Centralized static upper bound (Table 10)")
    parser.add_argument("--dataset", choices=VALID_DATASETS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--dataset-path", help="path to a prepared dataset directory")
    parser.add_argument("--prepared-dir", type=Path, default=REPO_ROOT / "datasets" / "prepared")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    summary = fit_reference(args)
    print(json.dumps({"dataset": args.dataset, "seed": args.seed, "epochs": args.epochs, **summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
