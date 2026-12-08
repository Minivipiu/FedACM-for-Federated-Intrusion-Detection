#!/usr/bin/env python3
"""Run any FedACM experiment, baseline, ablation, or control in-process via Flower 1.45.0.

Uses the exact production ``ClientApp`` and ``ServerApp`` over a deterministic
in-process Flower ``Grid`` (``LocalGrid``), matching the execution transport
used for the predictive campaign in the manuscript (and bit-identical
to SuperLink + Ray runs).

Examples
--------
Run FedACM on RT-IoT2022 (seed 42) with its archived validation-selected hyperparameter::

    python scripts/run_experiment.py --dataset rtiot22 --arm full --seed 42 --use-tuned

Run FedACM Simple or FedAvg + NCM on X-IIoTID (seed 42)::

    python scripts/run_experiment.py --dataset xiiotid --arm simple --seed 42 --use-tuned
    python scripts/run_experiment.py --dataset xiiotid --arm ncm --seed 42 --use-tuned

Quick smoke run (1 stage, 1 round, 2 clients, capped samples)::

    python scripts/run_experiment.py --dataset rtiot22 --arm full --seed 42 \
        --override num-stages=1 rounds-per-stage=1 local-epochs=1 \
                   min-available-clients=2 max-train-samples-per-client=64 \
                   max-test-samples-per-client=64

List every planned run in the frozen matrix for one dataset and seed::

    python scripts/run_experiment.py --dataset xiiotid --block all --seeds 42 --use-tuned --dry-run
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
import tomllib
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

from experiment_matrix import (
    PATCHES,
    SEEDS,
    final_matrix,
    load_archived_winners,
    settings,
    tune_matrix,
)
from fcl_suite import DATASETS, PREPARED_ROOT, REPO_ROOT, Experiment, parse_log

_loaded_dataset = None


class LocalGrid:
    """Deterministic in-process Flower Grid running production ClientApp handlers."""

    def __init__(self, client_app, config: dict[str, Any], dataset_task):
        from flwr.app import Context, RecordDict

        self.client_app = client_app
        self.dataset_task = dataset_task
        self.stage = None
        self.contexts = {
            client + 1: Context(
                1,
                client + 1,
                {"partition-id": client, "num-partitions": config["min-available-clients"]},
                RecordDict(),
                config,
            )
            for client in range(config["min-available-clients"])
        }

    def get_node_ids(self):
        return self.contexts.keys()

    def send_and_receive(self, messages, timeout=None):
        replies = []
        for message in messages:
            stage = message.content.config_records["config"]["stage"]
            if stage != self.stage:
                self.dataset_task.partition_cache.clear()
                self.stage = stage
            replies.append(self.client_app(message, self.contexts[message.metadata.dst_node_id]))
        return replies


def run_local(dataset: str, config: dict[str, Any]) -> float:
    global _loaded_dataset
    from flwr.app import Context, RecordDict
    from flwr.supercore.task_identity import TaskIdentity

    if _loaded_dataset is None:
        sys.path.insert(0, str(DATASETS[dataset].app_dir))
        _loaded_dataset = dataset
    elif _loaded_dataset != dataset:
        raise ValueError("A worker process loads a single dataset application")

    from fedacm_ids import task
    from fedacm_ids.client_app import app as client_app
    from fedacm_ids.server_app import main as server_main

    dataset_key = (config["dataset-path"], config["seed"])
    if getattr(task, "_campaign_dataset_key", None) != dataset_key:
        task.dataset_cache.clear()
        task._campaign_dataset_key = dataset_key

    context = Context(1, 0, {}, RecordDict(), config)
    TaskIdentity.run_id, TaskIdentity.node_id, TaskIdentity.task_id = 1, 0, 1
    started = time.perf_counter()
    if config.get("method") == "centralized-static":
        from centralized_upper_bound import train_reference

        train_reference(dataset, config)
    else:
        server_main(LocalGrid(client_app, config, task), context)
    return time.perf_counter() - started


def app_config(dataset: str) -> dict[str, Any]:
    source = DATASETS[dataset].app_dir / "pyproject.toml"
    with source.open("rb") as stream:
        return tomllib.load(stream)["tool"]["flwr"]["app"]["config"]


def complete_config(dataset: str, overrides: dict[str, Any]) -> dict[str, Any]:
    return {**app_config(dataset), **overrides}


def fingerprint(dataset: str) -> str:
    source = DATASETS[dataset].app_dir
    files = [source / "pyproject.toml", *sorted((source / "fedacm_ids").glob("*.py"))]
    files.extend([Path(__file__), Path(__file__).with_name("centralized_upper_bound.py")])
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def execute(
    dataset: str,
    label: str,
    output_dir: Path,
    overrides: dict[str, Any],
    *,
    force: bool = False,
) -> dict[str, Any]:
    spec = replace(DATASETS[dataset], results_dir=Path(output_dir))
    config = complete_config(dataset, overrides)
    exp = Experiment(
        spec, "run", label, config["method"], config["seed"], config["min-available-clients"], extra=config
    )
    exp.log_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = Path(config["dataset-path"]) / "metadata.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Prepared dataset manifest not found: {manifest}. "
            "Run data_preparation/prepare_datasets.py first or pass --prepared-dir / --dataset-path."
        )
    environment = {name: version(name) for name in ("flwr", "torch", "numpy", "scikit-learn", "pandas")}
    metadata = {
        "run_config": config,
        "transport": "Flower ClientApp and ServerApp in-process",
        "dataset_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "code_sha256": fingerprint(dataset),
        "versions": environment,
    }
    line = "[runner-config] " + json.dumps(metadata, sort_keys=True)
    if not force:
        record = parse_log(exp)
        if record.get("complete"):
            with exp.log_path.open(encoding="utf-8") as stream:
                if stream.readline().rstrip() == line:
                    return record

    partial = exp.log_path.with_suffix(".partial")
    with partial.open("w", buffering=1, encoding="utf-8") as stream, contextlib.redirect_stdout(stream):
        print(line)
        elapsed = run_local(dataset, config)
        print(f"[runner-seconds] {elapsed:.6f}")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(partial, exp.log_path)
    parsed = parse_log(exp)
    if not parsed.get("complete"):
        raise RuntimeError(f"Incomplete experiment in {exp.log_path}")
    return parsed


def _parse_overrides(items: list[str] | None) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Expected key=value override, got: {item!r}")
        key, raw = item.split("=", 1)
        try:
            parsed[key] = tomllib.loads("v=" + raw)["v"]
        except tomllib.TOMLDecodeError:
            parsed[key] = raw
    return parsed


def main() -> int:
    all_arms = sorted(
        set(PATCHES) | {"fedacm", "fedavg", "fedprox", "fedproto", "fedprok", "lwf", "ewc", "local-finetuning", "centralized-static"}
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--arm", choices=all_arms, default="full", help="method/control arm for single-run mode")
    parser.add_argument("--seed", type=int, default=42, help="random seed for single-run mode")
    parser.add_argument("--profile", choices=("test", "validation", "stage1"), default="test")
    parser.add_argument(
        "--block",
        help="run a frozen matrix block instead of a single arm (e.g. 'tune', 'main', 'ablation', 'rounds', 'alpha', 'all')",
    )
    parser.add_argument("--seeds", nargs="+", type=int, help="seeds for --block mode (default: S15)")
    parser.add_argument("--use-tuned", action="store_true", help="apply archived validation winners from artifacts/configs/tuning_selections.json")
    parser.add_argument("--config-json", type=Path, help="run directly from a JSON dict of config overrides")
    parser.add_argument("--dataset-path", type=Path, help="override prepared dataset directory path")
    parser.add_argument("--prepared-dir", type=Path, default=PREPARED_ROOT, help="root of prepared datasets")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "local_runs")
    parser.add_argument("--label", help="custom log stem label for single-run mode")
    parser.add_argument("--override", nargs="*", help="additional key=value overrides (TOML syntax)")
    parser.add_argument("--force", action="store_true", help="re-execute even if a matching complete log exists")
    parser.add_argument("--dry-run", action="store_true", help="print planned configurations and exit")
    args = parser.parse_args()

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    extra_overrides = _parse_overrides(args.override)
    winners_all = load_archived_winners() if args.use_tuned else {}
    winners_ds = winners_all.get(args.dataset, {})

    jobs: list[tuple[str, dict[str, Any]]] = []
    if args.config_json is not None:
        cfg = json.loads(args.config_json.read_text(encoding="utf-8")) | extra_overrides
        if args.dataset_path is not None:
            cfg["dataset-path"] = str(args.dataset_path.resolve())
        jobs.append((args.label or args.config_json.stem, cfg))
    elif args.block is not None:
        seeds = tuple(args.seeds) if args.seeds else SEEDS
        if args.block == "tune":
            jobs = list(tune_matrix(args.dataset, seeds, prepared_root=args.prepared_dir))
        else:
            all_jobs = list(final_matrix(args.dataset, seeds, app_config(args.dataset), winners_ds, prepared_root=args.prepared_dir))
            if args.block == "all":
                jobs = all_jobs
            else:
                jobs = [(lbl, cfg) for lbl, cfg in all_jobs if lbl.startswith(f"{args.block}__") or lbl.startswith(f"{args.block}-")]
        jobs = [(lbl, cfg | extra_overrides) for lbl, cfg in jobs]
    else:
        cfg = settings(
            args.dataset,
            args.seed,
            args.arm,
            best=winners_ds.get(args.seed) if args.use_tuned else None,
            profile=args.profile,
            prepared_root=args.prepared_dir,
        )
        if args.dataset_path is not None:
            cfg["dataset-path"] = str(args.dataset_path.resolve())
        cfg |= extra_overrides
        label = args.label or f"single__{args.arm}__seed{args.seed}"
        jobs.append((label, cfg))

    if not jobs:
        print(f"No jobs matched dataset={args.dataset} block={args.block}", file=sys.stderr)
        return 1

    if args.dry_run:
        for label, cfg in jobs:
            print(f"{args.dataset}/{label}: {json.dumps(cfg, sort_keys=True)}")
        print(f"Total planned runs: {len(jobs)}")
        return 0

    for label, cfg in jobs:
        row = execute(args.dataset, label, args.output_dir / args.dataset, cfg, force=args.force)
        print(
            f"{args.dataset}/{row['label']}: "
            f"global_macro_f1={row.get('cen_macro_f1'):.6f} "
            f"global_forgetting={row.get('cen_mean_forgetting'):.6f} "
            f"elapsed={row.get('process_wall_seconds'):.2f}s "
            f"log={row.get('log_path')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
