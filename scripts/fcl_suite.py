#!/usr/bin/env python3
"""Flower 1.45.0 SuperLink + Ray launcher and log parser for FedACM suites.

Run from the repository root, e.g.::

    python scripts/fcl_suite.py --dataset rtiot22 --suite main \
        --methods fedacm fedavg --seeds 42 --cpu-optimized \
        --output-dir outputs/runs/pilot
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
PREPARED_ROOT = REPO_ROOT / "datasets" / "prepared"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    app_dir: Path
    results_dir: Path
    default_fedacm_extra: dict[str, Any]

    @property
    def log_dir(self) -> Path:
        return self.results_dir / "logs"

    @property
    def table_dir(self) -> Path:
        return self.results_dir / "tables"

    @property
    def report_path(self) -> Path:
        return self.results_dir / f"{self.name}_report.md"


DATASETS: dict[str, DatasetSpec] = {
    "edgeiiot": DatasetSpec(
        name="edgeiiot",
        app_dir=REPO_ROOT / "fedacm_edgeiiot",
        results_dir=REPO_ROOT / "outputs" / "runs" / "edgeiiot",
        default_fedacm_extra={
            "prototype-extraction": "global",
            "raca-beta": 0.25,
            "raca-gamma": 0.10,
            "raca-delta": 0.02,
            "fedprox-mu": 0.01,
        },
    ),
    "rtiot22": DatasetSpec(
        name="rtiot22",
        app_dir=REPO_ROOT / "fedacm_rtiot22",
        results_dir=REPO_ROOT / "outputs" / "runs" / "rtiot22",
        default_fedacm_extra={
            "prototype-extraction": "global",
            "raca-beta": 1.0,
            "raca-gamma": 1.0,
            "raca-delta": 0.1,
            "fedprox-mu": 0.0025,
        },
    ),
    "xiiotid": DatasetSpec(
        name="xiiotid",
        app_dir=REPO_ROOT / "fedacm_xiiotid",
        results_dir=REPO_ROOT / "outputs" / "runs" / "xiiotid",
        default_fedacm_extra={
            "prototype-extraction": "global",
            "raca-beta": 1.0,
            "raca-gamma": 1.0,
            "raca-delta": 0.1,
            "fedprox-mu": 0.01,
        },
    ),
}

DEFAULT_SEEDS = [42]
MAIN_METHODS = [
    "fedavg",
    "fedprox",
    "fedproto",
    "fedprok",
    "local-finetuning",
    "lwf",
    "ewc",
    "fedacm",
]
ABLATIONS = [
    "ablate-raca",
    "ablate-kd",
    "ablate-proto",
    "ablate-margin",
    "ablate-fedprox",
    "ablate-drift",
    "ablate-memory",
    "ablate-prototype-inference",
    "ablate-uncertainty",
    "ablate-dispersion",
    "ablate-temporal",
    "ablate-model-aggregation",
]
SCALABILITY_CLIENTS = [10, 50, 100, 200]

SUMMARY_METRICS = [
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_precision",
    "macro_recall",
    "new_class_f1",
    "old_class_f1",
    "mean_forgetting",
    "cen_accuracy",
    "cen_macro_f1",
    "cen_weighted_f1",
    "cen_macro_precision",
    "cen_macro_recall",
    "cen_new_class_f1",
    "cen_old_class_f1",
    "cen_mean_forgetting",
    "wall_seconds",
    "process_wall_seconds",
    "cumulative_fit_seconds",
    "cumulative_reextract_seconds",
    "cumulative_evaluate_seconds",
    "total_algo_seconds",
    "mean_round_algo_seconds",
    "cumulative_comm_bytes",
    "cumulative_downlink_bytes",
    "cumulative_uplink_bytes",
    "mean_round_comm_bytes",
    "model_payload_bytes",
    "memory_payload_bytes",
    "memory_size",
]

ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
LOG_PREFIX_RE = re.compile(r"^\s*(?:INFO|WARNING|ERROR)\s*:?\s*")
RUN_CONFIG_PREFIX = "[runner-config] "
RUN_ID_PREFIX = "[flower-run-id] "
FAB_HASH_PREFIX = "[flower-fab-hash] "
METRICS_PREFIX = "FEDACM_METRICS "
DONE_PREFIX = "FEDACM_DONE "


@dataclass(frozen=True)
class Experiment:
    spec: DatasetSpec
    suite: str
    label: str
    method: str
    seed: int
    clients: int = 10
    ablation: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def log_path(self) -> Path:
        return self.spec.log_dir / f"{self.label}.log"

    def run_config(self) -> str:
        cfg: dict[str, Any] = {
            "method": self.method,
            "seed": self.seed,
            "min-available-clients": self.clients,
            "empty-client-fallback": False,
            "max-train-samples-per-client": 0,
            "max-test-samples-per-client": 0,
        }
        cfg.update(default_method_extra(self.spec, self.method))
        cfg.update(self.extra)
        parts: list[str] = []
        for key, value in cfg.items():
            if isinstance(value, str):
                parts.append(f"{key}={json.dumps(value, ensure_ascii=False)}")
            elif isinstance(value, bool):
                parts.append(f"{key}={'true' if value else 'false'}")
            else:
                parts.append(f"{key}={value}")
        return " ".join(parts)


def default_method_extra(spec: DatasetSpec, method: str) -> dict[str, Any]:
    if method == "fedacm":
        return dict(spec.default_fedacm_extra)
    if method == "fedprox":
        return {"fedprox-mu": 0.01}
    if method == "lwf":
        return {"lambda-kd": 0.1}
    if method == "ewc":
        return {"ewc-lambda": 0.05}
    return {}


def parse_seeds(value: str) -> list[int]:
    seeds = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not seeds:
        raise ValueError("At least one seed is required")
    return list(dict.fromkeys(seeds))


def parse_clients(value: str) -> list[int]:
    clients = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not clients:
        raise ValueError("At least one client count is required")
    return list(dict.fromkeys(clients))


def experiments_for_suite(
    spec: DatasetSpec,
    suite: str,
    seeds: list[int],
    scalability_clients: list[int],
) -> list[Experiment]:
    experiments: list[Experiment] = []
    if suite in {"main", "all"}:
        for method in MAIN_METHODS:
            for seed in seeds:
                experiments.append(
                    Experiment(
                        spec=spec,
                        suite="main",
                        label=f"main__{method}__seed{seed}",
                        method=method,
                        seed=seed,
                    )
                )
    if suite in {"scalability", "all"}:
        for method in MAIN_METHODS:
            for clients in scalability_clients:
                for seed in seeds:
                    experiments.append(
                        Experiment(
                            spec=spec,
                            suite="scalability",
                            label=f"scalability__{method}__clients{clients}__seed{seed}",
                            method=method,
                            seed=seed,
                            clients=clients,
                        )
                    )
    if suite in {"ablations", "all"}:
        for ablation in ABLATIONS:
            for seed in seeds:
                experiments.append(
                    Experiment(
                        spec=spec,
                        suite="ablation",
                        label=f"ablation__{ablation.replace('-', '_')}__seed{seed}",
                        method="fedacm",
                        seed=seed,
                        ablation=ablation,
                        extra={ablation: True},
                    )
                )
    return experiments


def clean_line(line: str) -> str:
    line = ANSI_RE.sub("", line.rstrip("\n"))
    line = LOG_PREFIX_RE.sub("", line)
    return line


def extract_history_dict(lines: list[str], marker: str) -> dict[str, Any]:
    start_idx = None
    for idx, line in enumerate(lines):
        if marker in line:
            start_idx = idx + 1
            break
    if start_idx is None:
        return {}

    buf: list[str] = []
    depth = 0
    started = False
    for raw in lines[start_idx:]:
        line = clean_line(raw)
        if not started:
            if "{" not in line:
                continue
            started = True
        buf.append(line.strip())
        depth += line.count("{") - line.count("}")
        if started and depth <= 0:
            text = "\n".join(buf)
            try:
                return ast.literal_eval(text)
            except (SyntaxError, ValueError):
                return {}
    return {}


def final_value(history: dict[str, Any], key: str) -> Any:
    values = history.get(key)
    if not values:
        return None
    try:
        return values[-1][1]
    except (TypeError, IndexError):
        return None


def as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_log(exp: Experiment) -> dict[str, Any]:
    if not exp.log_path.exists():
        return {}
    lines = exp.log_path.read_text(errors="replace").splitlines()
    fit = extract_history_dict(lines, "History (metrics, distributed, fit)")
    evaluate = extract_history_dict(lines, "History (metrics, distributed, evaluate)")
    modern_rounds: dict[str, set[int]] = {"fit": set(), "eval": set()}
    damaged_log = False
    expected_rounds = None
    row: dict[str, Any] = {
        "dataset": exp.spec.name,
        "suite": exp.suite,
        "label": exp.label,
        "method": exp.method,
        "seed": exp.seed,
        "clients": exp.clients,
        "ablation": exp.ablation,
        "log_path": str(exp.log_path.relative_to(REPO_ROOT) if exp.log_path.is_relative_to(REPO_ROOT) else exp.log_path),
        "complete": False,
    }
    for line in lines:
        clean = clean_line(line)
        match = re.search(r"Run finished\s+(\d+)\s+round\(s\)\s+in\s+([0-9.]+)s", clean)
        if match:
            row["rounds_finished"] = int(match.group(1))
            row["wall_seconds"] = float(match.group(2))
        if clean.startswith("[runner-seconds] "):
            row["process_wall_seconds"] = as_float(clean.removeprefix("[runner-seconds] "))
        if clean.startswith(RUN_ID_PREFIX):
            row["flower_run_id"] = clean.removeprefix(RUN_ID_PREFIX)
        if clean.startswith(FAB_HASH_PREFIX):
            row["flower_fab_hash"] = clean.removeprefix(FAB_HASH_PREFIX)
        if clean.startswith(METRICS_PREFIX):
            try:
                event = json.loads(clean.removeprefix(METRICS_PREFIX))
            except json.JSONDecodeError:
                damaged_log = True
                continue
            phase, round_number, metrics = event["phase"], event["round"], event["metrics"]
            modern_rounds[phase].add(round_number)
            if phase == "fit":
                target = fit
                failure_count = metrics.get("aggregation_failures")
            else:
                target = evaluate
                failure_count = metrics.get("evaluation_failures")
                if "cen_macro_f1" not in metrics:
                    row["failed_round"] = True
            if failure_count != 0:
                row["failed_round"] = True
            for key, value in metrics.items():
                target.setdefault(key, []).append((round_number, value))
        if clean.startswith(DONE_PREFIX):
            try:
                done = json.loads(clean.removeprefix(DONE_PREFIX))
            except json.JSONDecodeError:
                damaged_log = True
                continue
            expected_rounds = row["rounds_finished"] = done["rounds"]
            row["wall_seconds"] = done["seconds"]
        if clean.startswith("[flower-status] "):
            row["flower_status"] = clean.removeprefix("[flower-status] ")

    for key in fit:
        row[f"fit_{key}"] = final_value(fit, key)
    for key in evaluate:
        row[f"eval_{key}"] = final_value(evaluate, key)

    convenience = {
        "accuracy": ("eval", "accuracy"),
        "macro_f1": ("eval", "macro_f1"),
        "weighted_f1": ("eval", "weighted_f1"),
        "macro_precision": ("eval", "macro_precision"),
        "macro_recall": ("eval", "macro_recall"),
        "mean_forgetting": ("eval", "mean_forgetting"),
        "new_class_f1": ("eval", "new_class_f1"),
        "old_class_f1": ("eval", "old_class_f1"),
        "cen_accuracy": ("eval", "cen_accuracy"),
        "cen_macro_f1": ("eval", "cen_macro_f1"),
        "cen_weighted_f1": ("eval", "cen_weighted_f1"),
        "cen_macro_precision": ("eval", "cen_macro_precision"),
        "cen_macro_recall": ("eval", "cen_macro_recall"),
        "cen_new_class_f1": ("eval", "cen_new_class_f1"),
        "cen_old_class_f1": ("eval", "cen_old_class_f1"),
        "cen_mean_forgetting": ("eval", "cen_mean_forgetting"),
        "memory_size": ("eval", "memory_size"),
        "memory_classes_available": ("eval", "memory_classes_available"),
        "known_classes": ("eval", "known_classes"),
        "aggregation_failures": ("fit", "aggregation_failures"),
        "evaluation_failures": ("eval", "evaluation_failures"),
        "fit_seconds": ("fit", "fit_seconds"),
        "evaluate_seconds": ("eval", "evaluate_seconds"),
        "cumulative_fit_seconds": ("fit", "cumulative_fit_seconds"),
        "cumulative_reextract_seconds": ("fit", "cumulative_reextract_seconds"),
        "reextract_seconds": ("fit", "reextract_seconds"),
        "reextract_clients": ("fit", "reextract_clients"),
        "reextract_downlink_bytes": ("fit", "reextract_downlink_bytes"),
        "reextract_uplink_bytes": ("fit", "reextract_uplink_bytes"),
        "cumulative_evaluate_seconds": ("eval", "cumulative_evaluate_seconds"),
        "cumulative_comm_bytes": ("eval", "cumulative_comm_bytes"),
        "cumulative_downlink_bytes": ("eval", "cumulative_downlink_bytes"),
        "cumulative_uplink_bytes": ("eval", "cumulative_uplink_bytes"),
        "fit_comm_bytes": ("fit", "fit_comm_bytes"),
        "fit_downlink_bytes": ("fit", "fit_downlink_bytes"),
        "fit_uplink_bytes": ("fit", "fit_uplink_bytes"),
        "evaluate_downlink_bytes": ("eval", "evaluate_downlink_bytes"),
        "model_payload_bytes": ("fit", "model_payload_bytes"),
        "memory_payload_bytes": ("fit", "memory_payload_bytes"),
    }
    for out_key, (prefix, key) in convenience.items():
        row[out_key] = row.get(f"{prefix}_{key}")

    is_modern = bool(row.get("flower_run_id")) or any(modern_rounds.values()) or expected_rounds is not None
    if not is_modern:
        expected_rounds = int(exp.extra.get("num-stages", 5)) * int(exp.extra.get("rounds-per-stage", 2))
    divisor = expected_rounds or row.get("rounds_finished") or 1
    fit_seconds = as_float(row.get("cumulative_fit_seconds"))
    eval_seconds = as_float(row.get("cumulative_evaluate_seconds"))
    if fit_seconds is not None and eval_seconds is not None:
        row["total_algo_seconds"] = fit_seconds + (row["cumulative_reextract_seconds"] or 0.0) + eval_seconds
        row["mean_round_algo_seconds"] = row["total_algo_seconds"] / divisor

    comm = as_float(row.get("cumulative_comm_bytes"))
    if comm is not None:
        row["mean_round_comm_bytes"] = comm / divisor

    row["complete"] = (
        bool(expected_rounds)
        and row.get("rounds_finished") == expected_rounds
        and as_float(row.get("aggregation_failures")) == 0.0
        and as_float(row.get("evaluation_failures")) == 0.0
    )
    if is_modern:
        expected = set(range(1, (expected_rounds or 0) + 1))
        row["complete"] = (
            row["complete"]
            and not damaged_log
            and not row.get("failed_round")
            and all(rounds == expected for rounds in modern_rounds.values())
            and (not row.get("flower_run_id") or row.get("flower_status") == "finished:completed")
        )
    return row


def flower_command(*args: str) -> list[str]:
    return [sys.executable, "-c", "from flwr.cli.app import app; app()", *args]


def flower_json(env: dict[str, str], *args: str, cwd: Path | None = None) -> dict:
    result = subprocess.run(
        flower_command(*args, "--format", "json"), cwd=cwd, env=env,
        capture_output=True, text=True, timeout=90,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    data = json.loads(result.stdout)
    if not data.get("success"):
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return data


def run_info(run_id: str, connection: str, env: dict[str, str]) -> dict[str, Any]:
    rows = flower_json(env, "list", connection, "--run-id", run_id)["runs"]
    for row in rows:
        if row["run-id"] == run_id:
            return row
    raise RuntimeError(f"Flower run {run_id} was not found on SuperLink '{connection}'.")


def should_echo(clean: str) -> bool:
    interesting = (
        "[ROUND",
        "[SUMMARY]",
        "Run finished",
        "Strategy ready",
        "FEDACM_DONE",
        "[FedACM] Client",
        "ERROR",
        "ClientAppException",
        "RuntimeError",
        "RuntimeEnvSetupError",
    )
    return any(token in clean for token in interesting)


def run_experiment(
    exp: Experiment,
    *,
    connection: str,
    federation_options: list[str],
    env: dict[str, str],
    versions: dict[str, str],
    force: bool = False,
    stream: bool = True,
    code_sha256: str | None = None,
) -> bool:
    exp.spec.log_dir.mkdir(parents=True, exist_ok=True)
    federation_config = " ".join([f"num-supernodes={exp.clients}", *federation_options])
    run_config = exp.run_config()
    manifest = Path(exp.extra["dataset-path"]) / "metadata.json"
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else None
    recorded_inputs = {
        "versions": versions,
        "run_config": run_config,
        "dataset_manifest_sha256": manifest_hash,
        "federation_config": federation_config,
        "connection": connection,
        "flower_home": env.get("FLWR_HOME"),
        "flower_port": env.get("FLWR_LOCAL_SUPERLINK_HTTP_API_PORT"),
    }
    if code_sha256 is not None:
        recorded_inputs["code_sha256"] = code_sha256
    recorded_config = json.dumps(recorded_inputs, sort_keys=True)
    previous = {} if force else parse_log(exp)
    run_id = previous.get("flower_run_id")
    if run_id or previous.get("complete"):
        with exp.log_path.open(encoding="utf-8") as previous_log:
            previous_config = previous_log.readline().strip()
        if previous_config != RUN_CONFIG_PREFIX + recorded_config:
            raise ValueError(f"{exp.log_path} has a different run configuration. Use a separate --output-dir or --force.")
        if previous.get("complete"):
            print(f"[skip] {exp.spec.name}:{exp.label} already complete")
            return True
    if run_id:
        status = run_info(run_id, connection, env)["status"]
        if status in {"finished:failed", "finished:stopped"} or (
            previous.get("flower_status") == "finished:completed" and previous.get("failed_round")
        ):
            run_id = None

    started = None
    if not run_id:
        started = time.perf_counter()
        submitted = flower_json(
            env, "run", ".", connection, "--run-config", run_config,
            "--federation-config", federation_config, cwd=exp.spec.app_dir,
        )
        run_id = submitted["run-id"]
        print(f"[run] {exp.spec.name}:{exp.label} Flower run {run_id}")
    else:
        print(f"[resume] {exp.spec.name}:{exp.label} Flower run {run_id}")

    with exp.log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        log_file.write(RUN_CONFIG_PREFIX + recorded_config + "\n")
        log_file.write(RUN_ID_PREFIX + run_id + "\n")
        with subprocess.Popen(
            flower_command("log", run_id, connection, "--stream"),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                log_file.write(line)
                if stream:
                    clean = clean_line(line)
                    if should_echo(clean):
                        print(clean)
            rc = proc.wait()
        if started is not None:
            log_file.write(f"\n[runner-seconds] {time.perf_counter() - started:.6f}\n")
        elif previous.get("process_wall_seconds") is not None:
            log_file.write(f"\n[runner-seconds] {previous['process_wall_seconds']:.6f}\n")
        info = run_info(run_id, connection, env)
        status = info["status"]
        log_file.write("\n" + FAB_HASH_PREFIX + info["fab-hash"] + "\n")
        log_file.write(f"\n[flower-status] {status}\n")
    complete = rc == 0 and status == "finished:completed" and bool(parse_log(exp).get("complete"))
    print(f"[done] {exp.spec.name}:{exp.label} {'complete' if complete else status + ' (check log)'}")
    return complete


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, Any]], group_keys: list[str], metrics: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        if not row.get("complete"):
            continue
        key = tuple(row.get(k) for k in group_keys)
        groups.setdefault(key, []).append(row)

    summary: list[dict[str, Any]] = []
    for key, items in sorted(groups.items(), key=lambda pair: pair[0]):
        out = {group_keys[idx]: key[idx] for idx in range(len(group_keys))}
        out["n"] = len(items)
        for metric in metrics:
            nums = [value for value in (as_float(item.get(metric)) for item in items) if value is not None]
            if not nums:
                continue
            out[f"{metric}_mean"] = statistics.fmean(nums)
            out[f"{metric}_std"] = statistics.stdev(nums) if len(nums) > 1 else 0.0
        summary.append(out)
    return summary


def build_tables(
    spec: DatasetSpec,
    seeds: list[int],
    scalability_clients: list[int],
    overrides: dict[str, Any],
) -> list[dict[str, Any]]:
    spec.table_dir.mkdir(parents=True, exist_ok=True)
    exps = [
        replace(exp, extra={**exp.extra, **overrides})
        for exp in experiments_for_suite(spec, "all", seeds, scalability_clients)
    ]
    rows = [row for row in (parse_log(exp) for exp in exps) if row]

    main_rows = [row for row in rows if row["suite"] == "main"]
    scalability_rows = [
        row for row in rows
        if row["suite"] == "scalability"
        or (row["suite"] == "main" and row["clients"] == 10 and 10 not in scalability_clients)
    ]
    ablation_rows = [row for row in rows if row["suite"] == "ablation"]
    ablation_baseline_rows = []
    for row in rows:
        if row["suite"] == "main" and row["method"] == "fedacm":
            baseline = dict(row)
            baseline["suite"] = "ablation"
            baseline["ablation"] = "fedacm-full"
            ablation_baseline_rows.append(baseline)

    tables = {
        "all_runs_final_metrics.csv": rows,
        "main_by_run.csv": main_rows,
        "scalability_by_run.csv": scalability_rows,
        "ablations_by_run.csv": ablation_baseline_rows + ablation_rows,
        "main_summary_by_method.csv": summarize(main_rows, ["method"], SUMMARY_METRICS),
        "scalability_summary.csv": summarize(scalability_rows, ["method", "clients"], SUMMARY_METRICS),
        "ablations_summary.csv": summarize(ablation_baseline_rows + ablation_rows, ["ablation"], SUMMARY_METRICS),
    }
    for name, table_rows in tables.items():
        write_csv(spec.table_dir / name, table_rows)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Run and parse FedACM/FCL Flower 1.45.0 simulations.")
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--suite", choices=["main", "scalability", "ablations", "all"], default="main")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--scalability-clients", default=",".join(str(client) for client in SCALABILITY_CLIENTS))
    parser.add_argument("--dataset-path", type=Path, help="use a specific prepared directory")
    parser.add_argument("--prepared-dir", type=Path, default=PREPARED_ROOT, help="root of prepared datasets")
    parser.add_argument("--output-dir", type=Path, help="parent directory for logs and summary CSVs")
    parser.add_argument("--methods", nargs="+", choices=MAIN_METHODS, help="run only selected methods")
    parser.add_argument("--run-config", action="append", help="additional Flower overrides, e.g. rounds-per-stage=5")
    parser.add_argument("--superlink", default="local", help="Flower SuperLink connection (default: local)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cpu-optimized", action="store_true", help="CPU preset (device=cpu, 1 thread/client, 1 CPU/client)")
    parser.add_argument("--gpu-fraction", type=float, help="Ray GPU allocation per CUDA client (default: 0.25)")
    parser.add_argument("--client-cpus", type=int, help="CPU slots per Ray client")
    parser.add_argument("--threads", type=int, help="PyTorch threads per app and default BLAS threads")
    parser.add_argument("--jobs", type=int, default=1, help="number of independent CPU simulations in parallel")
    parser.add_argument("--force", action="store_true", help="rerun even if a complete log exists")
    parser.add_argument("--parse-only", action="store_true", help="only parse existing logs and write CSVs")
    parser.add_argument("--dry-run", action="store_true", help="print planned experiments without running")
    args = parser.parse_args()

    spec = DATASETS[args.dataset]
    digest = hashlib.sha256()
    for path in (spec.app_dir / "pyproject.toml", *sorted((spec.app_dir / "fedacm_ids").glob("*.py"))):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    code_sha256 = digest.hexdigest()

    if args.cpu_optimized:
        if args.device == "cuda":
            parser.error("--cpu-optimized is for CPU simulations.")
        args.device = "cpu"
        if args.threads is None:
            args.threads = 1
        if args.client_cpus is None:
            args.client_cpus = 1
    if args.output_dir is not None:
        spec = replace(spec, results_dir=args.output_dir.resolve() / spec.name)

    seeds = parse_seeds(args.seeds)
    scalability_clients = parse_clients(args.scalability_clients)
    experiments = experiments_for_suite(spec, args.suite, seeds, scalability_clients)
    if args.methods:
        experiments = [exp for exp in experiments if exp.method in args.methods]
    overrides: dict[str, Any] = {}
    if args.run_config:
        from flwr.common.config import parse_config_args

        overrides = parse_config_args(args.run_config)
        forbidden = {"method", "seed", "min-available-clients", "device", "torch-threads", "dataset-path"} & overrides.keys()
        if forbidden:
            parser.error(f"Use the CLI flags for {', '.join(sorted(forbidden))}.")
    if args.threads is not None:
        if args.threads < 1:
            parser.error("--threads must be positive.")
        overrides["torch-threads"] = args.threads
    if args.device != "auto":
        overrides["device"] = args.device

    paths = set()
    configured = []
    for exp in experiments:
        extra = {**exp.extra, **overrides}
        profile = extra.get("evaluation-split", "test")
        path = (args.dataset_path or args.prepared_dir / spec.name / f"seed-{exp.seed}" / profile).resolve()
        paths.add(path)
        configured.append(replace(exp, extra={**extra, "dataset-path": str(path)}))
    experiments = configured

    if args.dry_run:
        for exp in experiments:
            print(f"{exp.spec.name}:{exp.label}: {exp.run_config()}")
        return 0

    completed = True
    if not args.parse_only:
        for path in sorted(paths):
            if not path.exists() or (path.is_dir() and not (path / "metadata.json").is_file()):
                parser.error(
                    f"Missing dataset {path}. Run data_preparation/prepare_datasets.py for the requested seeds and profiles."
                )
        if args.jobs < 1 or (args.jobs > 1 and args.device != "cpu"):
            parser.error("--jobs must be positive. Multiple jobs require --device cpu.")
        if args.client_cpus is not None and args.client_cpus < 1:
            parser.error("--client-cpus must be positive.")
        if args.gpu_fraction is not None and (args.device != "cuda" or not 0 < args.gpu_fraction <= 1):
            parser.error("--gpu-fraction requires --device cuda and a number in (0, 1].")
        versions = {name: version(name) for name in ("flwr", "ray", "torch", "numpy", "pandas", "scikit-learn")}
        versions["python"] = platform.python_version()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), env.get("PATH", os.defpath)))
        env.setdefault("FLWR_HOME", str(REPO_ROOT / ".flwr"))
        env.setdefault("FLWR_LOCAL_SUPERLINK_HTTP_API_PORT", "39145")
        env.setdefault("FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION", "1")
        if args.threads is not None:
            for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                env.setdefault(variable, str(args.threads))
        client_cpus = args.client_cpus or 2
        gpu_fraction = (args.gpu_fraction or 0.25) if args.device == "cuda" else 0.0
        cpu_budget = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        cpus_per_job = cpu_budget // args.jobs
        if cpus_per_job < client_cpus:
            parser.error("Not enough CPU slots per job. Reduce --jobs or --client-cpus.")

        flower_json(env, "list", args.superlink)

        def execute(exp: Experiment) -> bool:
            federation_options = [
                f"client-resources-num-cpus={client_cpus}",
                f"client-resources-num-gpus={gpu_fraction}",
                f"init-args-num-cpus={min(cpus_per_job, exp.clients * client_cpus)}",
            ]
            if args.device == "cpu":
                federation_options.append("init-args-num-gpus=0")
            return run_experiment(
                exp, connection=args.superlink, federation_options=federation_options, env=env,
                versions=versions, force=args.force, stream=args.jobs == 1, code_sha256=code_sha256,
            )

        if args.jobs == 1:
            completed = all(execute(exp) for exp in experiments)
        else:
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                completed = all(list(pool.map(execute, experiments)))

    rows = build_tables(spec, seeds, scalability_clients, overrides)
    print(f"[tables] {spec.name}: wrote {len(rows)} parsed rows under {spec.table_dir}")
    return 0 if completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
