"""Frozen experiment matrix for the FedACM manuscript.

Defines the exact paired seed sets (S15 and S5), matched three-candidate
validation grids, main 10-method comparison, component ablations, heterogeneity
and communication-budget sweeps, federation-size sweeps, focused protocol
controls, exploratory zero-recurrence probes, and isolated runtime matrix.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fcl_suite import DATASETS, PREPARED_ROOT, REPO_ROOT

SEEDS = (42, 7, 1337, 2025, 2718, 101, 202, 303, 404, 505, 606, 707, 808, 909, 1001)
S5_SEEDS = SEEDS[:5]
MAIN_ARMS = ("full", "submitted", "simple", "fedprok", "fedavg", "fedprox", "fedproto", "lwf", "ewc", "local")
TUNED_ARMS = ("full", "simple", "fedprok", "fedavg", "fedprox", "fedproto", "lwf", "ewc")
PATCHES: dict[str, dict[str, Any]] = {
    "full": {"method": "fedacm", "prototype-extraction": "global"},
    "submitted": {"method": "fedacm", "prototype-extraction": "local"},
    "simple": {"method": "fedacm", "prototype-extraction": "global", "ablate-raca": True, "ablate-drift": True},
    "local": {"method": "local-finetuning"},
    "ncm": {"method": "fedavg", "ncm-control": True},
}


def defaults(dataset: str, arm: str) -> dict[str, Any]:
    values = dict(PATCHES.get(arm, {"method": arm}))
    if values["method"] == "fedacm":
        extra = dict(DATASETS[dataset].default_fedacm_extra)
        if arm == "submitted":
            extra["prototype-extraction"] = "local"
        values.update(extra)
    if arm == "fedprox":
        values["fedprox-mu"] = 0.01
    if arm == "lwf":
        values["lambda-kd"] = 0.1
    if arm == "ewc":
        values["ewc-lambda"] = 0.05
    return values


def candidates(dataset: str, arm: str) -> tuple[dict[str, float], ...]:
    """Matched 3-candidate validation grid (reference, 0.5x, 2x; Table 6)."""
    key, center = {
        "full": ("fedprox-mu", defaults(dataset, arm).get("fedprox-mu", 0.01)),
        "simple": ("fedprox-mu", defaults(dataset, arm).get("fedprox-mu", 0.01)),
        "fedprok": ("fedprok-translation-weight", 1.0),
        "fedavg": ("learning-rate", 0.001),
        "fedprox": ("fedprox-mu", 0.01),
        "fedproto": ("lambda-proto", 0.25),
        "lwf": ("lambda-kd", 0.1),
        "ewc": ("ewc-lambda", 0.05),
    }[arm]
    return ({key: center}, {key: center / 2}, {key: center * 2})


def load_archived_winners(
    selections_path: Path | None = None,
) -> dict[str, dict[int, dict[str, dict[str, Any]]]]:
    """Load the archived validation winners from artifacts/configs/tuning_selections.json."""
    path = selections_path or (REPO_ROOT / "artifacts" / "configs" / "tuning_selections.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    winners: dict[str, dict[int, dict[str, dict[str, Any]]]] = {}
    for dataset, by_seed in raw.items():
        winners[dataset] = {}
        for seed_str, by_arm in by_seed.items():
            seed = int(seed_str)
            winners[dataset][seed] = {
                arm: dict(entry["candidates"][int(entry["selected"])])
                for arm, entry in by_arm.items()
            }
    return winners


def settings(
    dataset: str,
    seed: int,
    arm: str,
    best: dict[str, dict[str, Any]] | None = None,
    profile: str = "test",
    prepared_root: Path | None = None,
) -> dict[str, Any]:
    root = prepared_root or PREPARED_ROOT
    lookup_key = "full" if arm == "submitted" else ("fedavg" if arm == "ncm" else arm)
    return {
        "seed": seed,
        "dataset-path": str((root / dataset / f"seed-{seed}" / profile).resolve()),
        "evaluation-split": "validation" if profile == "validation" else "test",
        "validation-fraction": 0.16 if profile == "validation" else 0.0,
        "device": "cpu",
        "torch-threads": 1,
        "empty-client-fallback": False,
        **defaults(dataset, arm),
        **({} if best is None else best.get(lookup_key, {})),
    }


def tune_matrix(dataset: str, seeds: tuple[int, ...] = SEEDS, prepared_root: Path | None = None):
    for seed in seeds:
        for arm in TUNED_ARMS:
            for i, adjustment in enumerate(candidates(dataset, arm)):
                overrides = settings(dataset, seed, arm, profile="validation", prepared_root=prepared_root) | adjustment
                yield f"tune__{arm}-{i}__seed{seed}", overrides | {"central-only-evaluation": True}


def final_matrix(
    dataset: str,
    seeds: tuple[int, ...],
    app: dict[str, Any],
    winners: dict[int, dict[str, dict[str, Any]]],
    prepared_root: Path | None = None,
):
    for seed in seeds:
        best = winners.get(seed, {})

        def run(block: str, arm: str, *, profile: str = "test", frozen: bool = False, **changes):
            config = settings(dataset, seed, arm, None if frozen else best, profile, prepared_root=prepared_root)
            if config["method"] == "centralized-static":
                config["central-epochs"] = 30
            return f"{block}__{arm}__seed{seed}", config | changes

        for arm in MAIN_ARMS:
            yield run(
                "main",
                arm,
                **{
                    "capture-confusion": True,
                    "capture-head": arm == "full",
                    "ncm-control": arm == "fedavg",
                },
            )
        for part in ("memory", "raca", "drift"):
            yield run(f"ablation-{part}", "full", **{f"ablate-{part}": True})
        if dataset == "xiiotid" or seed in S5_SEEDS:
            yield run("ablation-fedprox", "full", **{"ablate-fedprox": True})

        if seed not in S5_SEEDS:
            continue

        for rounds in (5, 10):
            for arm in ("full", "fedavg", "fedproto", "fedprok"):
                yield run(f"rounds-{rounds}", arm, **{"rounds-per-stage": rounds})
        for part in ("kd", "proto", "margin"):
            yield run(f"ablation-{part}", "full", **{f"ablate-{part}": True})

        labels = app["class-stages"].replace(";", ",")
        yield run("static", "centralized-static", **{"capture-confusion": True})
        yield run("static", "fedavg", **{"class-stages": labels, "num-stages": 1, "rounds-per-stage": 10})

        for alpha in (0.05, 1.0):
            for arm in ("full", "fedavg", "fedproto"):
                yield run(f"alpha-{alpha:g}", arm, **{"partition-alpha": alpha})
        for clients in (50, 100):
            yield run(f"raca-clients-{clients}", "full", **{"min-available-clients": clients})
            yield run(f"raca-support-clients-{clients}", "full", **{"min-available-clients": clients, "ablate-raca": True})
        yield run("comm-clients-10", "fedavg")
        for arm in ("full", "fedavg"):
            yield run("comm-clients-200", arm, **{"min-available-clients": 200})

        if dataset == "edgeiiot":
            for alpha in (0.3, 0.7):
                for part in ("uncertainty", "dispersion", "temporal"):
                    yield run(f"raca-{part}-{alpha:g}", "full", **{"partition-alpha": alpha, f"ablate-{part}": True})
            yield run("raca-full-0.7", "full", **{"partition-alpha": 0.7})
            yield run("raca-support-0.7", "full", **{"partition-alpha": 0.7, "ablate-raca": True})
            for arm in ("full", "simple"):
                yield run("order", arm, **{"class-stages": "7,1,2,3,4;5,6,13;0,8,10;11,12,14;9"})

        if dataset == "xiiotid":
            yield run("replay", "fedavg", **{"replay-cap": 20})
            for arm in ("full", "fedprok"):
                yield run("stage1", arm, profile="stage1", frozen=True)
                yield run("stage1-reference", arm, frozen=True)
            for arm in ("full", "fedavg"):
                yield run("masked", arm, **{"mask-training-ce": True})
            for arm in ("full", "simple", "fedavg", "fedprok", "fedproto", "fedprox", "ewc", "lwf", "local"):
                extra = {"prototype-diagnostics": True} if arm in ("full", "simple") else {}
                if arm == "fedavg":
                    extra["ncm-control"] = True
                yield run("absence", arm, **{"recurrent-class-prob": 0.0, **extra})
            yield run("absence-replay", "fedavg", **{"recurrent-class-prob": 0.0, "replay-cap": 20})
            yield run("probe-frozen-p0", "full", **{"recurrent-class-prob": 0.0, "freeze-encoder-after-stage1": True})
            yield run("probe-frozen-p35", "full", **{"recurrent-class-prob": 0.35, "freeze-encoder-after-stage1": True})
            yield run("probe-same-record-drift", "full", **{"recurrent-class-prob": 0.0, "same-record-drift": True})
            yield run("geometry", "full", **{"prototype-diagnostics": True})
            yield run("singleton", "full", **{"prototype-diagnostics": True, "partition-alpha": 0.05, "raca-gamma": 1.0})
            yield run("singleton-support", "full", **{"prototype-diagnostics": True, "partition-alpha": 0.05, "raca-gamma": 1.0, "ablate-raca": True})
            yield run("noise", "full", **{"noisy-concepts": True, "prototype-diagnostics": True})
            yield run("noise-support", "full", **{"noisy-concepts": True, "prototype-diagnostics": True, "ablate-raca": True})
            yield run("noise-clean-support", "full", **{"prototype-diagnostics": True, "ablate-raca": True})


def timing_matrix(winners: dict[int, dict[str, dict[str, Any]]], prepared_root: Path | None = None):
    for repeat in range(1, 4):
        for clients in (10, 200):
            for arm in ("full", "fedavg"):
                yield f"timing-{clients}-{repeat}__{arm}__seed42", settings(
                    "edgeiiot", 42, arm, winners.get(42, {}), prepared_root=prepared_root
                ) | {
                    "min-available-clients": clients,
                    "profile-phases": True,
                }
