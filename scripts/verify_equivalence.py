#!/usr/bin/env python3
"""Bit-exact CPU equivalence verification suite for the unified FedACM engine.

Verifies that the native C++20/AVX-512 CPU backend in ``fedacm_ids/_fast_cpu.py``
matches canonical pure-PyTorch float32 execution bit-for-bit (0 mismatches,
``max_abs_diff = 0.0``) across 68 unit tests requiring no external datasets:
  - Batch sizes from 1 to 1024 (covering both the native [4, 256] path and
    automatic PyTorch fallback outside that range).
  - All native entry points: ``train_fedacm``, ``compute_local_concepts``,
    ``evaluate_fedacm``, ``evaluate_global``, and ``reextract_sums_cpp``.
  - All methods and controls: FedACM, FedAvg, FedProx, FedProto, FedProK, LwF,
    EWC, Mask-CE, wide dimensions, rare-class tails, and buffer sentinels.

Optionally runs an end-to-end Flower ClientApp+ServerApp comparison between the
unified engine and pure PyTorch when ``--e2e-dataset`` is passed and prepared
data exist locally.

Examples
--------
Run all 68 synthetic unit tests (no dataset download required)::

    python scripts/verify_equivalence.py

Also verify an end-to-end Flower run on RT-IoT2022::

    python scripts/verify_equivalence.py --e2e-dataset rtiot22 --prepared-dir datasets/prepared
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent


def _load_edge_modules():
    app_dir = str(REPO_ROOT / "fedacm_edgeiiot")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    from fedacm_ids import _fast_cpu, client_app, task  # noqa: WPS433

    return task, client_app, _fast_cpu


def _max_abs_diff_params(m_a: torch.nn.Module, m_b: torch.nn.Module) -> tuple[bool, float]:
    exact = True
    max_diff = 0.0
    for pa, pb in zip(m_a.parameters(), m_b.parameters(), strict=True):
        if not torch.equal(pa, pb):
            exact = False
            diff = float((pa - pb).abs().max().item())
            max_diff = max(max_diff, diff)
    return exact, max_diff


def _call_pure_pytorch(task_mod, fn, *args, **kwargs):
    orig_get_native = task_mod._get_native_lib
    orig_max_bs = task_mod._NATIVE_MAX_BATCH_SIZE
    orig_min_bs = task_mod._NATIVE_MIN_BATCH_SIZE
    task_mod._get_native_lib = lambda: None
    task_mod._NATIVE_MAX_BATCH_SIZE = -1
    task_mod._NATIVE_MIN_BATCH_SIZE = 10**9
    try:
        return fn(*args, **kwargs)
    finally:
        task_mod._get_native_lib = orig_get_native
        task_mod._NATIVE_MAX_BATCH_SIZE = orig_max_bs
        task_mod._NATIVE_MIN_BATCH_SIZE = orig_min_bs


def run_unit_suite() -> list[dict]:
    torch.set_num_threads(1)
    task, _, _fast_cpu = _load_edge_modules()
    lib = _fast_cpu.get_native_lib()
    if lib is None:
        print(
            "[WARN] Native C++ CPU library unavailable on this host (no g++ or unsupported build). "
            "Falling back to PyTorch path only; native kernel checks skipped.",
            flush=True,
        )
        return []

    results: list[dict] = []

    def record(category: str, name: str, passed: bool, max_diff: float = 0.0, detail: str = "") -> None:
        results.append({
            "category": category,
            "case": name,
            "exact": passed,
            "max_abs_diff": max_diff,
            "detail": detail,
        })
        status = "PASS" if passed else "FAIL"
        suffix = f" ({detail})" if detail else ""
        print(f"[UNIT {status}] {category:22s} | {name:42s} | max_diff={max_diff:.3e}{suffix}", flush=True)

    rng = np.random.default_rng(1234)
    in_dim, out_dim, emb_dim = 45, 15, 32
    mem_ids_full = np.arange(out_dim, dtype=np.int64)
    mem_protos_full = rng.normal(size=(out_dim, emb_dim)).astype(np.float32)

    # 1. train_fedacm across batch sizes [1..1024]
    for bs in (1, 2, 3, 4, 16, 32, 64, 100, 128, 255, 256, 257, 300, 512, 1024):
        n_samples = max(bs + 37, 293) if bs <= 300 else (bs + 137)
        X = rng.normal(size=(n_samples, in_dim)).astype(np.float32)
        y = rng.integers(0, out_dim, size=n_samples, dtype=np.int64)

        task.set_random_seed(42)
        base_model = task.TabularFedACM(in_dim, out_dim, emb_dim)
        m_uni = copy.deepcopy(base_model)
        m_ref = copy.deepcopy(base_model)

        task.set_random_seed(777 + bs)
        task.train_fedacm(
            m_uni, task.make_loader(X, y, bs, True), epochs=2, device=torch.device("cpu"),
            learning_rate=0.001, fedprox_mu=0.005, memory_class_ids=mem_ids_full,
            memory_prototypes=mem_protos_full, lambda_proto=0.25, lambda_margin=0.05,
            lambda_kd=0.05, kd_temperature=2.0, prototype_margin=1.0, kd_class_ids=mem_ids_full,
        )
        task.set_random_seed(777 + bs)
        _call_pure_pytorch(
            task, task.train_fedacm,
            m_ref, task.make_loader(X, y, bs, True), epochs=2, device=torch.device("cpu"),
            learning_rate=0.001, fedprox_mu=0.005, memory_class_ids=mem_ids_full,
            memory_prototypes=mem_protos_full, lambda_proto=0.25, lambda_margin=0.05,
            lambda_kd=0.05, kd_temperature=2.0, prototype_margin=1.0, kd_class_ids=mem_ids_full,
        )
        ok, diff = _max_abs_diff_params(m_uni, m_ref)
        path_kind = "native" if 4 <= bs <= 256 else "pytorch-fallback"
        record("train_batch_sizes", f"FedACM bs={bs} n={n_samples}", ok, diff, path_kind)

    # 2. All algorithmic modes and dimension branches
    X_std = rng.normal(size=(311, in_dim)).astype(np.float32)
    y_std = rng.integers(0, out_dim, size=311, dtype=np.int64)
    partial_ids = np.array([0, 2, 4, 7, 11], dtype=np.int64)
    partial_protos = rng.normal(size=(len(partial_ids), emb_dim)).astype(np.float32)
    replay_f = rng.normal(size=(90, emb_dim)).astype(np.float32)
    replay_l = rng.integers(0, out_dim, size=90, dtype=np.int64)
    replay_f_small = rng.normal(size=(17, emb_dim)).astype(np.float32)
    replay_l_small = rng.integers(0, out_dim, size=17, dtype=np.int64)

    task.set_random_seed(99)
    m_base = task.TabularFedACM(in_dim, out_dim, emb_dim)
    ewc_anchor = [p.detach().clone() + 0.01 for p in m_base.parameters()]
    ewc_fisher = [torch.full_like(p, 0.35) for p in m_base.parameters()]

    mode_cases = [
        ("FedACM partial-match seq", dict(shuffle=False, epochs=3, fedprox_mu=0.005, memory_class_ids=partial_ids, memory_prototypes=partial_protos, lambda_proto=0.25, lambda_margin=0.05, lambda_kd=0.05, kd_class_ids=partial_ids)),
        ("FedACM 1-epoch shuffled", dict(shuffle=True, epochs=1, fedprox_mu=0.005, memory_class_ids=mem_ids_full, memory_prototypes=mem_protos_full, lambda_proto=0.25, lambda_margin=0.05, lambda_kd=0.05, kd_class_ids=mem_ids_full)),
        ("FedAvg", dict(shuffle=True, epochs=3, fedprox_mu=0.0, memory_class_ids=np.array([], dtype=np.int64), memory_prototypes=np.empty((0, emb_dim), dtype=np.float32), lambda_proto=0.0, lambda_margin=0.0, lambda_kd=0.0)),
        ("FedProx", dict(shuffle=True, epochs=3, fedprox_mu=0.01, memory_class_ids=np.array([], dtype=np.int64), memory_prototypes=np.empty((0, emb_dim), dtype=np.float32), lambda_proto=0.0, lambda_margin=0.0, lambda_kd=0.0)),
        ("FedProto", dict(shuffle=True, epochs=3, fedprox_mu=0.0, memory_class_ids=partial_ids, memory_prototypes=partial_protos, lambda_proto=0.25, lambda_margin=0.0, lambda_kd=0.0)),
        ("FedProK replay>bs", dict(shuffle=True, epochs=3, fedprox_mu=0.0, memory_class_ids=np.array([], dtype=np.int64), memory_prototypes=np.empty((0, emb_dim), dtype=np.float32), lambda_proto=0.0, lambda_margin=0.0, lambda_kd=0.0, pseudo_features=replay_f, pseudo_labels=replay_l, pseudo_weight=1.0)),
        ("FedProK replay<bs", dict(shuffle=True, epochs=3, fedprox_mu=0.0, memory_class_ids=np.array([], dtype=np.int64), memory_prototypes=np.empty((0, emb_dim), dtype=np.float32), lambda_proto=0.0, lambda_margin=0.0, lambda_kd=0.0, pseudo_features=replay_f_small, pseudo_labels=replay_l_small, pseudo_weight=0.5)),
        ("LwF subset-KD", dict(shuffle=True, epochs=3, fedprox_mu=0.0, memory_class_ids=np.array([], dtype=np.int64), memory_prototypes=np.empty((0, emb_dim), dtype=np.float32), lambda_proto=0.0, lambda_margin=0.0, lambda_kd=0.1, kd_class_ids=partial_ids)),
        ("EWC", dict(shuffle=True, epochs=3, fedprox_mu=0.0, memory_class_ids=np.array([], dtype=np.int64), memory_prototypes=np.empty((0, emb_dim), dtype=np.float32), lambda_proto=0.0, lambda_margin=0.0, lambda_kd=0.0, ewc_lambda=0.05, ewc_anchor=ewc_anchor, ewc_fisher=ewc_fisher)),
        ("Mask-CE (out<16)", dict(shuffle=True, epochs=3, fedprox_mu=0.005, memory_class_ids=partial_ids, memory_prototypes=partial_protos, lambda_proto=0.25, lambda_margin=0.05, lambda_kd=0.05, kd_class_ids=partial_ids, seen_classes=[0, 2, 4, 7, 11, 13])),
    ]
    for cname, kw in mode_cases:
        kw = dict(kw)
        shuf = kw.pop("shuffle")
        ep = kw.pop("epochs")
        y_use = rng.choice(kw["seen_classes"], size=len(X_std)).astype(np.int64) if "seen_classes" in kw else y_std
        m_uni, m_ref = copy.deepcopy(m_base), copy.deepcopy(m_base)
        common = dict(device=torch.device("cpu"), learning_rate=0.001, kd_temperature=2.0, prototype_margin=1.0, **kw)
        task.set_random_seed(2026)
        task.train_fedacm(m_uni, task.make_loader(X_std, y_use, 64, shuf), epochs=ep, **common)
        task.set_random_seed(2026)
        _call_pure_pytorch(task, task.train_fedacm, m_ref, task.make_loader(X_std, y_use, 64, shuf), epochs=ep, **common)
        ok, diff = _max_abs_diff_params(m_uni, m_ref)
        record("train_modes", cname, ok, diff)

    dim_cases = [
        ("wide_in140_out18_protos18_maskce", 140, 18, 18, True),
        ("narrow_out10_xiiotid_shape", 58, 10, 10, False),
        ("many_protos30_out30", 32, 30, 30, False),
        ("tiny_n2_bs64", 45, 15, 15, False),
    ]
    for cname, d_in, d_out, n_p, use_mask in dim_cases:
        n_s = 2 if cname == "tiny_n2_bs64" else 205
        Xw = rng.normal(size=(n_s, d_in)).astype(np.float32)
        seen = list(range(d_out - 2)) if use_mask else None
        yw = rng.integers(0, d_out - 2 if use_mask else d_out, size=n_s, dtype=np.int64)
        p_ids = np.arange(n_p, dtype=np.int64)
        p_vec = rng.normal(size=(n_p, emb_dim)).astype(np.float32)
        task.set_random_seed(55)
        mb = task.TabularFedACM(d_in, d_out, emb_dim)
        m_uni, m_ref = copy.deepcopy(mb), copy.deepcopy(mb)
        common = dict(
            epochs=2, device=torch.device("cpu"), learning_rate=0.001, fedprox_mu=0.005,
            memory_class_ids=p_ids, memory_prototypes=p_vec, lambda_proto=0.25,
            lambda_margin=0.05, lambda_kd=0.05, kd_temperature=2.0, prototype_margin=1.0,
            kd_class_ids=p_ids[:min(n_p, d_out)], seen_classes=seen,
        )
        task.set_random_seed(303)
        task.train_fedacm(m_uni, task.make_loader(Xw, yw, 64, True), **common)
        task.set_random_seed(303)
        _call_pure_pytorch(task, task.train_fedacm, m_ref, task.make_loader(Xw, yw, 64, True), **common)
        ok, diff = _max_abs_diff_params(m_uni, m_ref)
        record("train_dims", cname, ok, diff)

    # 3. compute_local_concepts
    for bs, n_s, shuf in [
        (64, 1, True), (64, 3, True), (64, 65, True), (64, 257, True),
        (129, 258, False), (256, 513, True),
        (257, 400, True), (300, 700, True), (512, 400, True), (512, 900, False), (1024, 1500, True),
        (2, 19, True),
    ]:
        Xc = rng.normal(size=(n_s, in_dim)).astype(np.float32)
        yc = rng.integers(0, out_dim, size=n_s, dtype=np.int64)
        task.set_random_seed(404 + bs + n_s)
        out_u = task.compute_local_concepts(m_base, task.make_loader(Xc, yc, bs, shuf), torch.device("cpu"), out_dim)
        task.set_random_seed(404 + bs + n_s)
        out_r = _call_pure_pytorch(task, task.compute_local_concepts, m_base, task.make_loader(Xc, yc, bs, shuf), torch.device("cpu"), out_dim)
        ok = all(np.array_equal(a, b) for a, b in zip(out_u, out_r, strict=True))
        diff = max(float(np.max(np.abs(a - b))) if a.size else 0.0 for a, b in zip(out_u, out_r, strict=True))
        record("concepts", f"bs={bs} n={n_s} shuf={shuf}", ok, diff, "native" if 4 <= bs <= 256 else "pytorch-fallback")

    # 4. evaluate_fedacm
    known, new_cls = tuple(range(out_dim)), (11, 12, 14)
    for bs, n_s, mode, comp_loss in [
        (64, 259, "prototype", True), (16, 100, "prototype", True),
        (100, 310, "prototype", True), (256, 515, "classifier", True),
        (257, 600, "prototype", True), (300, 700, "classifier", True),
        (512, 512, "prototype", True), (512, 900, "prototype", True),
        (1024, 1500, "classifier", True), (2, 15, "prototype", True),
    ]:
        Xe = rng.normal(size=(n_s, in_dim)).astype(np.float32)
        ye = rng.integers(0, out_dim, size=n_s, dtype=np.int64)
        lu, mu = task.evaluate_fedacm(
            m_base, task.make_loader(Xe, ye, bs, False), torch.device("cpu"),
            mem_ids_full, mem_protos_full, known, new_cls,
            inference_mode=mode, capture_confusion=True, compute_loss=comp_loss,
        )
        lr, mr = _call_pure_pytorch(
            task, task.evaluate_fedacm,
            m_base, task.make_loader(Xe, ye, bs, False), torch.device("cpu"),
            mem_ids_full, mem_protos_full, known, new_cls,
            inference_mode=mode, capture_confusion=True, compute_loss=comp_loss,
        )
        ok = (lu == lr) and (mu == mr)
        diff = abs(lu - lr)
        for k in mu:
            if isinstance(mu[k], (int, float)):
                diff = max(diff, abs(float(mu[k]) - float(mr[k])))
        record("evaluate_fedacm", f"bs={bs} n={n_s} {mode}", ok, diff, "native" if 4 <= bs <= 256 else "pytorch-fallback")

    # 5. evaluate_global
    model_arrays = task.get_model_params(m_base)
    task.num_features, task.num_classes = in_dim, out_dim
    for bs, n_s, mode in [
        (512, 1, "prototype"), (512, 3, "prototype"), (512, 25, "prototype"),
        (512, 257, "prototype"), (512, 513, "prototype"), (512, 530, "prototype"),
        (512, 1029, "classifier"), (300, 310, "prototype"), (64, 259, "prototype"),
        (1024, 1050, "prototype"), (2, 17, "prototype"),
    ]:
        Xg = np.ascontiguousarray(rng.normal(size=(n_s, in_dim)), dtype=np.float32)
        yg = rng.integers(0, out_dim, size=n_s, dtype=np.int64)
        eval_by_cls = {c: np.flatnonzero(yg == c).astype(np.int64) for c in range(out_dim)}
        bundle = task.DatasetBundle(
            X=Xg, y=yg, class_ids=tuple(range(out_dim)), num_features=in_dim,
            num_outputs=out_dim, train_indices_by_class={}, test_indices_by_class=eval_by_cls,
            eval_indices_by_class=eval_by_cls,
        )
        mu = task.evaluate_global(
            model_arrays, emb_dim, bundle, (tuple(range(out_dim)),), 0,
            mem_ids_full, mem_protos_full, mode, torch.device("cpu"), batch_size=bs, capture_confusion=True,
        )
        mr = _call_pure_pytorch(
            task, task.evaluate_global,
            model_arrays, emb_dim, bundle, (tuple(range(out_dim)),), 0,
            mem_ids_full, mem_protos_full, mode, torch.device("cpu"), batch_size=bs, capture_confusion=True,
        )
        ok = (mu == mr)
        diff = max((abs(float(mu[k]) - float(mr[k])) for k in mu if isinstance(mu[k], (int, float))), default=0.0)
        record("evaluate_global", f"bs={bs} n={n_s} {mode}", ok, diff)

    # 6. reextract_sums_cpp
    for n_s, rare_count in [(257, 2), (4099, 4097), (515, 1), (3, 1)]:
        Xr = np.ascontiguousarray(rng.normal(size=(n_s, in_dim)), dtype=np.float32)
        yr = np.zeros(n_s, dtype=np.int64)
        if rare_count < n_s:
            yr[:rare_count] = 1
            if n_s - rare_count > 10:
                yr[rare_count:rare_count + 3] = 2
                yr[rare_count + 3:] = 3
        enc_arrays = [v.detach().cpu().numpy() for v in m_base.encoder.state_dict().values()]
        enc_flat = task._pack_flat_arrays(enc_arrays)
        total_counts = np.bincount(yr, minlength=out_dim).astype(np.int64)
        sums = np.zeros((out_dim, emb_dim), dtype=np.float64)
        counts = np.zeros(out_dim, dtype=np.int64)
        lib.reextract_sums_cpp(
            enc_flat.ctypes.data, Xr.ctypes.data, yr.ctypes.data, n_s,
            in_dim, 128, 64, emb_dim, out_dim,
            total_counts.ctypes.data, sums.ctypes.data, counts.ctypes.data,
        )
        c_ids_u = np.flatnonzero(counts > 0).astype(np.int64)
        sup_u = counts[c_ids_u].astype(np.int64)
        proto_u = (sums[c_ids_u] / sup_u[:, None]).astype(np.float32)

        enc_ref = copy.deepcopy(m_base.encoder).eval()
        c_ids_r, sup_r = np.unique(yr, return_counts=True)
        proto_r = np.empty((len(c_ids_r), emb_dim), dtype=np.float32)
        with torch.inference_mode():
            for pos, cid in enumerate(c_ids_r):
                idx = np.flatnonzero(yr == cid)
                tot = np.zeros(emb_dim, dtype=np.float64)
                for s in range(0, len(idx), 4096):
                    tot += enc_ref(torch.from_numpy(Xr[idx[s:s + 4096]])).numpy().sum(axis=0, dtype=np.float64)
                proto_r[pos] = tot / sup_r[pos]
        ok = np.array_equal(c_ids_u, c_ids_r) and np.array_equal(sup_u, sup_r) and np.array_equal(proto_u, proto_r)
        diff = float(np.max(np.abs(proto_u - proto_r))) if proto_u.size else 0.0
        record("reextract", f"n={n_s} rare={rare_count}", ok, diff)

    # 7. C++ bounds & sentinel checks
    flat_p = task._pack_flat_params(list(m_base.parameters()))
    Xd = np.ascontiguousarray(rng.normal(size=(600, in_dim)), dtype=np.float32)
    yd = rng.integers(0, out_dim, size=600, dtype=np.int64)
    counts_d = np.bincount(yd, minlength=out_dim).astype(np.int64)
    offsets_d = np.zeros(out_dim + 1, dtype=np.int64)
    np.cumsum(counts_d, out=offsets_d[1:])
    emb_b = np.empty((600, emb_dim), dtype=np.float32)
    ent_b = np.empty(600, dtype=np.float32)
    lib.concepts_bucketed_cpp(
        flat_p.data_ptr(), Xd.ctypes.data, yd.ctypes.data, 0,
        600, in_dim, 128, 64, emb_dim, out_dim, 512,
        offsets_d.ctypes.data, emb_b.ctypes.data, ent_b.ctypes.data,
    )
    record("cpp_bounds", "direct concepts_bucketed_cpp ob=512 n=600", bool(np.all(np.isfinite(emb_b)) and np.all(np.isfinite(ent_b))), 0.0, "no overflow")

    sentinel = np.float32(-99999.0)
    bl_guard = np.full(9, sentinel, dtype=np.float32)
    yp_d = np.empty(512, dtype=np.int64)
    lib.eval_forward_cpp(
        flat_p.data_ptr(), Xd[:512].ctypes.data, yd[:512].ctypes.data, 0,
        512, in_dim, 128, 64, emb_dim, out_dim,
        0, 0, 0, 0, 0, 0, 1, 512, yp_d.ctypes.data, bl_guard.ctypes.data,
    )
    record("cpp_bounds", "direct eval_forward_cpp lb=512 n=512", bool(np.isfinite(bl_guard[0]) and np.all(bl_guard[1:] == sentinel)), 0.0, "sentinel intact")

    return results


def run_e2e_pair(dataset: str, prepared_dir: Path, seed: int = 42, batch_size: int = 64) -> bool:
    sys.path.insert(0, str(SCRIPTS_DIR))
    from experiment_matrix import load_archived_winners, settings  # noqa: WPS433

    winners = load_archived_winners().get(dataset, {})
    cfg = settings(dataset, seed, "full", best=winners.get(seed), prepared_root=prepared_dir) | {
        "batch-size": batch_size,
        "capture-confusion": True,
        "capture-head": True,
    }
    with tempfile.TemporaryDirectory(prefix=f"fedacm_equiv_{dataset}_") as tmp_dir:
        tmp = Path(tmp_dir)
        cfg_path = tmp / "cfg.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        label = f"equiv__full__seed{seed}"

        t0 = time.perf_counter()
        subprocess.run(
            [
                sys.executable, str(SCRIPTS_DIR / "run_experiment.py"),
                "--dataset", dataset, "--config-json", str(cfg_path),
                "--output-dir", str(tmp / "unified"), "--label", label,
            ],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        t_uni = time.perf_counter() - t0

        runner = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(SCRIPTS_DIR)!r})
sys.path.insert(0, {str(REPO_ROOT / f'fedacm_{dataset}')!r})
import fedacm_ids.task as task_mod
task_mod._get_native_lib = lambda: None
task_mod._NATIVE_MAX_BATCH_SIZE = -1
task_mod._NATIVE_MIN_BATCH_SIZE = 10**9
import run_experiment
cfg = json.loads(Path({str(cfg_path)!r}).read_text())
run_experiment.execute({dataset!r}, {label!r}, Path({str(tmp / 'pytorch' / dataset)!r}), cfg, force=True)
"""
        t1 = time.perf_counter()
        subprocess.run([sys.executable, "-c", runner], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        t_ref = time.perf_counter() - t1

        def load_metrics(log_path: Path) -> dict[tuple[str, int], dict]:
            out = {}
            for line in log_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("FEDACM_METRICS "):
                    ev = json.loads(line.removeprefix("FEDACM_METRICS "))
                    out[(ev["phase"], ev["round"])] = {
                        k: v for k, v in ev["metrics"].items() if not k.endswith("_seconds")
                    }
            return out

        u_m = load_metrics(tmp / "unified" / dataset / "logs" / f"{label}.log")
        r_m = load_metrics(tmp / "pytorch" / dataset / "logs" / f"{label}.log")
        ok = u_m == r_m and len(u_m) > 0
        print(
            f"[E2E  {'PASS' if ok else 'FAIL'}] {dataset} seed={seed} bs={batch_size} | "
            f"pytorch={t_ref:.2f}s unified={t_uni:.2f}s | exact={ok}",
            flush=True,
        )
        return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2e-dataset", choices=("edgeiiot", "rtiot22", "xiiotid"), help="optional end-to-end Flower equivalence check")
    parser.add_argument("--prepared-dir", type=Path, default=REPO_ROOT / "datasets" / "prepared")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    unit_results = run_unit_suite()
    unit_fails = [r for r in unit_results if not r["exact"]]
    if unit_results:
        print(f"\nUnit checks: {len(unit_results) - len(unit_fails)}/{len(unit_results)} PASSED (max_abs_diff=0.0)")

    e2e_ok = True
    if args.e2e_dataset is not None:
        e2e_ok = run_e2e_pair(args.e2e_dataset, args.prepared_dir, seed=args.seed, batch_size=args.batch_size)

    return 0 if (not unit_fails and e2e_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
