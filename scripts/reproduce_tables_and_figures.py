#!/usr/bin/env python3
"""Reproduce all empirical tables, statistical tests, and figures of the manuscript.

Reads strictly from the self-contained artifacts in ``artifacts/results/`` and
``artifacts/manifests/`` (requiring no raw dataset downloads) and:
  1. Verifies the per-run Macro-F1 / Old-F1 / New-F1 consistency identity and
     recomputes per-dataset Wilcoxon-Holm tests, 95% percentile bootstrap CIs,
     and cross-dataset Friedman omnibus tests directly from ``per_run_results.csv``.
  2. Emits all 22 empirical LaTeX tables matching the manuscript
     (Tables 3-4, 6-16 and Appendix Tables A.1-A.9) into ``<output-dir>/tables/all_empirical_tables.tex``.
  3. Generates all 6 empirical vector PDF figures of the manuscript:
       - Fig. 2:   ``main_f1_comparison.pdf``
       - Fig. 3:   ``stability_plasticity.pdf``
       - Fig. 4:   ``per_class_stage_f1.pdf``
       - Fig. 5:   ``cost_pareto_breakdown.pdf``
       - Fig. A.1: ``learning_curves.pdf``
       - Fig. A.2: ``prototype_diagnostics_plot.pdf``

Example::

    python scripts/reproduce_tables_and_figures.py --output-dir outputs/reproduced
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FormatStrFormatter, LogLocator, MultipleLocator
from scipy.stats import friedmanchisquare, wilcoxon


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "artifacts" / "results"
MANIFESTS_DIR = REPO_ROOT / "artifacts" / "manifests"

SEEDS_15 = (42, 7, 1337, 2025, 2718, 101, 202, 303, 404, 505, 606, 707, 808, 909, 1001)
DATASETS = ("Edge-IIoTset", "RT-IoT2022", "X-IIoTID")
DATASET_SLUGS = ("edgeiiot", "rtiot22", "xiiotid")
METHODS = (
    "FedACM",
    "FedACM Simple",
    "FedAvg + NCM",
    "FedProK (adapted)",
    "FedProto",
    "EWC",
    "LwF",
    "FedProx",
    "FedAvg",
)
COLORS = (
    "#1f4e79",  # FedACM
    "#5aa6d8",  # FedACM Simple
    "#17969e",  # FedAvg + NCM
    "#7a4b2a",  # FedProK
    "#d07a2d",  # FedProto
    "#4d8f57",  # EWC
    "#8e5ea2",  # LwF
    "#c64e54",  # FedProx
    "#6b6b6b",  # FedAvg
)
SYMBOLS = ("o", "p", "H", "X", "s", "^", "D", "v", "P")
ARM_TABLE = {"FedProK (adapted)": "FedProK", "Local": "Local fine-tuning"}
ARM_FIGURE = {"FedProK (adapted)": "FedProK", "Local": "Local fine-tuning"}
MAIN_ORDER = (
    "FedACM", "FedACM Simple", "FedAvg + NCM", "FedProK (adapted)",
    "FedAvg", "FedProx", "FedProto", "LwF", "EWC", "Local",
)
TUNE_ORDER = (
    "FedACM", "FedACM Simple", "FedProK (adapted)",
    "FedAvg", "FedProx", "FedProto", "LwF", "EWC",
)
METRIC_LABEL = {
    "macro_f1": "Macro-F1",
    "mean_forgetting": "Forgetting",
    "new_class_f1": "New-F1",
    "old_class_f1": "Old-F1",
}


def load_rows(name: str) -> list[dict[str, str]]:
    plain = RESULTS_DIR / f"{name}.csv"
    gz = RESULTS_DIR / f"{name}.csv.gz"
    if plain.exists():
        with plain.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    raise FileNotFoundError(f"Result artifact not found: {plain} or {gz}")


def esc(value: object) -> str:
    return str(value).translate(str.maketrans({"_": r"\_", "&": r"\&", "%": r"\%", "#": r"\#", "$": r"\$"}))


def arm_tex(value: str) -> str:
    return esc(ARM_TABLE.get(value, value))


def arm_fig(value: str) -> str:
    return ARM_FIGURE.get(value, value)


def num(value: object, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def integer(value: object) -> str:
    return f"{int(float(value)):,}".replace(",", r"\,")


def grouped_num(value: object, digits: int = 1) -> str:
    return f"{float(value):,.{digits}f}".replace(",", r"\,")


def span(low: object, high: object) -> str:
    return integer(low) if low == high else f"{integer(low)}--{integer(high)}"


def avg_sd(avg: object, sd: object, digits: int = 3) -> str:
    return f"${num(avg, digits)} \\pm {num(sd, digits)}$"


def signed(value: object, digits: int = 2) -> str:
    return f"${float(value):+.{digits}f}$"


def signed_sd(avg: object, sd: object, digits: int = 2) -> str:
    return f"${float(avg):+.{digits}f} \\pm {float(sd):.{digits}f}$"


def math_num(value: object, digits: int = 3) -> str:
    return f"${float(value):.{digits}f}$"


def math_interval(low: object, high: object, digits: int = 3) -> str:
    return f"$[{float(low):.{digits}f},\\,{float(high):.{digits}f}]$"


def ci_str(low: object, high: object, scale: float = 1.0) -> str:
    return f"$[{float(low) * scale:.2f},\\,{float(high) * scale:.2f}]$"


def p_value_tex(value: object) -> str:
    val = float(value)
    if val >= 0.001:
        return f"{val:.4f}"
    coeff, exponent = f"{val:.2e}".split("e")
    return f"${coeff}\\times 10^{{{int(exponent)}}}$"


def sci_or_fixed(value: object, digits: int = 3) -> str:
    val = float(value)
    if val == 0 or abs(val) >= 0.001:
        return f"{val:.{digits}f}"
    coeff, exponent = f"{val:.2e}".split("e")
    return f"${coeff}\\times 10^{{{int(exponent)}}}$"


def cells(values) -> str:
    return " & ".join(map(str, values)) + r" \\"


def group_row(title: str, n_cols: int) -> str:
    return rf"\addlinespace[2pt]\rowcolor{{black!7}}\multicolumn{{{n_cols}}}{{@{{}}l}}{{\textbf{{\textit{{{title}}}}}}} \\"


def hdr(label: str) -> str:
    return r"\textbf{" + label + "}" if "$" not in label else r"{\bfseries\boldmath " + label + "}"


def panel(headings, alignment: str, data) -> str:
    return "\n".join([
        rf"\begin{{tabular}}{{@{{}}{alignment}@{{}}}}",
        r"\toprule",
        cells(hdr(label) for label in headings),
        r"\midrule",
        *(row if isinstance(row, str) else cells(row) for row in data),
        r"\bottomrule",
        r"\end{tabular}",
    ])


# ---------------------------------------------------------------------------
# Live statistical & consistency verification directly from per-run outputs
# ---------------------------------------------------------------------------

def verify_statistics_and_consistency() -> dict[str, dict[str, float]]:
    """Verify Macro/Old/New identity, Wilcoxon-Holm tests, bootstrap CIs, and Friedman tests."""
    by_run = load_rows("per_run_results")
    class_counts = {"Edge-IIoTset": (14, 1), "RT-IoT2022": (11, 1), "X-IIoTID": (8, 2)}

    # 1. Verify exact Macro-F1 = (n_old * Old-F1 + n_new * New-F1) / (n_old + n_new) on all main runs
    index: dict[tuple[str, str, int], dict[str, float]] = {}
    checked_identity = 0
    for r in by_run:
        if r["block"] != "main":
            continue
        ds, method, seed = r["dataset"], r["method"], int(r["seed"])
        mf1, of1, nf1 = float(r["macro_f1"]), float(r["old_class_f1"]), float(r["new_class_f1"])
        n_old, n_new = class_counts[ds]
        recomputed = (n_old * of1 + n_new * nf1) / (n_old + n_new)
        assert abs(recomputed - mf1) < 1e-12, f"Macro/Old/New mismatch for {ds}/{method}/seed{seed}"
        checked_identity += 1
        index[ds, method, seed] = {
            "macro_f1": mf1,
            "mean_forgetting": float(r["mean_forgetting"]),
        }
    assert checked_identity == 3 * 12 * 15, f"Expected 540 main-block entries (10 methods + local + linear-head), got {checked_identity}"

    # 2. Verify all 36 Wilcoxon-Holm paired tests (6 per dataset-metric family) and 95% bootstrap CIs
    archived_paired = {
        (r["dataset"], r["metric"], r["reference"]): r for r in load_rows("table08_wilcoxon_holm")
    }
    assert len(archived_paired) == 36, f"Expected 36 paired statistical tests, got {len(archived_paired)}"
    paired_arms = ("FedACM Simple", "FedAvg + NCM", "FedProK (adapted)", "FedProto", "FedAvg", "FedProx")
    checked_pairs = 0
    for ds in DATASETS:
        for metric in ("macro_f1", "mean_forgetting"):
            family = []
            for arm in paired_arms:
                delta = np.array([index[ds, "FedACM", s][metric] - index[ds, arm, s][metric] for s in SEEDS_15])
                rng = np.random.default_rng(42)
                boot = rng.choice(delta, (9999, len(delta)), replace=True).mean(axis=1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                p = float(wilcoxon(np.round(delta, 12), zero_method="zsplit").pvalue) if np.any(delta) else 1.0
                family.append({"arm": arm, "delta_pp": 100.0 * float(delta.mean()), "lo": 100.0 * float(lo), "hi": 100.0 * float(hi), "p": p})
            running = 0.0
            for rank, rec in enumerate(sorted(family, key=lambda x: x["p"])):
                running = max(running, min(1.0, (len(family) - rank) * rec["p"]))
                rec["p_holm"] = running
            for rec in family:
                arch = archived_paired[ds, metric, rec["arm"]]
                assert abs(rec["delta_pp"] - float(arch["delta_pp"])) < 1e-9
                assert abs(rec["lo"] - float(arch["ci95_low_pp"])) < 1e-9
                assert abs(rec["hi"] - float(arch["ci95_high_pp"])) < 1e-9
                assert abs(rec["p"] - float(arch["p"])) < 1e-12
                assert abs(rec["p_holm"] - float(arch["p_holm"])) < 1e-12
                checked_pairs += 1
    assert checked_pairs == 36

    # 3. Verify Friedman omnibus test across 9 federated methods against table08_friedman_tests.csv
    archived_friedman = {r["metric"]: r for r in load_rows("table08_friedman_tests")}
    fed_methods = tuple(m for m in MAIN_ORDER if m != "Local")
    for metric in ("macro_f1", "mean_forgetting"):
        values = [[mean(index[ds, m, s][metric] for ds in DATASETS) for s in SEEDS_15] for m in fed_methods]
        stat = friedmanchisquare(*values)
        arch = archived_friedman[metric]
        assert abs(stat.statistic - float(arch["statistic"])) < 1e-9
        assert abs(stat.pvalue - float(arch["p"])) < 1e-15

    # 4. Compute "No global re-extraction" ablation row (Table 12) directly from per-run outputs
    no_reextract: dict[str, dict[str, float]] = {}
    for ds in DATASETS:
        full_vals = [index[ds, "FedACM", s]["macro_f1"] for s in SEEDS_15]
        loc_vals = [index[ds, "FedACM local", s]["macro_f1"] for s in SEEDS_15]
        delta = np.array([loc - fl for loc, fl in zip(loc_vals, full_vals, strict=True)])
        rng = np.random.default_rng(42)
        boot = rng.choice(delta, (9999, len(delta)), replace=True).mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        no_reextract[ds] = {
            "n": 15,
            "mean": mean(loc_vals),
            "sd": stdev(loc_vals),
            "delta": float(delta.mean()),
            "ci_lo": float(lo),
            "ci_hi": float(hi),
        }

    print(
        f"[VERIFY PASS] {checked_identity} main runs satisfy Macro/Old/New identity; "
        f"{checked_pairs} Wilcoxon-Holm + bootstrap pairs (6 per dataset-metric family) and 2 Friedman omnibus tests match artifacts bit-for-bit."
    )
    return no_reextract


# ---------------------------------------------------------------------------
# All 22 empirical LaTeX tables (Tables 3-4, 6-16 & Appendix Tables A.1-A.9)
# ---------------------------------------------------------------------------

def build_empirical_tables(no_reextract: dict[str, dict[str, float]]) -> str:
    tables: list[tuple[str, str, str, str]] = []

    def add_table(name, label, caption, panels, notes="", wide=False, size="footnotesize", section=""):
        float_name, width = ("table*", r"\textwidth") if wide else ("table", r"\columnwidth")
        lines = [
            rf"\begin{{{float_name}}}[tbp]",
            r"\centering",
            rf"\caption{{{caption}}}",
            rf"\label{{tab:{label}}}",
            "\\" + size,
            r"\setlength{\tabcolsep}{3.0pt}",
            r"\renewcommand{\arraystretch}{1.08}",
        ]
        for title, body in panels:
            if title:
                lines.extend([rf"\par\smallskip\textit{{{title}}}\par\smallskip", ""])
            lines += [rf"\begin{{adjustbox}}{{max width={width}}}", body, r"\end{adjustbox}"]
        if notes:
            lines += [r"\par\smallskip", rf"{{\scriptsize\raggedright {notes}\par}}"]
        lines += [rf"\end{{{float_name}}}", ""]
        tables.append((name, f"tab:{label}", section, "\n".join(lines)))

    def add_one(name, label, caption, headings, alignment, data, notes="", **options):
        add_table(name, label, caption, [("", panel(headings, alignment, data))], notes, **options)

    def sort_main(items):
        rank = {m: i for i, m in enumerate(MAIN_ORDER)}
        return sorted(items, key=lambda r: rank.get(r["method"], len(MAIN_ORDER)))

    # Table 3: Dataset characteristics
    add_one(
        "protocol", "protocol", "Dataset characteristics and post-encoding dimensions across 15 seeds",
        ["Dataset", "Source rows", "Features", "Classes", "Test rows"], "lrrrr",
        [
            (r["dataset"], integer(r["rows"]), span(r["features_min"], r["features_max"]),
             r["classes"], span(r["test_rows_min"], r["test_rows_max"]))
            for r in load_rows("table03_datasets")
        ],
        r"Grouped splits approximate 64\%/16\%/20\% for sub-training, validation, and test.",
        section="Table 3 (§4.2)",
    )

    # Table 4: Class introduction schedule
    t4_data = []
    for ds in DATASETS:
        t4_data.append(group_row(ds, 5))
        t4_data.extend(
            (r["stage"], r["id"], esc(r["class"]), integer(r["source_support"]),
             span(r["test_support_min"], r["test_support_max"]))
            for r in load_rows("table04_class_schedule") if r["dataset"] == ds
        )
    add_one(
        "class_stage", "class_stage", "Reference class introduction schedule and per-seed test support across 15 seeds",
        ["Stage", "ID", "Class", "Source", "Test"], "rrlrr", t4_data,
        "Source and Test report record counts. Original dataset class labels are retained verbatim.",
        size="scriptsize", section="Table 4 (§4.3)",
    )

    # Table 6: Validation hyperparameters
    tuning = load_rows("table06_validation_tuning")
    param_labels = {
        "fedprox-mu": r"$\mu_{\mathrm{prox}}$", "ewc-lambda": r"$\lambda_{\mathrm{EWC}}$",
        "lambda-kd": r"$\lambda_{KD}$", "lambda-proto": r"$\lambda_P$",
        "learning-rate": "Learning rate", "fedprok-translation-weight": "Translation weight",
    }
    t5_data = []
    for method in TUNE_ORDER:
        m_rows = [r for r in tuning if r["method"] == method]
        row = [arm_tex(method), param_labels[m_rows[0]["parameter"]]]
        for ds in DATASETS:
            cands = [r for r in m_rows if r["dataset"] == ds]
            counts = Counter(float(r["value"]) for r in cands if r["selected"] == "True")
            assert sum(counts.values()) == 15 and len(cands) == 45
            row.append(", ".join(f"{v:g} ({counts[v]})" for v in sorted({float(r["value"]) for r in cands})))
        t5_data.append(row)
    add_one(
        "hyperparameters", "hyperparameters", "Validation hyperparameter candidates and per-seed selection counts across 15 seeds",
        ["Method", "Parameter", *DATASETS], "llccc", t5_data,
        "Selection counts appear in parentheses (ties favor the reference candidate). FedAvg + NCM inherits FedAvg choices, and local fine-tuning uses fixed settings.",
        wide=True, section="Table 6 (§4.6)",
    )

    # Table 7: Main 15-seed comparison
    t6_data = []
    main_rows = load_rows("table07_main_results")
    for ds in DATASETS:
        t6_data.append(group_row(ds, 8))
        for r in sort_main([x for x in main_rows if x["dataset"] == ds]):
            t6_data.append([
                arm_tex(r["method"]), num(r["accuracy"], 4), avg_sd(r["macro_f1"], r["macro_f1_sd"], 4),
                num(r["weighted_f1"], 4), num(r["new_class_f1"], 4), num(r["old_class_f1"], 4),
                avg_sd(r["mean_forgetting"], r["forgetting_sd"], 4), num(r["client_macro_f1"], 4),
            ])
    add_one(
        "main_results", "main_results", "Final-round class-incremental intrusion detection results across 15 seeds",
        ["Method", "Accuracy", "Macro-F1", "Weighted-F1", "New-F1", "Old-F1", "Forgetting", "Client F1"],
        "lrrrrrrr", t6_data,
        r"Macro-F1 and forgetting report mean $\pm$ sample SD, while remaining columns report means. Client F1 denotes sample-weighted client-level macro-F1.",
        wide=True, size="scriptsize", section="Table 7 (§5.1)",
    )

    # Table 8: Homogenized 36 paired Wilcoxon-Holm comparisons (6 per dataset-metric family) & Friedman tests
    paired_idx = {
        (r["dataset"], r["metric"], r["reference"]): r for r in load_rows("table08_wilcoxon_holm")
    }
    paired_order = ("FedACM Simple", "FedAvg + NCM", "FedProK (adapted)", "FedProto", "FedAvg", "FedProx")
    friedman_idx = {r["metric"]: r for r in load_rows("table08_friedman_tests")}

    def fmt_pholm(val: object) -> str:
        s = p_value_tex(val)
        if float(val) < 0.05:
            if s.startswith("$") and s.endswith("$"):
                return r"$\mathbf{" + s[1:-1] + "}$"
            return r"\textbf{" + s + "}"
        return s

    t8_lines = [
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{\textbf{Macro-F1}} & \multicolumn{4}{c}{\textbf{Forgetting}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
        cells(hdr(lbl) for lbl in (
            "Reference", r"$\Delta$", r"95\% CI", "$p$", r"$p_{\mathrm{Holm}}$",
            r"$\Delta$", r"95\% CI", "$p$", r"$p_{\mathrm{Holm}}$",
        )),
        r"\midrule",
    ]
    for ds in DATASETS:
        t8_lines.append(group_row(ds, 9))
        for arm in paired_order:
            rf1 = paired_idx[ds, "macro_f1", arm]
            rfg = paired_idx[ds, "mean_forgetting", arm]
            t8_lines.append(cells([
                arm_tex(arm),
                signed(rf1["delta_pp"], 2), ci_str(rf1["ci95_low_pp"], rf1["ci95_high_pp"]),
                p_value_tex(rf1["p"]), fmt_pholm(rf1["p_holm"]),
                signed(rfg["delta_pp"], 2), ci_str(rfg["ci95_low_pp"], rfg["ci95_high_pp"]),
                p_value_tex(rfg["p"]), fmt_pholm(rfg["p_holm"]),
            ]))
    f_f1, f_fg = friedman_idx["macro_f1"], friedman_idx["mean_forgetting"]
    t8_lines.extend([
        group_row("Friedman test across datasets (dataset average per seed)", 9),
        (
            rf"Nine federated methods & "
            rf"\multicolumn{{4}}{{c}}{{$\chi^2_F={num(f_f1['statistic'], 2)}$,\quad $p={p_value_tex(f_f1['p']).strip('$')}$}} & "
            rf"\multicolumn{{4}}{{c}}{{$\chi^2_F={num(f_fg['statistic'], 2)}$,\quad $p={p_value_tex(f_fg['p']).strip('$')}$}} \\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
    ])
    add_table(
        "statistical", "statistical",
        "Per-dataset paired Wilcoxon comparisons against FedACM and cross-dataset Friedman tests across 15 seeds",
        [("", "\n".join(t8_lines))],
        r"$\Delta$ denotes FedACM minus reference in percentage points ($\Delta>0$ favors FedACM for macro-F1, $\Delta<0$ for forgetting), with 95\% percentile bootstrap CIs. Unadjusted ($p$) and Holm--Bonferroni-adjusted ($p_{\mathrm{Holm}}$) Wilcoxon values are computed within each 6-comparison dataset--metric family, with bold marking $p_{\mathrm{Holm}}<0.05$.",
        wide=True, size="scriptsize", section="Table 8 (§5.1)",
    )

    # Table 9: Binary IDS metrics
    t9_data = []
    ids_rows = load_rows("table09_binary_ids_metrics")
    for ds in DATASETS:
        t9_data.append(group_row(ds, 3))
        for r in sort_main([x for x in ids_rows if x["dataset"] == ds]):
            t9_data.append((arm_tex(r["method"]), avg_sd(r["benign_fpr"], r["benign_fpr_sd"], 4),
                            avg_sd(r["attack_recall"], r["attack_recall_sd"], 4)))
    add_one(
        "ids_operating_metrics", "ids_operating_metrics",
        r"Final-round benign false positive rate and binary attack recall across 15 seeds (mean $\pm$ SD)",
        ["Method", "Benign FPR", "Attack recall"], "lrr", t9_data,
        r"All non-benign classes are grouped as attacks. In RT-IoT2022, benign traffic comprises MQTT\_Publish, Thing\_Speak, and Wipro\_bulb.",
        size="scriptsize", section="Table 9 (§5.2)",
    )

    # Table 10: Static & incremental references
    lookup_ub = {(r["setting"], r["dataset"]): r for r in load_rows("table10_static_references")}
    refs = ("Centralized static", "FedAvg static", "FedAvg incremental", "FedACM incremental")
    add_one(
        "upper_bounds", "upper_bounds", r"Static and incremental global macro-F1 references across five seeds (mean $\pm$ SD)",
        ["Setting", *DATASETS], "lccc",
        [(lbl, *(avg_sd(lookup_ub[lbl, d]["mean"], lookup_ub[lbl, d]["sd"]) for d in DATASETS)) for lbl in refs],
        "Centralized static uses 30 epochs, while FedAvg static runs ten rounds in one stage.",
        section="Table 10 (§5.2)",
    )

    # Table 11: Communication & runtime scalability
    comm_src = load_rows("table11_communication_cost")
    comm_rows = []
    for ds in DATASETS:
        ds_comm = [r for r in comm_src if r["dataset"] == ds]
        param_str = grouped_num(ds_comm[0]["parameters"], 1)
        comm_rows.append(
            rf"\addlinespace[2pt]\rowcolor{{black!7}}\multicolumn{{8}}{{@{{}}l}}{{\textbf{{\textit{{{ds}}}}} ({param_str} model parameters)}} \\"
        )
        for clients in ("10", "200"):
            for m_idx, method in enumerate(("FedAvg", "FedACM")):
                r = next(x for x in ds_comm if x["clients"] == clients and x["method"] == method)
                comm_rows.append((
                    clients if m_idx == 0 else "",
                    arm_tex(method),
                    num(float(r["downlink_bytes"]) / 1e6, 2),
                    num(float(r["uplink_bytes"]) / 1e6, 2),
                    num(r["total_mb"], 2),
                    num(float(r["reextraction_bytes"]) / 1e6, 2),
                    integer(r["memory_bytes"]),
                    "--" if method == "FedAvg" else num(r["pct_vs_fedavg"], 2),
                ))
    time_src = load_rows("table11_runtime_scalability")
    time_rows = []
    for clients in ("10", "200"):
        for m_idx, method in enumerate(("FedAvg", "FedACM")):
            r = next(x for x in time_src if x["clients"] == clients and x["method"] == method)
            time_rows.append((
                clients if m_idx == 0 else "",
                arm_tex(method),
                avg_sd(r["total_seconds"], r["total_seconds_sd"], 2),
                *(num(r[k], 3) for k in (
                    "fit_seconds", "reextraction_seconds", "model_aggregation_seconds", "memory_update_seconds",
                    "client_eval_seconds", "weighted_client_train_seconds", "weighted_client_extract_seconds",
                )),
            ))
    add_table(
        "scalability", "scalability",
        "Logical tensor communication (five-seed mean) and Edge-IIoTset simulated runtime (seed 42, three repetitions) by federation size",
        [
            ("Logical tensor payload over ten rounds", panel(
                ["Clients", "Method", "Down (MB)", "Up (MB)", "Total (MB)", "Re-extr. (MB)", "Memory (B)", r"$\Delta$ (\%)"],
                "rlrrrrrr", comm_rows,
            )),
            ("Edge-IIoTset simulated runtime (seconds)", panel(
                ["Clients", "Method", "Total", "Fit", "Re-extr.", "Model agg.", "Memory update", "Client eval.", "Train$^a$", "Extract$^a$"],
                "rlrrrrrrrr", time_rows,
            )),
        ],
        r"Total MB includes re-extraction ($1\,\mathrm{MB}=10^6$ bytes), Memory reports the final per-client payload in bytes (B), and $\Delta$ is the total-communication overhead of FedACM relative to FedAvg. $^a$Client-size-weighted diagnostic phase totals summed across rounds.",
        wide=True, size="scriptsize", section="Table 11 (§5.3)",
    )

    # Table 12: Component ablations (including No global re-extraction from per-run outputs)
    abl_rows = load_rows("table12_ablations")
    t11_data = []
    for ds in DATASETS:
        t11_data.append(group_row(ds, 5))
        ds_abls = [r for r in abl_rows if r["dataset"] == ds]
        by_name = {r["setting"]: r for r in ds_abls}
        nr = no_reextract[ds]
        ordered = [
            "Full",
            "No memory",
            "Linear head",
            "No global re-extraction",
            "Support only",
            "No drift correction",
            "No proximal term",
            "No distillation",
            "No prototype alignment",
            "No prototype margin",
        ]
        for key in ordered:
            if key == "No global re-extraction":
                t11_data.append((
                    key, str(nr["n"]), avg_sd(nr["mean"], nr["sd"], 4),
                    signed(100.0 * nr["delta"], 2), ci_str(nr["ci_lo"], nr["ci_hi"], 100.0),
                ))
            else:
                rec = by_name[key]
                t11_data.append((
                    key, rec["n"], avg_sd(rec["mean"], rec["sd"], 4),
                    "--" if key == "Full" else signed(100.0 * float(rec["delta_vs_full"]), 2),
                    "--" if key == "Full" else ci_str(rec["ci95_low_delta"], rec["ci95_high_delta"], 100.0),
                ))
    add_one(
        "ablations", "ablations", r"Component ablations of FedACM (mean $\pm$ SD) and paired macro-F1 differences ($\Delta$, 95\% bootstrap CI)",
        ["Variant", "$n$", "Macro-F1", r"$\Delta$ (pp)", r"95\% CI (pp)"], "lrrrr", t11_data,
        r"$\Delta$ compares each variant against Full on matched seeds. Matched five-seed Full means are 0.5156 (Edge-IIoTset), 0.6949 (RT-IoT2022), and 0.7228 (X-IIoTID).",
        size="scriptsize", section="Table 12 (§5.4)",
    )

    # Table 13: RACA factor analysis & federation size
    factors = load_rows("table13_raca_factors")
    flookup = {(r["setting"], r["alpha"]): r for r in factors}
    f_names = list(dict.fromkeys(r["setting"] for r in factors))
    f_data = [(n, *(avg_sd(flookup[n, a]["mean"], flookup[n, a]["sd"], 4) for a in ("0.3", "0.7"))) for n in f_names]
    eco_data = [
        (r["dataset"], r["clients"], num(r["full"], 4), num(r["support_only"], 4), signed(100.0 * float(r["delta"]), 2))
        for r in load_rows("table13_raca_federation_size")
    ]
    add_table(
        "raca_analysis", "raca_analysis",
        "Reliability-weighting factor analysis on Edge-IIoTset and federation-size comparison against support weighting (five seeds, global macro-F1)",
        [
            ("Edge-IIoTset factor analysis", panel(["Variant", r"$\alpha_D=0.3$", r"$\alpha_D=0.7$"], "lcc", f_data)),
            (r"Federation size at $\alpha_D=0.3$", panel(["Dataset", "Clients", "Full", "Support", r"$\Delta$ (pp)"], "lrrrr", eco_data)),
        ],
        r"Bottom-panel $\Delta$ denotes Full minus support-only aggregation.",
        size="scriptsize", section="Table 13 (§5.4)",
    )

    # Table 14: Zero recurrence (p=0) & exploratory interventions
    z_data = [
        (arm_tex(r["method"]), num(r["macro_f1_p035"], 4), avg_sd(r["macro_f1_p0"], r["macro_f1_sd_p0"], 4),
         num(r["old_class_f1_p0"], 4), num(r["new_class_f1_p0"], 4), num(r["mean_forgetting_p0"], 4))
        for r in load_rows("table14_zero_recurrence_methods")
    ]
    p_data = [
        (r["exploratory_intervention"], f"{float(r['p']):g}", avg_sd(r["macro_f1"], r["macro_f1_sd"], 4),
         num(r["old_class_f1"], 4), num(r["new_class_f1"], 4))
        for r in load_rows("table14_zero_recurrence_probes")
    ]
    add_table(
        "zero_recurrence", "zero_recurrence", "Effect of global absence of previously introduced classes ($p=0$) on X-IIoTID across five seeds",
        [
            ("Matched control across methods", panel(["Method", "$p=0.35$", "Macro-F1 ($p=0$)", "Old-F1", "New-F1", "Forgetting"], "lccccc", z_data)),
            ("Exploratory FedACM interventions", panel(["Intervention", "$p$", "Macro-F1", "Old-F1", "New-F1"], "lcccc", p_data)),
        ],
        "Both settings evaluate all seen classes.",
        size="scriptsize", section="Table 14 (§5.5)",
    )

    # Table 15 & 16: Heterogeneity & communication budget sweeps
    for name, label, caption, src, levels, methods, sec in [
        ("alpha", "alpha", r"Global macro-F1 (mean $\pm$ SD, five seeds) across Dirichlet heterogeneity concentrations $\alpha_D$",
         "table15_heterogeneity_alpha", ["0.05", "0.3", "1.0"], ("FedACM", "FedProto", "FedAvg"), "Table 15 (§5.5)"),
        ("rounds", "rounds", r"Global macro-F1 (mean $\pm$ SD, five seeds) across communication budgets per stage",
         "table16_communication_budget", ["2", "5", "10"], ("FedACM", "FedAvg", "FedProto", "FedProK (adapted)"), "Table 16 (§5.5)"),
    ]:
        lkp = {(r["dataset"], r["arm"], r["setting"]): r for r in load_rows(src)}
        s_data = []
        for ds in DATASETS:
            s_data.append(group_row(ds, 1 + len(levels)))
            for m in methods:
                s_data.append([arm_tex(m), *(avg_sd(lkp[ds, m, lv]["mean"], lkp[ds, m, lv]["sd"]) for lv in levels)])
        add_one(name, label, caption, ["Method", *levels], "l" + "c" * len(levels), s_data,
                "Validation-selected hyperparameters remain fixed across settings.", size="scriptsize", section=sec)

    # Table A.1: Split audit (seed 42) from artifacts/manifests/
    a1_data = []
    for ds, slug in zip(DATASETS, DATASET_SLUGS, strict=True):
        conf = json.loads((MANIFESTS_DIR / slug / "seed-42" / "test" / "metadata.json").read_text(encoding="utf-8"))
        sp = conf["split"]
        a1_data.append((
            ds, *(integer(sp["rows"][k]) for k in ("train", "validation", "test")),
            integer(sp["groups_crossing_partitions"]),
            integer(conf["evaluation_vectors_also_in_training_after_transform"]),
        ))
    add_one(
        "split_audit", "split_audit", "Canonical duplicate grouping and post-transform vector overlap (seed 42)",
        ["Dataset", "Subtrain", "Val.", "Test", "Cross-split groups", "Matching test rows"], "lrrrrr", a1_data,
        "Canonical groups are formed before fitting transformations.", size="scriptsize", section="Table A.1 (Appendix A.1)",
    )

    # Table A.2: Exposure audit
    exposure = load_rows("class_exposure_audit")
    a2_data = []
    for slug, ds in zip(DATASET_SLUGS, DATASETS, strict=True):
        for scenario in ("reference", "no-recurrence"):
            sub = [r for r in exposure if r["dataset"] == slug and r["scenario"] == scenario and r["old_class"] == "True"]
            if not sub:
                continue
            a2_data.append((
                ds, "Reference" if scenario == "reference" else "Zero recurrence",
                len({r["seed"] for r in sub}), len(sub), sum(int(r["records"]) == 0 for r in sub),
                integer(sum(int(r["records"]) for r in sub)),
                integer(sum(int(r["previously_used_rows"]) for r in sub)),
                integer(sum(int(r["reassigned_rows"]) for r in sub)),
            ))
    add_one(
        "exposure_audit", "exposure_audit", "Global absence and cross-client reuse of previously introduced classes across audited seeds",
        ["Dataset", "Scenario", "Seeds", "Class-stages", "Absent", "Exposures", "Previously seen", "Reassigned"],
        "llrrrrrr", a2_data,
        "Counts pool previously introduced classes and stages across audited seeds.",
        wide=True, section="Table A.2 (Appendix A.1)",
    )

    # Table A.3: Paired controls
    controls = load_rows("tableA3_paired_controls")
    c_idx = {(r["dataset"], r["control"], r["method"], r["metric"]): r for r in controls}
    a3_data = []
    for ds in ("Edge-IIoTset", "X-IIoTID"):
        a3_data.append(group_row(ds, 7))
        for r in (x for x in controls if x["dataset"] == ds and x["metric"] == "macro_f1"):
            ctrl, m = r["control"], r["method"]
            if ctrl == "Global encoder":
                continue
            a3_data.append((
                ctrl, arm_tex(m), num(r["reference"], 4), num(r["intervention"], 4),
                signed_sd(100.0 * float(r["delta"]), 100.0 * float(r["delta_sd"]), 2),
                signed(100.0 * float(c_idx[ds, ctrl, m, "old_class_f1"]["delta"]), 2),
                signed(100.0 * float(c_idx[ds, ctrl, m, "new_class_f1"]["delta"]), 2),
            ))
    add_one(
        "paired_controls", "paired_controls", "Matched five-seed paired controls for preprocessing, exposure, learning, and aggregation",
        ["Intervention", "Method", "Ref. F1", "Tested F1", r"$\Delta$ F1 (pp)", r"$\Delta$ Old (pp)", r"$\Delta$ New (pp)"],
        "llrrrrr", a3_data,
        r"Differences ($\Delta$) denote intervention minus matched reference in percentage points.",
        wide=True, size="scriptsize", section="Table A.3 (Appendix A.1)",
    )

    # Table A.4: Prototype diagnostics
    diag = load_rows("prototype_diagnostics")
    geom = [r for r in diag if r["block"] == "geometry"]
    g_keys = [
        ("Local candidate error", "local_candidate_error_l2"),
        ("Global candidate error", "global_candidate_error_l2"),
        ("Same-record encoder displacement", "same_record_drift_l2"),
        ("Fixed-encoder client-mixture shift", "fixed_encoder_mixture_shift_l2"),
        ("Inter-centroid distance", "median_inter_centroid_distance_l2"),
        ("Within-client class dispersion", "mean_local_dispersion_l2"),
        ("Stored memory displacement", "memory_displacement_l2"),
        ("Entropy--error Spearman, support $>5$", "entropy_error_spearman_gt5"),
        ("Entropy--error Spearman, support $=1$", "entropy_error_spearman_n1"),
    ]
    g_data = []
    for lbl, k in g_keys:
        vals = [float(r[k]) for r in geom if r.get(k)]
        if vals:
            lo, hi = np.quantile(vals, [0.1, 0.9])
            g_data.append((lbl, len(vals), math_num(median(vals)), math_interval(lo, hi)))
    s_counts = []
    for blk, lbl in [
        ("geometry", "Reference RACA"), ("singleton", "Fragmented RACA"),
        ("singleton-support", "Fragmented support"), ("noise", "Noisy RACA"),
        ("noise-clean-support", "Clean support"), ("noise-support", "Noisy support"),
    ]:
        sub = [r for r in diag if r["block"] == blk]
        comp = [r for r in sub if r["has_singleton_competition"] == "True"]
        sh = [float(r["singleton_weight_share"]) for r in comp]
        s_counts.append((
            lbl, len(sub), sum(int(r["singletons"]) for r in sub),
            integer(sum(int(r["contributions"]) for r in sub)), len(comp),
            sci_or_fixed(median(sh)) if sh else "--",
            num(median(float(r["max_client_weight"]) for r in sub)),
        ))
    add_table(
        "prototype_diagnostics", "prototype_diagnostics", "Latent geometry and aggregation-weight diagnostics on X-IIoTID across five seeds",
        [
            ("Geometry in the paired re-extraction control", panel(["Quantity", "Class-rounds", "Median", "P10--P90"], "lrrr", g_data)),
            ("Singleton frequency and weight concentration", panel(
                ["Condition", "Class-rounds", "Singletons", "Contributions", "Mixed rounds", "Singleton weight", "Max. weight"],
                "lrrrrrr", s_counts,
            )),
        ],
        r"Distances use unnormalized embeddings and $\ell_2$.",
        wide=True, size="scriptsize", section="Table A.4 (Appendix A.2)",
    )

    # Table A.5: Cost comparators
    a5_data = [
        (arm_tex(r["method"]), avg_sd(r["total_seconds"], r["total_seconds_sd"], 2),
         *(num(r[k], 3) for k in ("fit_seconds", "reextraction_seconds", "client_eval_seconds", "total_mb", "macro_f1_seed42")))
        for r in load_rows("tableA5_cost_comparators_10clients")
    ]
    add_one(
        "cost_comparators", "cost_comparators",
        "Phase-level runtime and communication cost of selected methods on Edge-IIoTset (ten clients, seed 42)",
        ["Method", "Total (s)", "Fit (s)", "Re-extr. (s)", "Client eval. (s)", "Total MB", "Macro-F1"],
        "lrrrrrr", a5_data,
        "Measured with eight workers and one thread per client (SD over three serial repetitions).",
        wide=True, section="Table A.5 (Appendix A.2)",
    )

    # Table A.6: Per-class operating metrics
    classes = load_rows("table04_class_schedule")
    f1_s5 = {(r["dataset"], r["id"]): r for r in load_rows("fig04_per_class_stage_f1") if r["stage"] == "5"}
    ops = [r for r in load_rows("per_class_operating_metrics") if r["block"] == "main" and r["method"] == "FedACM"]
    a6_data = []
    for ds in DATASETS:
        a6_data.append(group_row(ds, 8))
        for r in sorted((x for x in classes if x["dataset"] == ds), key=lambda x: int(x["id"])):
            vals = [o for o in ops if o["dataset"] == ds and o["class"] == r["class"]]
            assert len(vals) == 15
            fr = f1_s5[ds, r["id"]]
            a6_data.append((
                r["id"], esc(r["class"]), span(r["test_support_min"], r["test_support_max"]),
                avg_sd(fr["f1_mean"], fr["f1_sd"], 4), num(mean(float(o["recall"]) for o in vals), 4),
                *(integer(sum(int(o[k]) for o in vals)) for k in ("TP", "FP", "FN")),
            ))
    add_one(
        "class_operating_metrics", "class_operating_metrics",
        "Final-round global class-wise performance of FedACM across 15 seeds",
        ["ID", "Class", "Test support", "F1", "Recall", "TP sum", "FP sum", "FN sum"],
        "rlrrrrrr", a6_data,
        "Means across 15 seeds (sample SD for F1). TP, FP, and FN sum counts across seeded evaluations.",
        wide=True, size="scriptsize", section="Table A.6 (Appendix A.3)",
    )

    # Tables A.7-A.9: Row-normalized confusion matrices (FedACM & FedACM Simple)
    matrices: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for r in load_rows("confusion_matrices"):
        if r["block"] == "main" and r["round"] == "10" and r["method"] in {"FedACM", "FedACM Simple"}:
            matrices[r["dataset"], r["method"]][r["true_class"], r["predicted_class"]] += int(r["count"])
    for idx, (ds, slug) in enumerate(zip(DATASETS, DATASET_SLUGS, strict=True), start=7):
        ordered = sorted((x for x in classes if x["dataset"] == ds), key=lambda x: int(x["id"]))
        ids = [x["id"] for x in ordered]
        names = [x["class"] for x in ordered]
        panels = []
        for method in ("FedACM", "FedACM Simple"):
            cnt = matrices[ds, method]
            mat = [[cnt[actual, pred] for pred in names] for actual in names]
            assert all(sum(row) > 0 for row in mat)
            rows_tex = [(cid, *(num(100.0 * v / sum(row), 1) for v in row)) for cid, row in zip(ids, mat, strict=True)]
            panels.append((method, panel(["True / Pred.", *ids], "r" * (1 + len(ids)), rows_tex)))
        add_table(
            f"confusion_{slug}", f"confusion_{slug}",
            rf"Final-round row-normalized confusion matrices (\%) of FedACM and FedACM Simple on {ds} across 15 seeds",
            panels,
            "Percentages are computed from summed confusion counts over 15 seeds. Raw per-seed counts are stored in artifacts/results/confusion_matrices.csv.gz.",
            wide=True, size="scriptsize", section=f"Table A.{idx} (Appendix A.3)",
        )

    header = [
        "% ============================================================================",
        "% FedACM -- All 22 Empirical LaTeX Tables (Tables 3-4, 6-16, A.1-A.9)",
        "% Generated automatically by scripts/reproduce_tables_and_figures.py",
        "% ============================================================================",
        "",
    ]
    for i, (name, label, sec, _) in enumerate(tables, start=1):
        header.append(f"%   {i:2d}. {sec:28s} | \\label{{{label}}} ({name})")
    header.append("")
    chunks = ["\n".join(header)]
    for i, (name, label, sec, body) in enumerate(tables, start=1):
        chunks.append(f"% --- [{i:02d}/{len(tables)}] {sec} -- {label} ({name}) ---\n{body}")
    return "\n".join(chunks)


# ---------------------------------------------------------------------------
# All 6 empirical vector PDF figures (Figs. 2-5, A.1, A.2)
# ---------------------------------------------------------------------------

def _style_dataset_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#d5d5d5", linewidth=0.48)
    ax.set_axisbelow(True)
    ax.tick_params(length=3.0, width=0.6)
    ax.set_xticks(range(len(DATASETS)), DATASETS)
    ax.set_xlim(-0.5, 2.5)


def generate_figures(fig_dir: Path) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    positions = np.arange(len(DATASETS))
    n_methods = len(METHODS)
    center = 0.5 * (n_methods - 1)

    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 8, "axes.titlesize": 9,
        "axes.linewidth": 0.6, "legend.fontsize": 7.25, "pdf.fonttype": 42,
        "xtick.labelsize": 7.4, "ytick.labelsize": 7.4,
    })

    # Fig. 2: Main F1 and Forgetting comparison
    src2 = {(r["dataset"], r["method"]): r for r in load_rows("fig02_macro_f1_forgetting")}
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.05))
    fig.subplots_adjust(left=0.069, right=0.987, bottom=0.088, top=0.735, wspace=0.16)
    for j, (metric, sd_col, title, ymax, tick) in enumerate([
        ("macro_f1", "macro_f1_sd", "Global macro-F1  $\\uparrow$", 0.8, 0.1),
        ("mean_forgetting", "forgetting_sd", "Forgetting  $\\downarrow$", 0.5, 0.05),
    ]):
        ax = axes[j]
        for i, method in enumerate(METHODS):
            vals = [float(src2[ds, method][metric]) for ds in DATASETS]
            devs = [float(src2[ds, method][sd_col]) for ds in DATASETS]
            ymax = max(ymax, max(np.array(vals) + np.array(devs)))
            ax.errorbar(
                positions + (i - center) * 0.088, vals, yerr=devs, fmt=SYMBOLS[i], label=arm_fig(method),
                ms=4.8 if i == 0 else 3.8, color=COLORS[i], mfc=COLORS[i] if i == 0 else "white",
                mec=COLORS[i], mew=0.85, elinewidth=0.9 if i == 0 else 0.68, capsize=1.8, capthick=0.75,
            )
        _style_dataset_axes(ax)
        ax.set_xlim(-0.52, 2.52)
        ax.set_title(title, pad=6)
        ax.set_ylim(0, np.ceil((ymax - 1e-10) / tick) * tick)
        ax.yaxis.set_major_locator(MultipleLocator(tick))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f" if j == 0 else "%.2f"))
    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, handlelength=1.1,
               columnspacing=1.15, labelspacing=0.35, bbox_to_anchor=(0.5, 1.0), borderaxespad=0.15)
    p2 = fig_dir / "main_f1_comparison.pdf"
    fig.savefig(p2)
    plt.close(fig)
    written.append(p2)

    # Fig. 3: Stability-Plasticity breakdown
    src3 = {(r["dataset"], r["method"]): r for r in load_rows("fig03_stability_plasticity")}
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.80))
    fig.subplots_adjust(left=0.069, right=0.987, bottom=0.095, top=0.710, wspace=0.265)
    for j, (metric, title, ymax, tick) in enumerate([
        ("new_class_f1", "Global new-class F1  $\\uparrow$", 1.0, 0.2),
        ("old_class_f1", "Global old-class F1  $\\uparrow$", 0.8, 0.1),
        ("mean_forgetting", "Global forgetting  $\\downarrow$", 0.4, 0.05),
    ]):
        ax = axes[j]
        for i, method in enumerate(METHODS):
            vals = np.array([float(src3[ds, method][metric]) for ds in DATASETS])
            xs = positions + (i - center) * 0.084
            ax.bar(xs, vals, width=0.082, color=COLORS[i], edgecolor="#242424", linewidth=0.45, label=arm_fig(method))
            if np.any(vals == 0):
                ax.scatter(xs[vals == 0], np.full(int(np.sum(vals == 0)), ymax * 0.01),
                           marker="x", color=COLORS[i], s=9, linewidth=0.7)
        _style_dataset_axes(ax)
        ax.set_xlim(-0.52, 2.52)
        ax.tick_params(axis="x", labelsize=6.7)
        ax.set_title(title, pad=6)
        ax.set_ylim(0, ymax + 0.001)
        ax.yaxis.set_major_locator(MultipleLocator(tick))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f" if j == 2 else "%.1f"))
    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, handlelength=1.6,
               handletextpad=0.25, columnspacing=0.95, labelspacing=0.35, bbox_to_anchor=(0.5, 1.0), borderaxespad=0.15)
    p3 = fig_dir / "stability_plasticity.pdf"
    fig.savefig(p3)
    plt.close(fig)
    written.append(p3)

    # Fig. 4: Per-class stage F1 heatmap
    src4 = load_rows("fig04_per_class_stage_f1")
    counts = load_rows("table04_class_schedule")
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 3.0))
    fig.subplots_adjust(left=0.058, right=0.888, bottom=0.123, top=0.922, wspace=0.137)
    cmap = plt.get_cmap("Blues").with_extremes(bad="#e4e4e4")
    for j, ds in enumerate(DATASETS):
        sched = [r for r in counts if r["dataset"] == ds]
        n_cls = len(sched)
        rare = int(min(sched, key=lambda x: int(x["source_support"]))["id"])
        vals = np.full((n_cls, 5), np.nan)
        for row in (r for r in src4 if r["dataset"] == ds):
            vals[int(row["id"]), int(row["stage"]) - 1] = float(row["f1_mean"])
        ax = axes[j]
        mesh = ax.pcolormesh(vals, cmap=cmap, vmin=0, vmax=1, edgecolors="white", linewidth=0.38)
        ax.set_ylim(n_cls, 0)
        ax.set_xticks(np.arange(5) + 0.5, [f"S{k}" for k in range(1, 6)])
        ax.set_yticks(np.arange(n_cls) + 0.5, [f"{k}*" if k == rare else str(k) for k in range(n_cls)])
        ax.get_yticklabels()[rare].set(color="#b3211c", fontweight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=2, labelsize=7.4)
        ax.set_title(ds, pad=2, fontsize=9.6)
        ax.set_xlabel("Stage", labelpad=1)
        if j == 0:
            ax.set_ylabel("Class ID", labelpad=1)
        for k, stage in np.ndindex(vals.shape):
            v = vals[k, stage]
            if np.isfinite(v):
                ax.text(stage + 0.5, k + 0.5, f"{v:.2f}", ha="center", va="center", fontsize=7.1,
                        color="white" if v >= 0.59 else "#151515")
        ax.add_patch(Rectangle((0, rare), 5, 1, fill=False, edgecolor="#b3211c", linewidth=0.65, zorder=3))
    bar = fig.colorbar(mesh, cax=fig.add_axes((0.911, 0.123, 0.0127, 0.799)), ticks=[0, 0.25, 0.5, 0.75, 1], format="%.2f")
    bar.ax.tick_params(length=2, pad=2)
    bar.outline.set_visible(False)
    bar.set_label("Global F1")
    p4 = fig_dir / "per_class_stage_f1.pdf"
    fig.savefig(p4)
    plt.close(fig)
    written.append(p4)

    # Fig. 5: Cost breakdown & Pareto frontier
    comp_cost = {r["method"]: r for r in load_rows("tableA5_cost_comparators_10clients")}
    scale_cost = {(int(r["clients"]), r["method"]): r for r in load_rows("table11_runtime_scalability")}
    comm_200 = {
        r["method"]: float(r["total_mb"])
        for r in load_rows("table11_communication_cost")
        if r["dataset"] == "Edge-IIoTset" and int(r["clients"]) == 200
    }
    main_edge = {r["method"]: r for r in load_rows("table07_main_results") if r["dataset"] == "Edge-IIoTset"}
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.15, 3.05), gridspec_kw={"width_ratios": [1.28, 1.0]})
    fig.subplots_adjust(left=0.165, right=0.982, bottom=0.15, top=0.80, wspace=0.31)
    bar_entries = [
        ("FedAvg", 10, comp_cost["FedAvg"], float(comp_cost["FedAvg"]["total_mb"])),
        ("FedProK (adapted)", 10, comp_cost["FedProK (adapted)"], float(comp_cost["FedProK (adapted)"]["total_mb"])),
        ("FedAvg + NCM", 10, comp_cost["FedAvg + NCM"], float(comp_cost["FedAvg + NCM"]["total_mb"])),
        ("FedACM", 10, comp_cost["FedACM"], float(comp_cost["FedACM"]["total_mb"])),
        ("FedACM Simple", 10, comp_cost["FedACM Simple"], float(comp_cost["FedACM Simple"]["total_mb"])),
        None,
        ("FedAvg", 200, scale_cost[200, "FedAvg"], comm_200["FedAvg"]),
        ("FedACM", 200, scale_cost[200, "FedACM"], comm_200["FedACM"]),
    ]
    seg_colors = ["#285985", "#d96b27", "#3a9c92", "#bfc8d1"]
    seg_labels = ["Local fit", "Global re-extraction", "Client eval.", "Agg. & overhead"]
    y_pos, y_lbls = [], []
    for idx_b, entry in enumerate(bar_entries):
        if entry is None:
            ax_l.axhline(idx_b, color="#999999", lw=0.65, ls="--")
            continue
        m_name, n_cl, rec, mb = entry
        tot = float(rec["total_seconds"])
        sd = float(rec["total_seconds_sd"])
        fit_t = float(rec["fit_seconds"])
        reex_t = float(rec["reextraction_seconds"])
        ev_t = float(rec["client_eval_seconds"])
        other_t = max(0.0, tot - fit_t - reex_t - ev_t)
        left = 0.0
        for val, col in zip((fit_t, reex_t, ev_t, other_t), seg_colors):
            ax_l.barh(idx_b, val, left=left, height=0.62, color=col, edgecolor="white", linewidth=0.4)
            left += val
        ax_l.errorbar(tot, idx_b, xerr=sd, fmt="none", ecolor="#1a1a1a", elinewidth=0.8, capsize=2.0, capthick=0.7, zorder=4)
        mb_str = f"{mb:.0f} MB" if mb >= 100 else f"{mb:.1f} MB"
        ax_l.text(tot + sd + 0.45, idx_b, f"{tot:.1f} s ({mb_str})", va="center", ha="left", fontsize=6.4, color="#222222")
        y_pos.append(idx_b)
        y_lbls.append(("FedProK" if m_name == "FedProK (adapted)" else f"{arm_fig(m_name)}") if n_cl == 10 else f"{arm_fig(m_name)} (200)")
    ax_l.set_yticks(y_pos, y_lbls)
    ax_l.invert_yaxis()
    ax_l.set_xlim(0, 39.5)
    ax_l.set_xlabel("Mean wall-clock time (s)", labelpad=3)
    ax_l.set_title("(a) Phase breakdown (Edge-IIoTset, 8 workers)", pad=6, fontsize=8.3)
    ax_l.spines[["top", "right"]].set_visible(False)
    ax_l.grid(axis="x", color="#dedede", linewidth=0.45)
    ax_l.set_axisbelow(True)
    ax_l.text(38.8, 4.72, "10 clients", ha="right", va="bottom", fontsize=6.4, style="italic", color="#555555")
    ax_l.text(38.8, 5.28, "200 clients", ha="right", va="top", fontsize=6.4, style="italic", color="#555555")
    ax_l.legend(handles=[Patch(facecolor=c, edgecolor="white", label=l) for c, l in zip(seg_colors, seg_labels)],
                loc="lower center", bbox_to_anchor=(0.47, 1.07), ncol=2, frameon=False, fontsize=6.6,
                handlelength=1.1, columnspacing=0.85, labelspacing=0.25)

    pareto_methods = ("FedAvg", "FedProK (adapted)", "FedAvg + NCM", "FedACM", "FedACM Simple")
    m_to_idx = {m: i for i, m in enumerate(METHODS)}
    frontier = []
    for m in pareto_methods:
        rec = comp_cost[m]
        x, xsd = float(rec["total_seconds"]), float(rec["total_seconds_sd"])
        y, ysd = float(main_edge[m]["macro_f1"]), float(main_edge[m]["macro_f1_sd"])
        ci = m_to_idx[m]
        ax_r.errorbar(
            x, y, xerr=xsd, yerr=ysd, fmt=SYMBOLS[ci], color=COLORS[ci],
            mfc=COLORS[ci] if ci == 0 else "white", mec=COLORS[ci], mew=1.0 if ci == 0 else 0.88,
            ms=5.3 if ci == 0 else 4.5, elinewidth=0.85 if ci == 0 else 0.68, capsize=1.8, capthick=0.7,
            zorder=5 if ci == 0 else 4,
        )
        if m != "FedACM Simple":
            frontier.append((x, y))
    frontier.sort(key=lambda t: t[0])
    ax_r.plot([p[0] for p in frontier], [p[1] for p in frontier], color="#555555", ls="--", lw=0.8, alpha=0.65, zorder=2, label="Pareto frontier")
    offsets = {
        "FedAvg": (20.75, 0.405, "left"), "FedProK (adapted)": (25.10, 0.255, "left"),
        "FedAvg + NCM": (20.75, 0.560, "left"), "FedACM": (28.95, 0.622, "right"),
        "FedACM Simple": (29.05, 0.410, "right"),
    }
    for m in pareto_methods:
        rec = comp_cost[m]
        x, y, mb = float(rec["total_seconds"]), float(main_edge[m]["macro_f1"]), float(rec["total_mb"])
        tx, ty, ha = offsets[m]
        ci = m_to_idx[m]
        short_lbl = "FedProK\n" if m == "FedProK (adapted)" else ("FedACM Simple\n" if m == "FedACM Simple" else f"{arm_fig(m)} ")
        ax_r.annotate(
            f"{short_lbl}({mb:.1f} MB)", xy=(x, y), xytext=(tx, ty), ha=ha, va="center",
            fontsize=6.0, color=COLORS[ci], fontweight="bold" if m == "FedACM" else "normal",
            arrowprops=dict(arrowstyle="-", color=COLORS[ci], lw=0.5, shrinkA=1, shrinkB=3),
        )
    ax_r.set_xlim(20.4, 29.3)
    ax_r.set_ylim(0.10, 0.66)
    ax_r.xaxis.set_major_locator(MultipleLocator(2))
    ax_r.yaxis.set_major_locator(MultipleLocator(0.1))
    ax_r.set_xlabel("10-client runtime (s, seed 42)", labelpad=3)
    ax_r.set_ylabel("Global Macro-F1 (15-seed mean)", labelpad=3)
    ax_r.set_title("(b) Runtime vs. macro-F1 (10 clients)", pad=6, fontsize=8.3)
    ax_r.spines[["top", "right"]].set_visible(False)
    ax_r.grid(color="#dedede", linewidth=0.45)
    ax_r.set_axisbelow(True)
    ax_r.legend(loc="lower right", frameon=False, fontsize=6.6)
    p5 = fig_dir / "cost_pareto_breakdown.pdf"
    fig.savefig(p5)
    plt.close(fig)
    written.append(p5)

    # Fig. A.1: Round-wise learning curves
    curves: dict[tuple[str, int, str], list[dict[str, str]]] = defaultdict(list)
    for row in load_rows("figA1_learning_curves"):
        curves[row["dataset"], int(row["rounds_per_stage"]), row["method"]].append(row)
    fig, axes = plt.subplots(3, 3, figsize=(7.15, 5.50), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.08, top=0.86, wspace=0.18, hspace=0.45)
    lc_colors = {"FedACM": COLORS[0], "FedProto": COLORS[4], "FedAvg": COLORS[-1], "FedProK (adapted)": COLORS[3]}
    for i, ds in enumerate(DATASETS):
        for j, budget in enumerate((2, 5, 10)):
            ax = axes[i, j]
            for method, col in lc_colors.items():
                pts = sorted(curves[ds, budget, method], key=lambda r: int(r["round"]))
                x = [int(r["round"]) for r in pts]
                y = np.array([float(r["macro_f1_mean"]) for r in pts])
                sd = np.array([float(r["sd"]) for r in pts])
                ax.plot(x, y, color=col, linewidth=1.1, label=arm_fig(method))
                ax.fill_between(x, np.maximum(0, y - sd), np.minimum(1, y + sd), color=col, alpha=0.12, linewidth=0)
            for stage in range(1, 5):
                ax.axvline(budget * stage + 0.5, color="#979797", linewidth=0.55, linestyle=":")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(1 - 0.025 * 5 * budget, 5 * budget + 0.025 * 5 * budget)
            ax.set_xticks([budget * s for s in range(1, 6)])
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{ds} · {budget} rounds/stage", fontsize=7.1, pad=4)
            ax.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel("Macro-F1")
            if i == 2:
                ax.set_xlabel("Round")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.99))
    pa1 = fig_dir / "learning_curves.pdf"
    fig.savefig(pa1)
    plt.close(fig)
    written.append(pa1)

    # Fig. A.2: Prototype geometry & weight concentration diagnostics
    diag = load_rows("prototype_diagnostics")
    geom = [r for r in diag if r["block"] == "geometry"]
    geom_specs = [
        ("Inter-centroid distance", "median_inter_centroid_distance_l2", "#17969e"),
        ("Local-enc. candidate error", "local_candidate_error_l2", "#c64e54"),
        ("Global-enc. candidate error", "global_candidate_error_l2", "#1f4e79"),
        ("Same-record encoder displacement", "same_record_drift_l2", "#d07a2d"),
        ("Fixed-enc. mixture shift", "fixed_encoder_mixture_shift_l2", "#5aa6d8"),
        ("Within-client dispersion", "mean_local_dispersion_l2", "#6b6b6b"),
        ("Stored memory displacement", "memory_displacement_l2", "#8e5ea2"),
    ]
    fig, (ax_g, ax_w) = plt.subplots(1, 2, figsize=(7.15, 3.22), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.275, right=0.986, bottom=0.155, top=0.805, wspace=0.56)
    ax_g.axvline(1.0, color="#3a3a3a", lw=0.8, ls="--", zorder=1)
    ax_g.text(0.78, 0.02, r"$m = \tau = 1$", ha="right", va="center", fontsize=6.3, color="#3a3a3a", style="italic")
    for idx_g, (lbl, col_key, col) in enumerate(geom_specs):
        vals = [float(r[col_key]) for r in geom if r.get(col_key)]
        q10, q25, q50, q75, q90 = np.quantile(vals, [0.10, 0.25, 0.50, 0.75, 0.90])
        ax_g.plot([q10, q90], [idx_g, idx_g], color=col, lw=1.05, zorder=2)
        ax_g.plot([q10, q10], [idx_g - 0.11, idx_g + 0.11], color=col, lw=0.8, zorder=2)
        ax_g.plot([q90, q90], [idx_g - 0.11, idx_g + 0.11], color=col, lw=0.8, zorder=2)
        ax_g.add_patch(Rectangle((q25, idx_g - 0.21), q75 - q25, 0.42, facecolor=col, alpha=0.28, edgecolor=col, linewidth=0.85, zorder=3))
        ax_g.scatter([q50], [idx_g], marker="o", s=22, color=col, edgecolors="white", linewidths=0.45, zorder=5)
        med_txt = f"{q50:.4f}" if q50 < 0.005 else (f"{q50:.3f}" if q50 < 0.05 else f"{q50:.2f}")
        ax_g.text(q90 * 1.24, idx_g, med_txt, va="center", ha="left", fontsize=6.1, color=col, fontweight="bold",
                  bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.88), zorder=6)
    ax_g.set_xscale("log")
    ax_g.set_xlim(2e-5, 36.0)
    ax_g.set_yticks(range(len(geom_specs)), [s[0] for s in geom_specs])
    ax_g.invert_yaxis()
    ax_g.xaxis.set_major_locator(LogLocator(base=10.0, numticks=7))
    ax_g.set_xlabel("Latent $\\ell_2$ distance (median, IQR, P10\u2013P90)", labelpad=3)
    ax_g.set_title("(a) Latent geometry on X-IIoTID", pad=6, fontsize=8.3)
    ax_g.spines[["top", "right"]].set_visible(False)
    ax_g.grid(axis="x", color="#e2e2e2", linewidth=0.45)
    ax_g.set_axisbelow(True)
    ax_g.legend(handles=[
        Line2D([0], [0], color="#444444", lw=1.05, label="P10\u2013P90"),
        Patch(facecolor="#444444", alpha=0.28, edgecolor="#444444", lw=0.8, label="IQR"),
        Line2D([0], [0], marker="o", color="none", mfc="#444444", mec="white", ms=5.0, label="Median"),
    ], loc="lower center", bbox_to_anchor=(0.48, 1.07), ncol=3, frameon=False, fontsize=6.4, handlelength=1.1, columnspacing=0.75)

    conds = [
        ("geometry", "Reference RACA"), ("singleton", "Fragmented RACA"), ("noise", "Noisy RACA"),
        None, ("noise-clean-support", "Clean support"), ("noise-support", "Noisy support"), ("singleton-support", "Fragmented support"),
    ]
    w_pos, w_lbls = [], []
    for idx_c, item in enumerate(conds):
        if item is None:
            ax_w.axhline(idx_c, color="#999999", lw=0.6, ls="--")
            continue
        blk, lbl = item
        sub = [r for r in diag if r["block"] == blk]
        comp = [r for r in sub if r["has_singleton_competition"] == "True"]
        sh = [float(r["singleton_weight_share"]) for r in comp]
        mw = [float(r["max_client_weight"]) for r in sub]
        s_q25, s_med, s_q75 = np.quantile(sh, [0.25, 0.50, 0.75])
        m_q25, m_med, m_q75 = np.quantile(mw, [0.25, 0.50, 0.75])
        bh = 0.34
        ax_w.barh(idx_c - bh / 2, s_med, height=bh, color="#c64e54", edgecolor="#222222", linewidth=0.35, zorder=3)
        ax_w.errorbar(s_med, idx_c - bh / 2, xerr=[[s_med - s_q25], [s_q75 - s_med]], fmt="none", ecolor="#1a1a1a", elinewidth=0.75, capsize=1.5, zorder=4)
        ax_w.barh(idx_c + bh / 2, m_med, height=bh, color="#5aa6d8", edgecolor="#222222", linewidth=0.35, zorder=3)
        ax_w.errorbar(m_med, idx_c + bh / 2, xerr=[[m_med - m_q25], [m_q75 - m_med]], fmt="none", ecolor="#1a1a1a", elinewidth=0.75, capsize=1.5, zorder=4)
        if s_med >= 0.01:
            ax_w.text(min(1.01, s_q75) + 0.025, idx_c - bh / 2, f"{s_med:.2f}", va="center", ha="left", fontsize=6.0, color="#a32f35", fontweight="bold")
        else:
            exp = int(np.floor(np.log10(s_med)))
            mant = s_med / (10 ** exp)
            ax_w.text(max(s_q75, 0.01) + 0.025, idx_c - bh / 2, f"{mant:.1f}$\\times 10^{{{exp}}}$", va="center", ha="left", fontsize=5.9, color="#a32f35")
        ax_w.text(min(1.01, m_q75) + 0.025, idx_c + bh / 2, f"{m_med:.2f}", va="center", ha="left", fontsize=6.0, color="#1f4e79")
        w_pos.append(idx_c)
        w_lbls.append(lbl)
    ax_w.set_yticks(w_pos, w_lbls)
    ax_w.invert_yaxis()
    ax_w.set_xlim(0, 1.24)
    ax_w.xaxis.set_major_locator(MultipleLocator(0.25))
    ax_w.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax_w.set_xlabel("Normalized weight (median, IQR)", labelpad=3)
    ax_w.set_title("(b) Singleton & max-client weight", pad=6, fontsize=8.3)
    ax_w.spines[["top", "right"]].set_visible(False)
    ax_w.grid(axis="x", color="#e2e2e2", linewidth=0.45)
    ax_w.set_axisbelow(True)
    ax_w.legend(handles=[
        Patch(facecolor="#c64e54", edgecolor="#222222", lw=0.35, label="Singleton weight (mixed)"),
        Patch(facecolor="#5aa6d8", edgecolor="#222222", lw=0.35, label="Max client weight"),
    ], loc="lower center", bbox_to_anchor=(0.48, 1.07), ncol=1, frameon=False, fontsize=6.4, handlelength=1.1, labelspacing=0.2)
    pa2 = fig_dir / "prototype_diagnostics_plot.pdf"
    fig.savefig(pa2)
    plt.close(fig)
    written.append(pa2)

    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "reproduced")
    parser.add_argument("--verify-only", action="store_true", help="verify statistics and identities without writing files")
    args = parser.parse_args()

    no_reextract = verify_statistics_and_consistency()
    if args.verify_only:
        return 0

    tables_dir = args.output_dir / "tables"
    figures_dir = args.output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    tex_path = tables_dir / "all_empirical_tables.tex"
    tex_path.write_text(build_empirical_tables(no_reextract), encoding="utf-8")
    figs = generate_figures(figures_dir)
    print(f"Wrote 22 empirical LaTeX tables -> {tex_path}")
    print(f"Wrote {len(figs)} empirical PDF figures -> {figures_dir}: {', '.join(f.name for f in figs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
