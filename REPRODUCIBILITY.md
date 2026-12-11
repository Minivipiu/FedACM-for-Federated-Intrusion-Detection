# Reproducibility Guide (FedACM v2.0.1)

This guide maps every artifact, script, and reported table or figure in the manuscript and Supplementary Material to concrete verification commands.

## 1. Artifact inventory (no dataset download required)

| Artifact path | Contents |
|---|---|
| [`artifacts/datasets/sources.json`](artifacts/datasets/sources.json) | Exact source CSV names, byte sizes, release URLs, versions, and SHA-256 digests |
| [`artifacts/manifests/`](artifacts/manifests/) | All 95 preprocessing `metadata.json` manifests (3 datasets × 15 seeds × `{test, validation}` + X-IIoTID 5 seeds × `stage1`), recording schema exclusions, medians, missingness indicators, one-hot categories, scaler parameters, retained feature lists, split row/class counts, overlap counts, and NumPy array SHA-256s |
| [`artifacts/splits/`](artifacts/splits/) | Exact 0/1/2 split assignments (`0`=sub-train, `1`=validation, `2`=test) for all 45 dataset-seed combinations, 2-bit packed into `{edgeiiot,rtiot22,xiiotid}_splits.npz` |
| [`artifacts/configs/seeds.json`](artifacts/configs/seeds.json) | Paired seed schedules (S15, S5, seed 42), block mappings, and matched validation grids |
| [`artifacts/configs/tuning_selections.json`](artifacts/configs/tuning_selections.json) | Complete validation macro-F1 scores and selected hyperparameter candidates for all 8 tunable methods × 3 datasets × 15 seeds |
| [`artifacts/configs/run_configurations.csv.gz`](artifacts/configs/run_configurations.csv.gz) | Sanitized effective `run_config` JSON for every campaign run |
| [`artifacts/results/dataset_profile_inventory.csv`](artifacts/results/dataset_profile_inventory.csv) | Summary inventory of all 95 dataset profiles (rows, feature widths, overlap counts, and manifest SHA-256 digests) |
| [`artifacts/results/per_run_results.csv`](artifacts/results/per_run_results.csv) | Final-round evaluation metrics for every campaign run |
| [`artifacts/results/per_round_metrics.csv`](artifacts/results/per_round_metrics.csv) | Per-round metrics across all runs |
| [`artifacts/results/per_class_round_metrics.csv.gz`](artifacts/results/per_class_round_metrics.csv.gz) | Per-class, per-round F1/recall/support trajectories |
| [`artifacts/results/confusion_matrices.csv.gz`](artifacts/results/confusion_matrices.csv.gz) | Raw unnormalized per-seed confusion matrices across methods and rounds |
| [`artifacts/results/per_class_operating_metrics.csv`](artifacts/results/per_class_operating_metrics.csv) | Per-class TP, FP, FN, recall, and F1 counts |
| [`artifacts/results/prototype_diagnostics.csv`](artifacts/results/prototype_diagnostics.csv) | Latent $\ell_2$ geometry, entropy–error correlations, and RACA singleton weight shares (X-IIoTID) |
| [`artifacts/results/class_exposure_audit.csv`](artifacts/results/class_exposure_audit.csv) | Stage-wise record reuse, global absence, and client reassignment audit |
| [`artifacts/results/class_stage_absence.csv`](artifacts/results/class_stage_absence.csv) | Per-class-stage absence retention records on X-IIoTID across diagnostic and zero-recurrence blocks |
| [`artifacts/results/zero_recurrence_per_seed.csv`](artifacts/results/zero_recurrence_per_seed.csv) | Per-seed paired $p=0.35$ vs. $p=0$ metrics backing Table 14 |
| [`artifacts/results/cost_comparators_per_repetition.csv`](artifacts/results/cost_comparators_per_repetition.csv) | Per-repetition 10-client runtime and communication logs backing Table A.5 |
| [`artifacts/results/cpu_equivalence_extended.csv`](artifacts/results/cpu_equivalence_extended.csv) | Bit-exact equivalence audit of the unified CPU backend (68 unit tests + 28 full runs) |
| [`artifacts/results/`](artifacts/results/) (`table*.csv`, `fig*.csv`) | Aggregated table and figure source CSVs read directly by `scripts/reproduce_tables_and_figures.py` |

## 2. Fast verification from archived artifacts (~15 seconds)

```bash
# 1. Verify all 45 split index archives against manifest SHA-256 digests and split row counts
python data_preparation/unpack_splits.py --verify

# 2. Verify bit-exact equivalence (68 unit tests, max_abs_diff = 0.0) of the unified CPU backend vs. pure PyTorch
python scripts/verify_equivalence.py

# 3. Verify Macro/Old/New identities, recompute Wilcoxon-Holm/bootstrap/Friedman tests,
#    and regenerate all 22 empirical LaTeX tables and all 6 empirical PDF figures
python scripts/reproduce_tables_and_figures.py --output-dir outputs/reproduced
```

## 3. Manuscript table and figure mapping

| Manuscript element | Source artifact(s) | Reproduction command / block |
|---|---|---|
| Table 3 (Datasets & widths) | `artifacts/results/table03_datasets.csv`, `artifacts/manifests/` | `scripts/reproduce_tables_and_figures.py` |
| Table 4 (Class schedule & supports) | `artifacts/results/table04_class_schedule.csv` | `scripts/reproduce_tables_and_figures.py` |
| Table 5 (Shared settings & fixed FedACM parameters) | `fedacm_*/pyproject.toml`, `artifacts/configs/seeds.json` | Fixed configuration summary (non-empirical) |
| Table 6 (Validation grids & selections) | `artifacts/results/table06_validation_tuning.csv`, `artifacts/configs/tuning_selections.json` | `--block tune` (`scripts/run_experiment.py`) |
| Table 7, Figs. 2–4 (Main 15-seed benchmark) | `table07_main_results.csv`, `per_run_results.csv`, `fig02..04*.csv` | `--block main --use-tuned` |
| Table 8 (Wilcoxon–Holm: 36 pairs & Friedman) | `per_run_results.csv`, `table08_wilcoxon_holm.csv`, `table08_friedman_tests.csv` | Recomputed & verified by `reproduce_tables_and_figures.py` (6 pairs/family) |
| Table 9 (Benign FPR & attack recall) | `table09_binary_ids_metrics.csv`, `confusion_matrices.csv.gz` | `--block main --use-tuned` |
| Table 10 (Static upper bounds) | `table10_static_references.csv` | `--block static --use-tuned` & `centralized_upper_bound.py` |
| Table 11, Table A.5, Fig. 5 (Cost & scalability) | `table11_communication_cost.csv`, `table11_runtime_scalability.csv`, `tableA5_cost_comparators_10clients.csv` | `fcl_suite.py --cpu-optimized` (8 workers, 1 thread/client, seed 42) |
| Table 12 (Component ablations) | `table12_ablations.csv`, `per_run_results.csv` | `--block ablation --use-tuned` (`submitted` = No global re-extraction) |
| Table 13 (RACA factors & 10/50/100 clients) | `table13_raca_factors.csv`, `table13_raca_federation_size.csv` | `--block raca --use-tuned` |
| Table 14 (Zero recurrence & probes) | `table14_zero_recurrence_methods.csv`, `table14_zero_recurrence_probes.csv` | `--block absence` & `--block probe` on `xiiotid` |
| Table 15 (Dirichlet heterogeneity $\alpha_D$) | `table15_heterogeneity_alpha.csv` | `--block alpha --use-tuned` |
| Table 16, Fig. A.1 (Communication budgets) | `table16_communication_budget.csv`, `figA1_learning_curves.csv` | `--block rounds --use-tuned` |
| Table A.1 & A.2 (Split & exposure audits) | `artifacts/manifests/*/seed-42/test/metadata.json`, `class_exposure_audit.csv` | `scripts/audit_data_and_exposure.py` |
| Table A.3 (Matched 5-seed controls) | `tableA3_paired_controls.csv` | `--block order`, `replay`, `stage1`, `masked`, `absence`, `singleton`, `noise` |
| Table A.4, Fig. A.2 (Prototype diagnostics) | `prototype_diagnostics.csv` | `--block geometry`, `singleton`, `noise` (`prototype-diagnostics=true`) |
| Tables A.6–A.9 (Per-class & confusion) | `per_class_operating_metrics.csv`, `confusion_matrices.csv.gz` | `--block main --use-tuned` (`capture-confusion=true`) |

## 4. Re-running experiments from raw CSVs

1. Download the three public CSVs and verify paths against `artifacts/datasets/sources.json`.
2. Materialize the desired seeds and profiles:
   ```bash
   python data_preparation/prepare_datasets.py --dataset rtiot22 --seeds 42
   ```
3. Inspect any planned matrix block before running (`--dry-run`):
   ```bash
   python scripts/run_experiment.py --dataset rtiot22 --block main --seeds 42 --use-tuned --dry-run
   ```
4. Execute a run or block:
   ```bash
   python scripts/run_experiment.py --dataset rtiot22 --arm full --seed 42 --use-tuned
   ```
5. Optionally audit prepared splits and stage-wise exposure directly:
   ```bash
   python scripts/audit_data_and_exposure.py --datasets rtiot22 --seeds 42 --output-dir outputs/audits
   ```

## 5. Notes on determinism and hardware portability

- **CPU backend equivalence:** On x86-64 Linux with `g++` and AVX-512/BMI2, `fedacm_ids/_fast_cpu.py` matches standard PyTorch float32 CPU execution bit-for-bit (`max_abs_diff = 0.0` across 68 unit tests and 28 full 10-round simulations documented in `artifacts/results/cpu_equivalence_extended.csv`). On machines without AVX-512 or `g++`, the code automatically executes the identical PyTorch fallback.
- **Cross-hardware reproducibility:** Exact floating-point bitwise agreement can vary slightly across distinct CPU instruction sets, BLAS libraries, GPU architectures, or PyTorch major versions; run-to-run variability is captured by the 15-seed and 5-seed sample standard deviations and bootstrap confidence intervals reported in the manuscript.
- **Wall-clock timings:** Simulated runtime tables (Table 11, Table A.5) were measured on an AMD Ryzen AI 9 HX 370 (12 cores / 24 threads, 32 GB RAM, Ubuntu 24.04 LTS, Python 3.12.3, Flower 1.45.0, Ray 2.56.0, PyTorch 2.14.1) using 8 Ray CPU workers and 1 thread per client; absolute wall-clock seconds will scale with host hardware.
