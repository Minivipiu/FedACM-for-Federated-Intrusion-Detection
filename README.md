# FedACM: Attack Concept Memory for Class-Incremental Intrusion Detection across Heterogeneous Edge IoT/IIoT Environments

Official versioned implementation (**v2.0.1**) and reproducibility archive for **FedACM**, a replay-free federated class-incremental intrusion detection framework built around a persistent server-side **Attack Concept Memory**.

Clients keep raw traffic local. Each communication round runs two client-side phases separated by server-side model aggregation:
1. **Local training and evidence extraction:** Clients optimize the composite local objective (cross-entropy, prototype alignment, margin separation, memory-scoped knowledge distillation, and proximal regularization) and upload model parameters alongside compact per-class evidence tuples `(prototype, support, dispersion, uncertainty)`.
2. **Post-aggregation global-encoder re-extraction:** After sample-weighted parameter aggregation, the server sends the aggregated global encoder to active clients, which re-extract class centroids on the same local training partition in evaluation mode. The server updates the Attack Concept Memory class by class via **Reliability-Aware Concept Aggregation (RACA)** and concept-level drift compensation. Detection uses nearest-prototype matching over accumulated concepts without task identifiers and without raw-traffic replay buffers.

This release corresponds strictly to the manuscript and Supplementary Material. It includes the unified Flower 1.45.0 apps (implementing FedACM, all compared baselines, ablations, and protocol controls), the split-aware dataset preparation pipeline, source dataset SHA-256 checksums, all 95 preprocessing manifests, exact split indices for all 15 paired seeds, validation hyperparameter selections, per-run evaluation outputs, bit-exact CPU equivalence verification tests, and scripts to reproduce every empirical table and figure.

---

## Repository layout

```text
.
├── fedacm_edgeiiot/              Edge-IIoTset Flower 1.45.0 app
├── fedacm_rtiot22/               RT-IoT2022 Flower 1.45.0 app
├── fedacm_xiiotid/               X-IIoTID Flower 1.45.0 app
│   ├── pyproject.toml            Key-by-key documented run configuration (v2.0.1 defaults)
│   └── fedacm_ids/
│       ├── task.py               TabularFedACM MLP, Dirichlet partitioning, local objective, metrics
│       ├── strategy.py           Server aggregation, global re-extraction, RACA, drift compensation
│       ├── config.py             Method presets (8 methods) and component ablation flags
│       ├── continual.py          Tabular FedProK feature translation & client-local replay buffer
│       ├── client_app.py         Flower 1.45 Message API ClientApp (train, evaluate, query.reextract)
│       ├── server_app.py         Flower 1.45 Message API ServerApp
│       ├── prepared_data.py      Split-aware immutable NumPy dataset loader
│       ├── wire.py               ArrayRecord wire definitions, byte accounting, thread config
│       ├── metrics.py            Sample-weighted client-level metric aggregation
│       └── _fast_cpu.py          Unified bit-exact C++20/AVX-512 CPU backend (auto PyTorch/CUDA fallback)
├── data_preparation/
│   ├── prepare_datasets.py       Canonical duplicate-grouped 64/16/20 split & preprocessing pipeline
│   └── unpack_splits.py          Unpack & SHA-256-verify archived split indices
├── scripts/
│   ├── experiment_matrix.py      Frozen S15/S5 experiment matrix and 3-candidate validation grids
│   ├── run_experiment.py         Single-run & block runner via deterministic in-process Flower Grid
│   ├── fcl_suite.py              Flower 1.45 SuperLink + Ray multi-run launcher & log parser
│   ├── centralized_upper_bound.py Centralized static 30-epoch upper-bound reference (Table 10)
│   ├── audit_data_and_exposure.py Split-overlap & class-exposure/reassignment audit (Tables A.1–A.2)
│   ├── verify_equivalence.py     68 bit-exact unit tests (unified CPU backend vs. pure PyTorch)
│   └── reproduce_tables_and_figures.py Reproduces all 22 empirical tables, statistical tests & 6 figures
├── artifacts/
│   ├── datasets/sources.json     Exact published CSV filenames, byte sizes, URLs & SHA-256 checksums
│   ├── configs/                  S15/S5 seed definitions, validation tuning selections & run configs
│   ├── manifests/                All 95 preprocessing metadata.json manifests (features, encodings, hashes)
│   ├── splits/                   Exact 0/1/2 split indices for all 45 dataset-seed splits (2-bit packed .npz)
│   └── results/                  Sanitized per-run, per-round, per-class, confusion & summary CSVs
├── REPRODUCIBILITY.md            Step-by-step mapping to every manuscript table, figure & control
├── requirements.txt
└── LICENSE
```

The three apps share byte-identical `fedacm_ids/` packages except for `task.py`, which differs only in dataset metadata (`TARGET_COLUMN`, verbatim `LABEL_NAMES`, `DEFAULT_CLASS_STAGES`, and dataset identifier).

---

## Method and code map

Section, equation, table, and algorithm numbers below refer to the manuscript.

| Manuscript reference | Implementation |
|---|---|
| Stage–round mapping, Eq. (1) | `strategy.py::FedACMStrategy._stage_for_round` |
| Composite local objective, Eq. (2) | `task.py::train_fedacm` |
| Prototype alignment & margin, Eqs. (3a)–(3b) | `task.py::train_fedacm`, `_prototype_margin_loss` |
| Local evidence tuple, Eqs. (4a)–(4c) | `task.py::compute_local_concepts` |
| Global-encoder re-extraction, Eq. (5) & Alg. 1 | `client_app.py::FedACMClient.reextract`, `strategy.py::configure_reextract` / `aggregate_reextract` |
| RACA reliability score, Eq. (6) | `strategy.py::FedACMStrategy._update_memory_raca` |
| Normalized weights & candidate, Eqs. (7a)–(7b) | `strategy.py::FedACMStrategy._update_memory_raca`, `_commit_memory_update` |
| Memory smoothing, Eq. (8) | `strategy.py::FedACMStrategy._commit_memory_update` |
| Prototype drift compensation, Eqs. (9)–(11) | `strategy.py::FedACMStrategy._compensate_prototype_drift` |
| Nearest-prototype inference, Eq. (12) | `task.py::evaluate_fedacm` |
| Dirichlet non-IID partitioning, Eq. (13) | `task.py::_dirichlet_client_indices` |
| Macro/weighted/new/old F1, Eqs. (14)–(17) | `task.py::_summarize_eval_metrics` |
| Forgetting, Eqs. (18)–(19) | `strategy.py::FedACMStrategy.aggregate_evaluate`, `_store_central` |
| Global vs. client-level evaluation, §4.5 | `task.py::evaluate_global` (`cen_*`) vs. `metrics.py::weighted_average` |
| Logical tensor wire accounting, §4.5 & §5.3 | `wire.py::record_nbytes`, `strategy.py` |
| Tabular FedProK & local replay, §4.4 & Supp. §6, §10 | `continual.py::translate_features`, `replay_training_rows`, `refresh_replay` |
| Shared MLP backbone & hyperparameters, §4.6 & Table 5 | `task.py::TabularFedACM`, `pyproject.toml` |

---

## Installation

Python **3.11 or 3.12** is required (Python 3.12.3, Flower 1.45.0, Ray 2.56.0, and PyTorch 2.14.1 were used for all reported runs).

```bash
git clone https://github.com/Minivipiu/FedACM-for-Federated-Intrusion-Detection.git
cd FedACM-for-Federated-Intrusion-Detection
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

A CUDA-capable GPU is optional. On CPU, the unified engine automatically compiles its bit-exact C++20/AVX-512 kernel (`fedacm_ids/_fast_cpu.py`) once on demand into `/tmp/fedacm_cpu_ext/` when `g++` is available, and falls back transparently to standard PyTorch otherwise (or when `device='cuda'` or `batch-size` is outside `[4, 256]`).

### Quick verification without downloading datasets

Verify archived split integrity, bit-exact CPU kernel equivalence (68 unit tests), and reproduce all 22 empirical tables, statistical tests, and 6 manuscript figures directly from `artifacts/`:

```bash
python data_preparation/unpack_splits.py --verify
python scripts/verify_equivalence.py
python scripts/reproduce_tables_and_figures.py --output-dir outputs/reproduced
```

---

## Datasets and preprocessing

The three benchmarks are public and **are not redistributed in this repository**. Download the original CSV files from their official repositories (under their respective licenses; please cite the original papers) and place them under `datasets/raw/` matching `artifacts/datasets/sources.json`:

| Dataset | Source & version | Expected local path | SHA-256 prefix | Source rows | Post-encoding features (S15) | Classes |
|---|---|---|---|---:|---:|---:|
| Edge-IIoTset | [Kaggle v5](https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot) · [IEEE DataPort](https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications) (`10.21227/mbc1-1h68`) | `datasets/raw/edgeiiot/DNN-EdgeIIoT-dataset.csv` | `1d3ef6c7…` | 2,219,201 | 57–60 | 15 |
| RT-IoT2022 | [UCI ML Repository](https://archive.ics.uci.edu/dataset/942/rt-iot2022) (`10.24432/C5P338`) | `datasets/raw/rtiot22/RT_IOT2022.csv` | `956956c0…` | 123,117 | 92–93 | 12 |
| X-IIoTID | [Kaggle v1](https://www.kaggle.com/datasets/munaalhawawreh/xiiotid-iiot-intrusion-dataset) · [IEEE DataPort](https://ieee-dataport.org/documents/x-iiotid-connectivity-and-device-agnostic-intrusion-dataset-industrial-internet-things) (`10.21227/mpb6-py55`) | `datasets/raw/xiiotid/X-IIoTID dataset.csv` | `7b929005…` | 820,834 | 118 | 10 |

Full SHA-256 digests and exact byte sizes are stored in [`artifacts/datasets/sources.json`](artifacts/datasets/sources.json).

### Preparing split-aware NumPy inputs

`data_preparation/prepare_datasets.py` verifies each raw CSV's SHA-256 digest, removes schema-excluded identifiers/auxiliary labels, hashes canonical predictor rows into duplicate groups so zero canonical groups cross partition boundaries (approximate 64%/16%/20% sub-train/validation/test split), fits median imputation with missingness indicators, one-hot categorical encoding (unknown categories → all zeros), zero-variance filtering (no supervised feature selection), and scaling (Min–Max on Edge-IIoTset and RT-IoT2022; standardization on X-IIoTID):

```bash
# Prepare default seed 42 (both 'test' and 'validation' profiles) for all datasets
python data_preparation/prepare_datasets.py --dataset all --seeds 42

# Prepare all 15 paired seeds (S15) and the X-IIoTID stage-1-only control (S5)
python data_preparation/prepare_datasets.py --dataset all \
  --seeds 42 7 1337 2025 2718 101 202 303 404 505 606 707 808 909 1001
python data_preparation/prepare_datasets.py --dataset xiiotid \
  --seeds 42 7 1337 2025 2718 --profiles stage1
```

Every resulting `datasets/prepared/<dataset>/seed-<seed>/<profile>/` directory contains immutable `X.npy` (`float32`), `y.npy` (`int64`), `partition.npy` (`uint8`: `0`=sub-train, `1`=validation, `2`=test), `source_row.npy` (`int64`), and `metadata.json`. The exact manifests and split indices used for the paper are archived in [`artifacts/manifests/`](artifacts/manifests/) and [`artifacts/splits/`](artifacts/splits/).

### Class identifiers and stage schedules (Table 4)

| Dataset | Stage 1 | Stage 2 | Stage 3 | Stage 4 | Stage 5 |
|---|---|---|---|---|---|
| **Edge-IIoTset** | 7 Normal, 1 DDoS\_HTTP, 2 DDoS\_ICMP, 3 DDoS\_TCP, 4 DDoS\_UDP | 5 Fingerprinting, 9 Port\_Scanning, 13 Vulnerability\_scanner | 0 Backdoor, 8 Password, 10 Ransomware | 11 SQL\_injection, 12 Uploading, 14 XSS | 6 MITM |
| **RT-IoT2022** | 3 MQTT\_Publish, 10 Thing\_Speak, 11 Wipro\_bulb, 1 DDOS\_Slowloris, 2 DOS\_SYN\_Hping | 6 NMAP\_OS\_DETECTION, 7 NMAP\_TCP\_scan, 8 NMAP\_UDP\_SCAN | 5 NMAP\_FIN\_SCAN, 9 NMAP\_XMAS\_TREE\_SCAN | 0 ARP\_poisioning | 4 Metasploit\_Brute\_Force\_SSH |
| **X-IIoTID** | 4 Normal, 5 RDOS | 6 Reconnaissance, 1 Exfiltration | 3 Lateral \_movement, 8 Weaponization | 0 C\&C, 2 Exploitation | 7 Tampering, 9 crypto-ransomware |

---

## Running FedACM and compared methods

### 1. Deterministic single-run / matrix execution (recommended)

`scripts/run_experiment.py` executes the exact production Flower `ClientApp` and `ServerApp` in-process (matching the transport used for the experimental campaign) and automatically applies the archived validation-selected hyperparameter when `--use-tuned` is passed:

```bash
# Run FedACM (default global prototype re-extraction) on each dataset at seed 42
python scripts/run_experiment.py --dataset edgeiiot --arm full --seed 42 --use-tuned
python scripts/run_experiment.py --dataset rtiot22  --arm full --seed 42 --use-tuned
python scripts/run_experiment.py --dataset xiiotid  --arm full --seed 42 --use-tuned

# Run comparators, ablations, or focused controls
python scripts/run_experiment.py --dataset xiiotid --arm simple  --seed 42 --use-tuned
python scripts/run_experiment.py --dataset xiiotid --arm ncm     --seed 42 --use-tuned
python scripts/run_experiment.py --dataset xiiotid --arm fedprok --seed 42 --use-tuned
python scripts/run_experiment.py --dataset xiiotid --arm full    --seed 42 --use-tuned \
  --override recurrent-class-prob=0.0

# Quick 1-stage smoke test (2 clients, 64 samples/client)
python scripts/run_experiment.py --dataset rtiot22 --arm full --seed 42 \
  --override num-stages=1 rounds-per-stage=1 local-epochs=1 \
             min-available-clients=2 max-train-samples-per-client=64 max-test-samples-per-client=64
```

### 2. Direct Flower 1.45.0 CLI (`flwr run` via SuperLink + Ray)

For isolated distributed simulation and wall-clock runtime profiling (as in Table 11 and Table A.5):

```bash
export FLWR_HOME="$PWD/.flwr"
export FLWR_LOCAL_SUPERLINK_HTTP_API_PORT=39145
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1

DATASET_DIR="$PWD/datasets/prepared/rtiot22/seed-42/test"
(cd fedacm_rtiot22 && flwr run . local \
  --run-config "dataset-path='$DATASET_DIR' method='fedacm' device='cpu' torch-threads=1" \
  --federation-config "num-supernodes=10 init-args-num-cpus=8 init-args-num-gpus=0 client-resources-num-cpus=1 client-resources-num-gpus=0.0")
```

Or use the Flower SuperLink suite launcher `scripts/fcl_suite.py`:

```bash
python scripts/fcl_suite.py --dataset rtiot22 --suite main \
  --methods fedacm fedavg --seeds 42 --cpu-optimized \
  --output-dir outputs/runs/rtiot22-pilot
```

### 3. Centralized static reference (Table 10)

```bash
python scripts/centralized_upper_bound.py --dataset rtiot22 --seed 42 --device cpu
```

---

## Parameters, seeds, and validation protocol

Shared reference defaults (manuscript §4.3, §4.6, Table 5, and Supplementary Material Table 3):

| Key | Default | Meaning |
|---|---|---|
| `prototype-extraction` | `"global"` | Re-extract centroids under aggregated encoder $\phi_{G,r}$ (`"local"` = local-only extraction control) |
| `empty-client-fallback` | `false` | Empty client partitions contribute zero weight and skip re-extraction |
| `num-stages` / `rounds-per-stage` | `5` / `2` | 10 communication rounds (budget sweep also tests `5` and `10` rounds/stage) |
| `local-epochs` / `batch-size` | `3` / `64` | Local optimization per round (Adam, default `learning-rate = 0.001`) |
| `embedding-dim` | `32` | Latent prototype dimension (unnormalized embeddings) |
| `partition-alpha` | `0.3` | Dirichlet concentration $\alpha_D$ (sweeps also test `0.05`, `0.7`, `1.0`) |
| `recurrent-class-prob` | `0.35` | Per-client/stage recurrence probability (`0.0` = zero-recurrence control) |
| `min-available-clients` | `10` | Federation size (scalability/RACA sweeps also test `50`, `100`, `200`) |
| `lambda-proto` / `lambda-margin` / `lambda-kd` | `0.25` / `0.05` / `0.05` | $\lambda_P$, $\lambda_M$, $\lambda_{KD}$ in Eq. (2) |
| `prototype-margin` / `kd-temperature` | `1.0` / `2.0` | $m$, $T_d$ |
| `memory-eta` / `drift-tau` | `0.65` / `1.0` | $\eta$ in Eq. (8), $\tau$ in Eq. (10a) |
| `raca-alpha` / `raca-epsilon` | `1.0` / `1e-6` | Support exponent $\alpha$, numerical stability $\varepsilon$ |

Dataset-specific RACA exponents and matched three-candidate validation grids (Tables 5–6):

| Dataset | `raca-beta` | `raca-gamma` | `raca-delta` | FedACM / Simple $\mu_{\mathrm{prox}}$ grid (ref.) |
|---|---:|---:|---:|---|
| Edge-IIoTset | 0.25 | 0.10 | 0.02 | `{0.005, 0.01, 0.02}` (0.01) |
| RT-IoT2022 | 1.00 | 1.00 | 0.10 | `{0.00125, 0.0025, 0.005}` (0.0025) |
| X-IIoTID | 1.00 | 1.00 | 0.10 | `{0.005, 0.01, 0.02}` (0.01) |

For every tunable method and seed independently, three candidates bracketing its reference parameter ($\times 0.5$, $\times 1$, $\times 2$) are evaluated on the 16% validation split (fitted on the 64% sub-training split), breaking ties in favor of the reference candidate first; the winning setting is then evaluated once on the held-out 20% test split (with preprocessing refitted on the 80% sub-train + validation data). All per-seed scores and selections are recorded in [`artifacts/configs/tuning_selections.json`](artifacts/configs/tuning_selections.json).

**Paired seed schedules** ([`artifacts/configs/seeds.json`](artifacts/configs/seeds.json)):
- **S15 (15 paired seeds):** `42, 7, 1337, 2025, 2718, 101, 202, 303, 404, 505, 606, 707, 808, 909, 1001` — primary comparison (Table 7, Figs. 2–4), statistical validation (Table 8: 36 paired Wilcoxon–Holm tests and 2 Friedman omnibus tests), binary IDS metrics (Table 9), core ablations (Table 12), exposure audit (Table A.2), and class-level/confusion analyses (Tables A.6–A.9).
- **S5 (first 5 paired seeds):** `42, 7, 1337, 2025, 2718` — static references (Table 10), communication payload averages (Table 11), secondary ablations (Table 12), RACA factor/scale sweeps (Table 13), zero-recurrence and stability probes (Table 14), heterogeneity and budget sweeps (Tables 15–16, Fig. A.1), focused controls (Table A.3), and prototype diagnostics (Table A.4, Fig. A.2).
- **Seed 42 (3 serial repetitions):** canonical duplicate split audit (Table A.1) and isolated CPU runtime profiling on Edge-IIoTset with 8 workers and 1 thread/client (Table 11, Table A.5, Fig. 5).

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the complete artifact inventory and table-by-table reproduction commands.

---

## License

MIT. See [`LICENSE`](LICENSE).
