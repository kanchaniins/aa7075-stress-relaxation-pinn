# Stress-Relaxation PINN Studio (AA7075)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)

A reproducible analytical benchmark and **Physics-Informed Neural Network (`UniversalHybridPINN`)** workflow—with both a **Qt desktop studio** and a **headless CLI**—for screening six literature constitutive stress-relaxation models on aerospace aluminum alloy **AA7075**.

---

## Author & Research Supervision

- **Author & Lead Developer:** **Kanchan Singh**
- **Supervised By:**
  - **Dr. Deepak Kumar** — Assistant Professor, Department of Mechanical Engineering, **IIT (BHU) Varanasi**, India
  - **Dr. Kali Prasad** — Assistant Professor, Department of Mechanical Engineering, **IIT Palakkad**, India
  - **Dr. Mrityunjay Singh** — Professor / Researcher, **Technical University of Darmstadt (TU Darmstadt)** & Scientist, **GFZ Helmholtz Centre for Geosciences (GFZ Potsdam)**, Germany

---

![System Architecture](docs/figures/Fig3_1_System_Architecture.png)

---

## Key Features

- **Six Constitutive Stress-Relaxation Laws** (`paper_model_1`–`paper_model_6` from Krishnaswamy & Jain, *Manufacturing Letters*, 2020):
  - **Power-Law Models (1–3):** Okazaki-type with evolving internal stress (`paper_model_1`), hyperbolic-density power/log law (`paper_model_2`), and modified power law (`paper_model_3`).
  - **Logarithmic Models (4–6):** Classical logarithmic law (`paper_model_4`), exponential-density modified logarithmic law (`paper_model_5`, with automated non-monotone stress-reversal checking at $t = -1/\kappa$), and Varma advanced logarithmic law (`paper_model_6`).
- **Physical Admissibility & Publication Gates:**
  - Enforces monotonic relaxation (`MONOTONE_TOL_MPA = 1e-8`) and Model-5 turning-time checks.
  - Requires `R² >= 0.995` and curve-specific RMSE thresholds before PINN training.
  - Enforces joint PINN fidelity gates (`RMSE <= 0.05 MPa`, `max |error| <= 0.25 MPa`, `residual RMS <= 1e-4`).
  - Classifies both accepted predictive models and rejected physical/gate findings as complete scientific outcomes.
- **`UniversalHybridPINN` Residual-Correction Architecture:**
  - Conditional MLP (`24 -> 96 -> 96 -> 96 -> 1`, `Tanh` activations, learned model & temper embeddings) with **zero-initialized output layer** and hard initial-condition factor `t_norm * net(...)` so `corr(0) = 0` holds identically.
  - Multi-stage `float64` optimization: Adam warm-start -> Strong-Wolfe L-BFGS -> physics-residual fine-tuning with automatic-differentiation derivative matching (`dσ_PINN/dt` vs. `dσ_fit/dt`).
- **Desktop Studio & Reproducible Bundle Export:**
  - Dark-themed Qt GUI (`journal_pinn_app.py` + `style.qss`) supporting both `PySide6` and `PyQt5`.
  - Exports structured CSV/JSON diagnostics (`AICc`, `BIC`, lag-1 autocorrelation, Durbin–Watson, runs test), trained PyTorch weights (`.pt`), and vector SVG/PNG/PDF/TIFF figures.

![UniversalHybridPINN Architecture](docs/figures/Fig3_3_UniversalHybridPINN_Architecture.png)

---

## Verified Benchmark Results (AA7075 Sheet 4, Seed 42)

Evaluated across **8 isolated 60 s holds** (`ST`, `UA`, `PA`, `OA` tempers at `0.30` and `0.75` strain) × **6 models** (**48 curve–model pairs**):

| Metric | Verified Run Result |
|---|---|
| Total benchmark classifications | `48 / 48` |
| Analytical model fits accepted | `38 / 48` (`9` gate failures + `1` Model-5 stress reversal on `ST_30`) |
| PINN reproductions accepted | `38 / 38` evaluated (`38 / 48` joint accepted) |
| Lowest analytical RMSE across all 8 curves | `paper_model_1` (`0.0177–0.1356 MPa`, `R² = 0.99936–0.99994`) |

<details>
<summary>Preview GUI & Result Figures</summary>

| Desktop Studio Setup | Multi-Curve Constitutive Fits |
|---|---|
| ![GUI Setup](docs/figures/Fig4_1_GUI_Parameters_Setup.png) | ![Model Fits](docs/figures/Fig4_5_MultiCurve_Model_Fits.png) |

| Acceptance & R² Matrix | PINN Fidelity & Hard-IC Overlay |
|---|---|
| ![Acceptance Heatmap](docs/figures/Fig4_7_Acceptance_and_R2_Heatmap.png) | ![PINN Overlay](docs/figures/Fig4_9_PINN_Accuracy_and_Overlay.png) |

</details>

---

## Installation

### Using `uv` (Recommended)

```bash
git clone https://github.com/<your-github-username>/aa7075-stress-relaxation-pinn.git
cd aa7075-stress-relaxation-pinn
uv venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
uv pip install -r requirements.txt
```

### Using `python -m venv` and `pip`

```bash
git clone https://github.com/<your-github-username>/aa7075-stress-relaxation-pinn.git
cd aa7075-stress-relaxation-pinn
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

> **Note on Qt bindings:** `journal_pinn_app.py` works seamlessly with either `PySide6` (LGPL-3.0, listed in `requirements.txt`) or `PyQt5` (GPL-3.0).

---

## Experimental Dataset Setup (Required for Full Benchmark)

The AA7075 experimental workbook is **not redistributed** in this repository so third-party experimental data remain under their original publisher terms.

1. Download **`1-s2.0-S0921509323009784-mmc1.xlsx`** from Prasad et al. (2023), *Materials Science and Engineering: A* 885, 145554:  
   https://doi.org/10.1016/j.msea.2023.145554
2. Place it inside the `FILES/` folder:
   ```text
   FILES/1-s2.0-S0921509323009784-mmc1.xlsx
   ```
3. *(Optional)* Verify checksum (SHA-256):
   ```text
   D55FB21F7E3D30F10349B9EC1D67443C9920A6DAC21C0D82110BCF2417AF7C0D
   ```

---

## Usage

### Launch Desktop GUI

```bash
python journal_pinn_app.py
```

### Run Headless Pipeline (CLI)

Full 8-curve × 6-model benchmark:

```bash
python journal_pinn_app.py --run --workbook FILES/1-s2.0-S0921509323009784-mmc1.xlsx --output-root journal_runs --device auto --seed 42
```

Quick single-curve analytical smoke run (no PINN training):

```bash
python journal_pinn_app.py --run --curves ST_30 --models paper_model_1,paper_model_6 --skip-pinn
```

Each run writes a timestamped bundle under `journal_runs/journal_run_YYYYMMDD_HHMMSS/` containing `config.json`, `environment.json`, `fit_parameters.csv`, `fit_diagnostics.csv`, `pinn_metrics.csv`, `publication_summary.md`, `universal_hybrid_pinn.pt`, and SVG figures.

### Run Automated Tests (No External Dataset Required)

```bash
pytest
```

---

## Repository Layout

```text
.
├── .github/workflows/ci.yml   # Automated CI smoke tests
├── docs/figures/              # Architecture, GUI, and benchmark figures
├── FILES/README.md            # Dataset placement and SHA-256 verification guide
├── tests/test_smoke.py        # Unit & synthetic pipeline smoke tests
├── journal_pinn_core.py       # Core extraction, optimization, UniversalHybridPINN & SVG export
├── journal_pinn_app.py        # CLI runner and Qt5/Qt6 desktop GUI
├── relaxation_plugin.py       # Standalone 6-model NumPy formula catalog
├── style.qss                  # Dark Qt stylesheet
├── CITATION.cff               # GitHub citation metadata
├── CONTRIBUTING.md            # Contribution guidelines
├── LICENSE                    # MIT License
├── pyproject.toml             # Packaging & pytest configuration
└── requirements.txt           # Dependencies
```

---

## References & Attribution

1. Krishnaswamy, H., & Jain, J. (2020). *Stress relaxation test: Issues in modelling and interpretation.* Manufacturing Letters, 26, 64–68. https://doi.org/10.1016/j.mfglet.2020.10.003
2. Prasad, K., Ansari, N., Krishnaswamy, H., & Jain, J. (2023). *Discrepancy in ductility improvement in repeated stress relaxation of AA7075.* Materials Science and Engineering: A, 885, 145554. https://doi.org/10.1016/j.msea.2023.145554
3. Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* Journal of Computational Physics, 378, 686–707. https://doi.org/10.1016/j.jcp.2018.10.045

---

## License

Software code and documentation in this repository are licensed under the **MIT License** — see [LICENSE](LICENSE).  
Third-party experimental datasets remain subject to their original publisher license.
