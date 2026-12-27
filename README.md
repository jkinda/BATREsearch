> **Branch `revision-R1`.** The scripts, protocols and result data of the revised manuscript EST-D-26-12063
> (Journal of Energy Storage) are in [`revision_R1/`](revision_R1/README.md).
> The text below describes the first version of the study. Its key results, including the 1.71× voltage-loss
> figure and the 24-voxel RVE size, are superseded by the revision.

# Microstructure-Resolved Finite-Volume Homogenisation of Composite Battery Electrodes

**Anisotropic Transport, Statistical Design Maps, and GPR Surrogate Acceleration**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)

This repository contains the complete reproducible computational workflow for the manuscript:

> Kinda et al. (2026). *Microstructure-Resolved Finite-Volume Homogenisation of Composite
> Battery Electrodes: Anisotropic Transport, Statistical Design Maps, and GPR Surrogate
> Acceleration.* Target: Journal of Power Sources / npj Computational Materials.

---

## Key results at a glance

| Finding | Value |
|---|---|
| Bruggeman overestimate of D_eff,z (calendered) | **2.15×** |
| 4C voltage loss underestimate vs PUMA (calendered) | **1.71×** |
| NREL NMC 1-UNCAL tortuosity (20 RVEs, 47% porosity) | **τ_z = 2.04 ± 0.64** |
| RVE convergence size | **24 voxels** |
| GPR surrogate LOO mean R² (15 targets) | **0.53** |
| GPR empirical 95% CI coverage | **95.8%** |
| GPR speedup vs PUMA | **4342×** |

---

## Repository structure

```
.
├── electrode_microstructures.py          # Phase-field electrode generation
├── surrogate_effective_properties.py     # GPR surrogate model (training + analytic LOO)
├── battery_model_coupling.py             # Reduced SPMe/P2D-style battery indicator
│
├── run_realistic_electrode_study.py      # 3-class electrode comparison
├── run_parametric_battery_design_study.py# 22-case single-seed parametric sweep
├── run_parametric_multi_seed.py          # 5-seed uncertainty qualification (22×5=110 runs)
├── run_uncertainty_rve_analysis.py       # 3-class multi-seed + RVE size study
├── run_nrel_homogenization.py            # NREL multi-RVE statistical homogenisation
├── run_all_tomography_datasets.py        # Batch processing of all tomographic datasets
├── run_battery_model_coupling.py         # Battery model coupling across all cases
├── run_validation_benchmarks.py          # Literature + NREL validation
├── run_surrogate_training.py             # GPR training + analytic LOO evaluation
├── run_pybamm_validation.py              # DFN electrochemical validation (PyBaMM + Ecker2015)
│
├── Multiscale_homogenization_composites.ipynb  # Master analysis notebook
│
├── tests/                                # Unit tests
│   ├── test_electrode_microstructures.py
│   ├── test_surrogate_model.py
│   ├── test_battery_model_coupling.py
│   └── test_battery_notebook_section.py
│
├── paper/
│   ├── manuscript.md                     # Full manuscript (Markdown master)
│   ├── generate_paper_assets.py          # Reproduces all figures (PDF+PNG, 300 DPI)
│   ├── references.bib                    # Bibliography
│   ├── latex/
│   │   └── main.tex                      # LaTeX manuscript (single canonical source)
│   └── figures/                          # Generated figures (run generate_paper_assets.py)
│
├── results/                              # Generated CSV and JSON outputs
│   └── ...                              # (re-created by running the scripts below)
│
├── requirements.txt                      # Pinned Python dependencies
├── environment.yml                       # Conda environment specification
└── LICENSE                               # MIT
```

---

## Prerequisites

### 1. Python environment

**Option A — pip (recommended):**
```bash
pip install -r requirements.txt
```

**Option B — conda:**
```bash
conda env create -f environment.yml
conda activate battery-homogenisation
```

### 2. NASA PUMA finite-volume solver

PUMA (Porous Microstructure Analysis) is the finite-volume engine behind all homogenisation
results. Install the Python wrapper:

```bash
pip install pumapy==3.2.2
```

For full C++ functionality (faster large-volume solves), build from source:

```
git clone https://github.com/nasa/puma.git
cd puma
# Follow install/README.md instructions
```

Documentation: https://github.com/nasa/puma

### 3. Tomographic data (NREL/NLR Battery Microstructure Library)

The NREL validation study uses publicly available segmented NMC tomography volumes.
Download from:

> NREL/NLR Battery Microstructure Library
> https://www.nrel.gov/transportation/battery-microstructure-library-data

Place downloaded `.tif` files in `data/nrel_battery_microstructures/`:

```
data/
└── nrel_battery_microstructures/
    ├── nmc_1_uncal_withcbd_w001_binarized.tif   (NMC, uncalendered)
    ├── nmc-1-cal-blackisporepluscbd.tif          (NMC, calendered)
    └── graphite-5-cal-blackisporepluscbd.tif     (Graphite, calendered)
```

---

## Reproducing all results

Run scripts in the following order. Each writes its outputs to `results/`.

### Step 1 — Electrode class comparison

```bash
python run_realistic_electrode_study.py
```
Output: `results/realistic_electrode_class_comparison.json`

### Step 2 — Battery model coupling

```bash
python run_battery_model_coupling.py
```
Output: `results/battery_model_coupling_results.json`

### Step 3 — Literature and NREL validation

```bash
python run_validation_benchmarks.py
```
Output: `results/validation_benchmarks.json`

### Step 4 — NREL statistical homogenisation (20 RVEs)

```bash
python run_nrel_homogenization.py
```
Output: `results/nrel_homogenization_statistics.csv`, `results/nrel_rve_convergence.json`

### Step 5 — Three-class uncertainty and RVE analysis

```bash
python run_uncertainty_rve_analysis.py
```
Output: `results/uncertainty_rve_analysis.json`

### Step 6 — Single-seed parametric sweep (22 cases)

```bash
python run_parametric_battery_design_study.py
```
Output: `results/parametric_battery_design_study.json`

### Step 7 — Five-seed parametric sweep (22 × 5 = 110 PUMA runs, ~73 min)

```bash
python run_parametric_multi_seed.py
```
Output: `results/parametric_multi_seed_results.json`, `results/parametric_multi_seed_summary.csv`

### Step 8 — GPR surrogate training and LOO evaluation

```bash
python run_surrogate_training.py
```
Output: `results/surrogate_training_results.json`, `results/surrogate_loo_scores.csv`

### Step 9 — PyBaMM DFN electrochemical validation

Requires: `pip install pybamm` (tested with 26.6.0.0)

```bash
python run_pybamm_validation.py
```
Output: `results/pybamm_validation_results.json`, `results/pybamm_validation_summary.csv`

Runs the full Doyle–Fuller–Newman (DFN) model (PyBaMM, Ecker2015 LCO/graphite
parameter set) for each PUMA-derived transport scenario at 0.5 C and 1 C.
The Ecker2015 chemistry matches the CALCE CS2 cell (LiCoO2/graphite, 2.5–4.2 V).
CALCE CS2_8 and CS2_35 datasets are archived in `data/calce/` (see §3 below).

### Step 10 — Regenerate all publication figures

```bash
python paper/generate_paper_assets.py
```
Output: `paper/figures/fig_*.pdf` and `paper/figures/fig_*.png` (26 figures, 300 DPI,
Okabe-Ito colour palette, includes `fig_pybamm_voltage_curves` and
`fig_pybamm_voltage_depression`)

### Run all unit tests

```bash
python -m pytest tests/ -v
```

---

## Estimated compute time

| Script | Approximate wall time |
|---|---|
| `run_realistic_electrode_study.py` | ~2 min |
| `run_battery_model_coupling.py` | ~1 min |
| `run_validation_benchmarks.py` | ~1 min |
| `run_nrel_homogenization.py` | ~5 min |
| `run_uncertainty_rve_analysis.py` | ~3 min |
| `run_parametric_battery_design_study.py` | ~15 min |
| `run_parametric_multi_seed.py` | ~73 min (110 PUMA runs) |
| `run_surrogate_training.py` | ~2 min |
| `run_pybamm_validation.py` | ~5 min (8 DFN simulations) |
| `paper/generate_paper_assets.py` | ~30 s |

Times measured on a single-core laptop with pumapy 3.2.2. Parallelising over seeds in
`run_parametric_multi_seed.py` can reduce its wall time proportionally.

---

## Citation

If you use this workflow, please cite:

```bibtex
@article{kinda2026homogenisation,
  title   = {Microstructure-Resolved Finite-Volume Homogenisation of Composite Battery
             Electrodes: Anisotropic Transport, Statistical Design Maps, and GPR Surrogate
             Acceleration},
  author  = {Kinda and collaborators},
  journal = {Journal of Power Sources},
  year    = {2026},
  note    = {Under review}
}
```

and the NASA PUMA solver:

```bibtex
@article{ferguson2021puma,
  title   = {Update 3.0 to PuMA: The Porous Microstructure Analysis software},
  author  = {Ferguson, Joseph C. and Semeraro, Federico and Thornton, John M. and
             Panerai, Francesco and Borner, Arnaud and Mansour, Nagi N.},
  journal = {SoftwareX},
  volume  = {15},
  pages   = {100775},
  year    = {2021},
  doi     = {10.1016/j.softx.2021.100775}
}
```

---

## License

MIT — see [LICENSE](LICENSE).
