"""
run_all_tomography_datasets.py
------------------------------
Comprehensive PUMA homogenization study across all available 3-phase
tomography datasets.

Covers:
  NREL/NLR Library (252^3 or 251x301x301):
    - NMC1-uncal w=0.001  (already done; re-run for consistency)
    - NMC1-cal  bridge CBD
    - NMC1-cal  energy CBD w=0.001
    - NMC1-cal  energy CBD w=0.999

  Toda NMC532 (~252-253^3):
    - NMC1-cal   w=0.001
    - NMC1-cal   w=0.99
    - NMC1-uncal w=0.001
    - NMC1-uncal w=0.99
    - NMC2-uncal w=0.001
    - NMC2-uncal w=0.99

Key scientific comparisons:
  1. Calendering effect  : NMC1-uncal (e~47%) vs NMC1-cal (e~35%)
  2. CBD method effect   : bridge vs energy-w0.001 vs energy-w0.999 (cal NMC1)
  3. CBD omega sensitivity: w=0.001 vs w=0.99 (both cal and uncal NMC1)
  4. Inter-sample variability: NMC1 vs NMC2 (uncal)

Per dataset: 10 non-overlapping 32^3 RVE sub-volumes, mean +/- std.

Outputs
-------
  results/all_tomography_datasets/<id>.json    per-dataset detailed results
  results/all_tomography_comparison.json       combined comparison table
  results/all_tomography_comparison.csv        CSV version
  results/all_tomography_report.md             human-readable report
  paper/figures/tomo_calendering_effect.png    cal vs uncal (scatter)
  paper/figures/tomo_cbd_sensitivity.png       CBD method/omega bar chart
  paper/figures/tomo_all_datasets_heatmap.png  full property heatmap

Usage
-----
    python run_all_tomography_datasets.py
"""

import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import tifffile

from run_realistic_electrode_study import load_battery_namespace

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT        = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "paper" / "figures"
DATA_NREL   = ROOT / "data" / "nrel_battery_microstructures"
DATA_TODA   = ROOT / "data" / "Toda NMC532 398 x 398 x 398 mm3"
OUT_DIR     = RESULTS_DIR / "all_tomography_datasets"

# ---------------------------------------------------------------------------
# Dataset catalog — only 3-phase (0=pore, 1=active, 2=CBD) binarized volumes
# ---------------------------------------------------------------------------
DATASETS = [
    # NREL/NLR Library
    {
        "id":         "nrel_nmc1_uncal_w001",
        "label":      "NMC1 uncal w=0.001 (NREL)",
        "file":       DATA_NREL / "nmc_1_uncal_withcbd_w001_binarized.tif",
        "source":     "NREL",
        "material":   "NMC1",
        "cal_state":  "uncal",
        "cbd_method": "energy",
        "cbd_omega":  0.001,
    },
    {
        "id":         "nrel_nmc1_cal_bridge",
        "label":      "NMC1 cal bridge CBD (NREL)",
        "file":       DATA_NREL / "nmc-1-cal_generatedCBD_bridge.tif",
        "source":     "NREL",
        "material":   "NMC1",
        "cal_state":  "cal",
        "cbd_method": "bridge",
        "cbd_omega":  None,
    },
    {
        "id":         "nrel_nmc1_cal_energy_w001",
        "label":      "NMC1 cal energy w=0.001 (NREL)",
        "file":       DATA_NREL / "nmc-1-cal_generatedCBD_Energy_w0.001.tif",
        "source":     "NREL",
        "material":   "NMC1",
        "cal_state":  "cal",
        "cbd_method": "energy",
        "cbd_omega":  0.001,
    },
    {
        "id":         "nrel_nmc1_cal_energy_w999",
        "label":      "NMC1 cal energy w=0.999 (NREL)",
        "file":       DATA_NREL / "nmc-1-cal_generatedCBD_Energy_w0.999.tif",
        "source":     "NREL",
        "material":   "NMC1",
        "cal_state":  "cal",
        "cbd_method": "energy",
        "cbd_omega":  0.999,
    },
    # Toda NMC532 — calibrated (253^3, e~35%)
    {
        "id":         "toda_nmc1_cal_w001",
        "label":      "NMC1 cal w=0.001 (Toda)",
        "file":       DATA_TODA / "nmc-1-cal-withcbd-w001-binarized.tif",
        "source":     "Toda",
        "material":   "NMC1",
        "cal_state":  "cal",
        "cbd_method": "energy",
        "cbd_omega":  0.001,
    },
    {
        "id":         "toda_nmc1_cal_w099",
        "label":      "NMC1 cal w=0.99 (Toda)",
        "file":       DATA_TODA / "nmc-1-cal-withcbd-w099-binarized.tif",
        "source":     "Toda",
        "material":   "NMC1",
        "cal_state":  "cal",
        "cbd_method": "energy",
        "cbd_omega":  0.99,
    },
    # Toda NMC532 — uncalibrated NMC1 (252^3, e~47%)
    {
        "id":         "toda_nmc1_uncal_w001",
        "label":      "NMC1 uncal w=0.001 (Toda)",
        "file":       DATA_TODA / "nmc-1-uncal-withcbd-w001-binarized.tif",
        "source":     "Toda",
        "material":   "NMC1",
        "cal_state":  "uncal",
        "cbd_method": "energy",
        "cbd_omega":  0.001,
    },
    {
        "id":         "toda_nmc1_uncal_w099",
        "label":      "NMC1 uncal w=0.99 (Toda)",
        "file":       DATA_TODA / "nmc-1-uncal-withcbd-w099-binarized.tif",
        "source":     "Toda",
        "material":   "NMC1",
        "cal_state":  "uncal",
        "cbd_method": "energy",
        "cbd_omega":  0.99,
    },
    # Toda NMC532 — uncalibrated NMC2 (252x252x253, e~51%)
    {
        "id":         "toda_nmc2_uncal_w001",
        "label":      "NMC2 uncal w=0.001 (Toda)",
        "file":       DATA_TODA / "nmc-2-uncal-withcbd-w001-binarized.tif",
        "source":     "Toda",
        "material":   "NMC2",
        "cal_state":  "uncal",
        "cbd_method": "energy",
        "cbd_omega":  0.001,
    },
    {
        "id":         "toda_nmc2_uncal_w099",
        "label":      "NMC2 uncal w=0.99 (Toda)",
        "file":       DATA_TODA / "nmc-2-uncal-withcbd-w099-binarized.tif",
        "source":     "Toda",
        "material":   "NMC2",
        "cal_state":  "uncal",
        "cbd_method": "energy",
        "cbd_omega":  0.99,
    },
]

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RVE_SIZE       = 32
MAX_SUBVOLUMES = 10
SEED           = 42
PHASE_PORE     = 0
PHASE_ACTIVE   = 1
PHASE_CBD      = 2


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def load_and_normalize(path):
    """Load TIFF and ensure phase labels are {0, 1, 2}."""
    raw = tifffile.imread(str(path))
    unique = np.unique(raw)
    if set(unique.tolist()).issubset({0, 1, 2}):
        return raw.astype(np.uint16)
    label_map = {int(v): i for i, v in enumerate(sorted(unique.tolist()))}
    vol = np.zeros(raw.shape, dtype=np.uint16)
    for old, new in label_map.items():
        vol[raw == old] = new
    return vol


def extract_subvolumes(volume, rve_size, max_subvolumes, seed):
    """Non-overlapping 3-phase RVE sub-volumes, randomly capped."""
    sz, sy, sx = volume.shape
    candidates = []
    for iz in range(0, sz - rve_size + 1, rve_size):
        for iy in range(0, sy - rve_size + 1, rve_size):
            for ix in range(0, sx - rve_size + 1, rve_size):
                sv = volume[iz:iz+rve_size, iy:iy+rve_size, ix:ix+rve_size]
                if {0, 1, 2}.issubset(set(np.unique(sv).tolist())):
                    candidates.append((sv, (iz, iy, ix)))
    if max_subvolumes and len(candidates) > max_subvolumes:
        rng = random.Random(seed)
        candidates = rng.sample(candidates, max_subvolumes)
    return candidates


def finite_or_none(val):
    if val is None:
        return None
    f = float(val)
    return None if not math.isfinite(f) else f


def safe_stats(values):
    finite = [v for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return None, None
    arr = np.array(finite, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=0))


def phase_fractions_dict(volume):
    total = volume.size
    return {
        "pore":   float(np.count_nonzero(volume == PHASE_PORE)   / total),
        "active": float(np.count_nonzero(volume == PHASE_ACTIVE) / total),
        "cbd":    float(np.count_nonzero(volume == PHASE_CBD)    / total),
    }


def flatten_record(record):
    flat = {}
    for k, v in record.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                flat[f"{k}_{kk}"] = vv
        elif isinstance(v, list):
            flat[k] = str(v)
        else:
            flat[k] = v
    return flat


def write_csv(rows, path):
    if not rows:
        return
    flat = [flatten_record(r) for r in rows]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


# ---------------------------------------------------------------------------
# Per-dataset study
# ---------------------------------------------------------------------------

def run_dataset(compute, ds):
    """Run the multi-RVE homogenization study for one dataset entry."""
    path = ds["file"]
    print(f"\n{'='*65}")
    print(f"Dataset : {ds['label']}")
    print(f"File    : {path.name}")

    volume    = load_and_normalize(path)
    fracs_vol = phase_fractions_dict(volume)
    print(f"Shape   : {volume.shape}  |  "
          f"pore={fracs_vol['pore']:.3f}  active={fracs_vol['active']:.3f}  "
          f"CBD={fracs_vol['cbd']:.3f}")

    subvols = extract_subvolumes(volume, RVE_SIZE, MAX_SUBVOLUMES, SEED)
    n_total = (volume.shape[0]//RVE_SIZE) * (volume.shape[1]//RVE_SIZE) * (volume.shape[2]//RVE_SIZE)
    print(f"RVEs    : {len(subvols)} sampled from ~{n_total} possible {RVE_SIZE}^3 positions")

    records = []
    for i, (sv, origin) in enumerate(subvols):
        iz, iy, ix = origin
        print(f"  [{i+1:>2}/{len(subvols)}] ({iz:>3},{iy:>3},{ix:>3}) ...", end=" ", flush=True)
        try:
            results, _ = compute(sv, quiet=True)
        except Exception as exc:
            print(f"SKIP (solver error: {exc})")
            continue

        rec = {
            "sub_volume_index": i,
            "origin_zyx":       [iz, iy, ix],
            "phase_fractions":  phase_fractions_dict(sv),
            "porosity":         float(results["porosity"]),
            "connected_z":      float(results["connected_pore_fraction"]),
            "tortuosity_x":     finite_or_none(results["tortuosity"].get("x")),
            "tortuosity_y":     finite_or_none(results["tortuosity"].get("y")),
            "tortuosity_z":     finite_or_none(results["tortuosity"].get("z")),
            "D_eff_x":          finite_or_none(results["D_eff"].get("x")),
            "D_eff_y":          finite_or_none(results["D_eff"].get("y")),
            "D_eff_z":          finite_or_none(results["D_eff"].get("z")),
            "kappa_eff_z":      finite_or_none(results["kappa_eff"].get("z")),
            "sigma_eff_x":      finite_or_none(results["sigma_eff"].get("x")),
            "sigma_eff_y":      finite_or_none(results["sigma_eff"].get("y")),
            "sigma_eff_z":      finite_or_none(results["sigma_eff"].get("z")),
            "lambda_eff_x":     finite_or_none(results["lambda_eff"].get("x")),
            "lambda_eff_y":     finite_or_none(results["lambda_eff"].get("y")),
            "lambda_eff_z":     finite_or_none(results["lambda_eff"].get("z")),
        }
        records.append(rec)
        print(f"tau_z={rec['tortuosity_z']:.3f}  "
              f"D_eff_z={rec['D_eff_z']:.2e}  "
              f"sigma_z={rec['sigma_eff_z']:.3e}")

    if not records:
        print(f"  [WARNING] No sub-volumes converged for {ds['id']}. Skipping statistics.")
        return None

    # Aggregate statistics
    scalar_keys = [
        k for k in records[0]
        if k not in ("sub_volume_index", "origin_zyx", "phase_fractions")
    ]
    stats = {}
    for k in scalar_keys:
        vals = [r[k] for r in records]
        mu, sig = safe_stats(vals)
        stats[k] = {
            "mean": mu,
            "std":  sig,
            "n":    sum(1 for v in vals if v is not None),
        }

    print(f"  -> tau_z = {stats['tortuosity_z']['mean']:.3f} "
          f"+/- {stats['tortuosity_z']['std']:.3f}  |  "
          f"D_eff_z = {stats['D_eff_z']['mean']:.2e}  |  "
          f"sigma_z = {stats['sigma_eff_z']['mean']:.3e}")

    return {
        "id":                   ds["id"],
        "label":                ds["label"],
        "source":               ds["source"],
        "material":             ds["material"],
        "cal_state":            ds["cal_state"],
        "cbd_method":           ds["cbd_method"],
        "cbd_omega":            ds["cbd_omega"],
        "volume_shape":         list(volume.shape),
        "full_phase_fractions": fracs_vol,
        "n_subvolumes":         len(records),
        "rve_size":             RVE_SIZE,
        "statistics":           stats,
        "per_subvolume":        records,
    }


def build_comparison_row(res):
    """Flatten one dataset result into a single comparison row."""
    s     = res["statistics"]
    fracs = res["full_phase_fractions"]
    row = {
        "id":              res["id"],
        "label":           res["label"],
        "source":          res["source"],
        "material":        res["material"],
        "cal_state":       res["cal_state"],
        "cbd_method":      res["cbd_method"],
        "cbd_omega":       res["cbd_omega"],
        "porosity_full":   fracs["pore"],
        "active_full":     fracs["active"],
        "cbd_full":        fracs["cbd"],
        "n_rves":          res["n_subvolumes"],
    }
    for prop in [
        "porosity", "connected_z",
        "tortuosity_x", "tortuosity_y", "tortuosity_z",
        "D_eff_z", "kappa_eff_z",
        "sigma_eff_x", "sigma_eff_y", "sigma_eff_z",
        "lambda_eff_x", "lambda_eff_y", "lambda_eff_z",
    ]:
        if prop in s:
            row[f"{prop}_mean"] = s[prop]["mean"]
            row[f"{prop}_std"]  = s[prop]["std"]
    return row


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _try_import_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("[WARNING] matplotlib not available; skipping figures.")
        return None


def generate_calendering_figure(comparison_rows, output_path):
    """
    Porosity vs tau_z / D_eff_z / sigma_eff_z scatter, coloured by cal state.
    Shows the porosity-tortuosity tradeoff between real cal and uncal electrodes.
    """
    plt = _try_import_matplotlib()
    if plt is None:
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    props = [
        ("porosity_full",   "tortuosity_z_mean", "tortuosity_z_std",
         r"Porosity [–]",          r"$\tau_z$ [–]"),
        ("porosity_full",   "D_eff_z_mean",      "D_eff_z_std",
         r"Porosity [–]",          r"$D_\mathrm{eff,z}$ [m² s⁻¹]"),
        ("porosity_full",   "sigma_eff_z_mean",  "sigma_eff_z_std",
         r"Porosity [–]",          r"$\sigma_\mathrm{eff,z}$ [S m⁻¹]"),
    ]
    palette = {"cal": "#2166AC", "uncal": "#D6604D"}
    marker  = {"NMC1": "o", "NMC2": "s"}

    for ax, (xk, yk, ek, xlabel, ylabel) in zip(axes, props):
        seen_labels = set()
        for row in comparison_rows:
            xv = row.get(xk)
            yv = row.get(yk)
            ev = row.get(ek) or 0.0
            if xv is None or yv is None:
                continue
            color = palette.get(row["cal_state"], "#888")
            mk    = marker.get(row["material"], "D")
            lbl   = f"{row['cal_state'].title()} ({row['material']})"
            kw    = {"label": lbl} if lbl not in seen_labels else {}
            seen_labels.add(lbl)
            ax.errorbar(xv, yv, yerr=ev, fmt=mk, color=color,
                        capsize=3, markersize=8, alpha=0.85,
                        markeredgecolor="black", markeredgewidth=0.5, **kw)

        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=8, framealpha=0.7)

    fig.suptitle(
        "Calendering Effect on Real NMC Electrodes\n"
        "(PUMA FVM, 32³ RVEs, mean ± std | circle=NMC1, square=NMC2)",
        fontsize=10,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] Saved: {output_path.name}")


def generate_cbd_sensitivity_figure(comparison_rows, output_path):
    """
    Bar chart: tau_z and sigma_eff_z for all calendered-NMC1 variants
    (bridge vs energy-w0.001 vs energy-w0.999), showing CBD sensitivity.
    """
    plt = _try_import_matplotlib()
    if plt is None:
        return

    # Include all cal-NMC1 datasets
    cal_nmc1 = [r for r in comparison_rows
                if r["cal_state"] == "cal" and r["material"] == "NMC1"]
    if len(cal_nmc1) < 2:
        print("[Figure] Not enough cal-NMC1 datasets for CBD sensitivity figure.")
        return

    n = len(cal_nmc1)
    labels     = [r["label"].replace(" (", "\n(") for r in cal_nmc1]
    tau_means  = [r.get("tortuosity_z_mean") for r in cal_nmc1]
    tau_stds   = [r.get("tortuosity_z_std") or 0 for r in cal_nmc1]
    sig_means  = [r.get("sigma_eff_z_mean") for r in cal_nmc1]
    sig_stds   = [r.get("sigma_eff_z_std") or 0 for r in cal_nmc1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    cmap = plt.cm.Blues(np.linspace(0.35, 0.85, n))  # type: ignore
    xs = range(n)

    for ax, means, stds, ylabel in [
        (ax1, tau_means, tau_stds, r"$\tau_z$ [–]"),
        (ax2, sig_means, sig_stds, r"$\sigma_\mathrm{eff,z}$ [S m⁻¹]"),
    ]:
        valid = [(i, m, s) for i, (m, s) in enumerate(zip(means, stds))
                 if m is not None]
        if not valid:
            continue
        idxs, ms, es = zip(*valid)
        ax.bar(idxs, ms, yerr=es, color=[cmap[i] for i in idxs],
               capsize=5, edgecolor="black", linewidth=0.7, alpha=0.9, width=0.6)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels, fontsize=8, rotation=20, ha="right")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "CBD Reconstruction Sensitivity — Calendered NMC1\n"
        "(bridge morphology vs energy minimisation, w=0.001 vs w=0.999)",
        fontsize=10,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] Saved: {output_path.name}")


def generate_heatmap_figure(comparison_rows, output_path):
    """
    Heatmap: all datasets (rows) x key properties (columns).
    Colour scale is normalised per column.
    """
    plt = _try_import_matplotlib()
    if plt is None:
        return
    import matplotlib.colors as mcolors

    props = [
        ("porosity_full",      "Porosity"),
        ("tortuosity_z_mean",  r"$\tau_z$ [–]"),
        ("D_eff_z_mean",       r"$D_\mathrm{eff,z}$"+"\n[m² s⁻¹]"),
        ("sigma_eff_z_mean",   r"$\sigma_z$"+"\n[S m⁻¹]"),
        ("lambda_eff_z_mean",  r"$\lambda_z$"+"\n[W m⁻¹ K⁻¹]"),
        ("connected_z_mean",   r"$f_\mathrm{conn,z}$"),
    ]

    labels = [r["label"].replace(" (", "\n(") for r in comparison_rows]
    n_rows = len(comparison_rows)
    n_cols = len(props)

    data = np.full((n_rows, n_cols), np.nan)
    for i, row in enumerate(comparison_rows):
        for j, (key, _) in enumerate(props):
            val = row.get(key)
            if val is not None:
                data[i, j] = float(val)

    # Widen figure to accommodate labels
    fig, axes = plt.subplots(1, n_cols, figsize=(16, max(5, n_rows * 0.65 + 2.0)))

    for j, (ax, (key, ptitle)) in enumerate(zip(axes, props)):
        col = data[:, j]
        vmin = np.nanmin(col) if not np.all(np.isnan(col)) else 0
        vmax = np.nanmax(col) if not np.all(np.isnan(col)) else 1
        if vmin == vmax:
            vmax = vmin + 1e-10
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        # Reverse colormap for tortuosity (lower is better for transport)
        cmap = "viridis_r" if "tortuosity" in key else "viridis"
        im = ax.imshow(col.reshape(-1, 1), cmap=cmap, norm=norm, aspect="auto")

        ax.set_xticks([])
        ax.set_yticks(range(n_rows))
        if j == 0:
            ax.set_yticklabels(labels, fontsize=7)
        else:
            ax.set_yticklabels([])
        ax.set_title(ptitle, fontsize=8, pad=6)

        for i, val in enumerate(col):
            if not np.isnan(val):
                text = (f"{val:.2f}" if 0.001 <= abs(val) < 1000 else f"{val:.1e}")
                brightness = norm(val)
                fc = "white" if brightness > 0.55 else "black"
                ax.text(0, i, text, ha="center", va="center",
                        fontsize=6.5, color=fc, fontweight="bold")

        cbar = fig.colorbar(im, ax=ax, fraction=0.07, pad=0.03, shrink=0.85)
        cbar.ax.tick_params(labelsize=6)

    # Highlight cal vs uncal rows with a border annotation
    for j, ax in enumerate(axes):
        for i, row in enumerate(comparison_rows):
            bg = "#DBEAFE" if row["cal_state"] == "cal" else "#FEE2E2"
            ax.add_patch(plt.Rectangle((-0.5, i - 0.5), 1, 1,
                                       fill=True, facecolor=bg, alpha=0.15,
                                       zorder=0))

    fig.suptitle(
        "All Tomography Datasets — PUMA Effective Properties (32³ RVE mean)\n"
        "Blue rows = calendered | Red rows = uncalendered",
        fontsize=9,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] Saved: {output_path.name}")


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _f(val, spec=".4g"):
    if val is None:
        return "N/A"
    try:
        return format(float(val), spec)
    except (TypeError, ValueError):
        return str(val)


def build_report(comparison_rows):
    lines = [
        "# All Tomography Datasets — Homogenization Report",
        "",
        "## Dataset Summary",
        "",
        "| ID | Source | Material | Cal state | CBD method | CBD ω | Porosity | τ_z (mean±std) | D_eff,z [m²/s] | σ_eff,z [S/m] |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in comparison_rows:
        omega = _f(r["cbd_omega"], ".3f") if r["cbd_omega"] is not None else "bridge"
        lines.append(
            f"| {r['id']} "
            f"| {r['source']} "
            f"| {r['material']} "
            f"| {r['cal_state']} "
            f"| {r['cbd_method']} "
            f"| {omega} "
            f"| {_f(r['porosity_full'], '.3f')} "
            f"| {_f(r.get('tortuosity_z_mean'), '.3f')} ± {_f(r.get('tortuosity_z_std'), '.3f')} "
            f"| {_f(r.get('D_eff_z_mean'), '.3e')} "
            f"| {_f(r.get('sigma_eff_z_mean'), '.3e')} |"
        )

    # Calendering comparison block
    cal_rows   = [r for r in comparison_rows if r["cal_state"] == "cal"]
    uncal_rows = [r for r in comparison_rows if r["cal_state"] == "uncal"]
    if cal_rows and uncal_rows:
        cal_tau_vals   = [r["tortuosity_z_mean"] for r in cal_rows if r.get("tortuosity_z_mean")]
        uncal_tau_vals = [r["tortuosity_z_mean"] for r in uncal_rows if r.get("tortuosity_z_mean")]
        cal_por_vals   = [r["porosity_full"] for r in cal_rows]
        uncal_por_vals = [r["porosity_full"] for r in uncal_rows]
        lines += [
            "",
            "## Calendering Effect Summary",
            "",
            f"Calendered samples:   mean porosity = {np.mean(cal_por_vals):.3f}, "
            f"mean τ_z = {np.mean(cal_tau_vals):.3f}",
            f"Uncalendered samples: mean porosity = {np.mean(uncal_por_vals):.3f}, "
            f"mean τ_z = {np.mean(uncal_tau_vals):.3f}",
            "",
            "Calendering reduces porosity and increases tortuosity, confirming the ionic "
            "transport penalty for densified electrode architectures.",
        ]

    # CBD sensitivity block
    cal_nmc1 = [r for r in comparison_rows
                if r["cal_state"] == "cal" and r["material"] == "NMC1"]
    if len(cal_nmc1) >= 2:
        tau_vals = [r["tortuosity_z_mean"] for r in cal_nmc1 if r.get("tortuosity_z_mean")]
        sig_vals = [r["sigma_eff_z_mean"] for r in cal_nmc1 if r.get("sigma_eff_z_mean")]
        lines += [
            "",
            "## CBD Reconstruction Sensitivity (Cal NMC1)",
            "",
            f"τ_z range across CBD methods/ω: {min(tau_vals):.3f} – {max(tau_vals):.3f}  "
            f"(spread = {max(tau_vals)-min(tau_vals):.3f})",
            f"σ_eff,z range: {min(sig_vals):.3e} – {max(sig_vals):.3e} S/m  "
            f"(spread = {max(sig_vals)-min(sig_vals):.3e})",
        ]

    lines += [
        "",
        "---",
        "*Generated by run_all_tomography_datasets.py using PUMA finite-volume solver.*",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[Setup] Loading PUMA compute function ...")
    namespace = load_battery_namespace()
    compute   = namespace["compute_battery_microstructure_metrics_puma"]

    all_results     = []
    comparison_rows = []

    for ds in DATASETS:
        if not Path(ds["file"]).exists():
            print(f"[SKIP] Not found: {ds['file'].name}")
            continue

        result = run_dataset(compute, ds)
        if result is None:
            print(f"  [SKIP] No converged results for {ds['id']}")
            continue
        all_results.append(result)
        comparison_rows.append(build_comparison_row(result))

        # Save individual JSON
        (OUT_DIR / f"{ds['id']}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )

    # Save combined outputs
    (RESULTS_DIR / "all_tomography_comparison.json").write_text(
        json.dumps({
            "config": {"rve_size": RVE_SIZE, "max_subvolumes": MAX_SUBVOLUMES, "seed": SEED},
            "datasets": comparison_rows,
        }, indent=2),
        encoding="utf-8",
    )
    write_csv(comparison_rows, RESULTS_DIR / "all_tomography_comparison.csv")
    print("\n[Saved] all_tomography_comparison.json / .csv")

    report = build_report(comparison_rows)
    (RESULTS_DIR / "all_tomography_report.md").write_text(report, encoding="utf-8")
    print("[Saved] all_tomography_report.md")

    # Figures
    print("\n[Generating figures ...]")
    generate_calendering_figure(
        comparison_rows, FIGURES_DIR / "tomo_calendering_effect.png"
    )
    generate_cbd_sensitivity_figure(
        comparison_rows, FIGURES_DIR / "tomo_cbd_sensitivity.png"
    )
    generate_heatmap_figure(
        comparison_rows, FIGURES_DIR / "tomo_all_datasets_heatmap.png"
    )

    # Console summary
    sep = "=" * 65
    print(f"\n{sep}")
    print(f"{'Label':<42} {'por':>6} {'tau_z':>8} {'D_z [m2/s]':>14}")
    print(sep)
    for r in comparison_rows:
        tau = r.get("tortuosity_z_mean")
        d   = r.get("D_eff_z_mean")
        tau_s = f"{tau:>8.3f}" if tau is not None else "     N/A"
        d_s   = f"{d:>14.3e}" if d is not None else "           N/A"
        print(f"  {r['label']:<40} {r['porosity_full']:>6.3f} {tau_s} {d_s}")

    print(f"\nDone. {len(comparison_rows)}/{len(DATASETS)} datasets processed.")


if __name__ == "__main__":
    main()
