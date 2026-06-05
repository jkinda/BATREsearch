"""
run_nrel_homogenization.py
--------------------------
Comprehensive PUMA homogenization study on the NREL NMC tomography volume.

Extracts multiple non-overlapping 32x32x32 RVE sub-volumes from the full
252x252x252 tomography cube, runs PUMA finite-volume homogenization on each,
and produces:

  results/nrel_homogenization_rve_study.json    -- full per-sub-volume results
  results/nrel_homogenization_statistics.json   -- mean +/- std across sub-volumes
  results/nrel_homogenization_rve_study.csv     -- tabular summary
  results/nrel_rve_convergence.json             -- RVE-size convergence study
  results/nrel_homogenization_report.md         -- human-readable report
  paper/figures/nrel_comparison.png             -- comparison vs synthetic classes
  paper/figures/nrel_rve_convergence.png        -- RVE convergence figure

Usage
-----
    python run_nrel_homogenization.py

The PUMA compute function is loaded from the notebook via load_battery_namespace.
Phase convention: 0 = pore, 1 = active material, 2 = carbon-binder domain (CBD).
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
NREL_TIF    = (
    ROOT / "data" / "nrel_battery_microstructures"
    / "nmc_1_uncal_withcbd_w001_binarized.tif"
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RVE_SIZE        = 32   # primary RVE side length (voxels)
MAX_SUBVOLUMES  = 20   # cap on sub-volumes in primary study (runtime control)
SEED            = 42   # reproducible random selection

# RVE-size convergence sweep
RVE_SIZES_SWEEP = [16, 20, 24, 28, 32]
N_SEEDS_SWEEP   = 5    # number of sub-volumes per size

# Physical constants -- must match notebook defaults
D_BULK         = 2.6e-10   # m2/s  electrolyte diffusivity
KAPPA_BULK     = 1.0       # S/m   electrolyte ionic conductivity
SIGMA_ACTIVE   = 0.1       # S/m
SIGMA_CBD      = 100.0     # S/m
PHASE_THERMAL  = {0: 0.60, 1: 2.20, 2: 0.35}   # W/(m.K)

PHASE_PORE   = 0
PHASE_ACTIVE = 1
PHASE_CBD    = 2


# ---------------------------------------------------------------------------
# Volume loading
# ---------------------------------------------------------------------------

def load_and_normalize_volume():
    """Load the NREL TIFF stack and guarantee phase labels are {0, 1, 2}."""
    raw = tifffile.imread(NREL_TIF)
    print(f"[NREL] Loaded volume: shape={raw.shape}, dtype={raw.dtype}")
    unique = np.unique(raw)
    print(f"[NREL] Unique phase values in TIFF: {unique.tolist()}")

    if set(unique.tolist()).issubset({0, 1, 2}):
        vol = raw.astype(np.uint16)
    else:
        # Remap sorted unique values -> 0, 1, 2
        label_map = {int(v): i for i, v in enumerate(sorted(unique.tolist()))}
        print(f"[NREL] Remapping: {label_map}")
        vol = np.zeros(raw.shape, dtype=np.uint16)
        for old, new in label_map.items():
            vol[raw == old] = new

    total = vol.size
    print(
        f"[NREL] Full-volume phase fractions: "
        f"pore={np.count_nonzero(vol==PHASE_PORE)/total:.3f}, "
        f"active={np.count_nonzero(vol==PHASE_ACTIVE)/total:.3f}, "
        f"CBD={np.count_nonzero(vol==PHASE_CBD)/total:.3f}"
    )
    return vol


# ---------------------------------------------------------------------------
# Sub-volume extraction
# ---------------------------------------------------------------------------

def extract_subvolumes(volume, rve_size, max_subvolumes=None, seed=42):
    """
    Extract non-overlapping cubic sub-volumes on a regular stride grid.

    Only sub-volumes containing all three phases (0, 1, 2) are kept.
    If more than max_subvolumes are found, a reproducible random subset
    is returned.

    Returns list of (ndarray, (iz, iy, ix)) tuples.
    """
    if volume.ndim != 3:
        raise ValueError(f"Expected 3-D volume, got shape {volume.shape}")
    sz, sy, sx = volume.shape

    candidates = []
    for iz in range(0, sz - rve_size + 1, rve_size):
        for iy in range(0, sy - rve_size + 1, rve_size):
            for ix in range(0, sx - rve_size + 1, rve_size):
                sv = volume[iz:iz+rve_size, iy:iy+rve_size, ix:ix+rve_size]
                if {0, 1, 2}.issubset(set(np.unique(sv).tolist())):
                    candidates.append((sv, (iz, iy, ix)))

    print(
        f"[NREL] Found {len(candidates)} valid {rve_size}³ sub-volumes "
        f"(all 3 phases present) in a {volume.shape} volume."
    )

    if max_subvolumes and len(candidates) > max_subvolumes:
        rng = random.Random(seed)
        candidates = rng.sample(candidates, max_subvolumes)
        print(f"[NREL] Sampled {max_subvolumes} sub-volumes (seed={seed}).")

    return candidates


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def finite_or_none(val):
    """Return float or None (JSON-safe, avoids inf/nan)."""
    if val is None:
        return None
    f = float(val)
    return None if not math.isfinite(f) else f


def safe_stats(values):
    """Mean and std of a list, ignoring None/non-finite entries."""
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
    """Flatten nested dicts and lists to a single-level dict for CSV."""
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


def write_csv(records, path):
    if not records:
        return
    flat = [flatten_record(r) for r in records]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


# ---------------------------------------------------------------------------
# Primary RVE study
# ---------------------------------------------------------------------------

def run_subvolume_study(compute, volume, rve_size=32, max_subvolumes=20, seed=42):
    """
    Run PUMA homogenization on a set of non-overlapping RVE sub-volumes.
    Returns list of per-sub-volume result dicts.
    """
    subvols = extract_subvolumes(volume, rve_size, max_subvolumes, seed)
    records = []

    for i, (sv, origin) in enumerate(subvols):
        iz, iy, ix = origin
        print(
            f"  [{i+1:>2}/{len(subvols)}] origin=({iz:>3},{iy:>3},{ix:>3}) ...",
            end=" ", flush=True
        )
        results, _fields = compute(sv, quiet=True)

        record = {
            "sub_volume_index": i,
            "origin_zyx":       [iz, iy, ix],
            "shape":            list(sv.shape),
            "phase_fractions":  phase_fractions_dict(sv),
            "porosity":         float(results["porosity"]),
            "connected_pore_fraction_z": float(results["connected_pore_fraction"]),
            # Tortuosity
            "tortuosity_x": finite_or_none(results["tortuosity"].get("x")),
            "tortuosity_y": finite_or_none(results["tortuosity"].get("y")),
            "tortuosity_z": finite_or_none(results["tortuosity"].get("z")),
            # Effective diffusivity
            "D_eff_x": finite_or_none(results["D_eff"].get("x")),
            "D_eff_y": finite_or_none(results["D_eff"].get("y")),
            "D_eff_z": finite_or_none(results["D_eff"].get("z")),
            # Effective ionic conductivity
            "kappa_eff_x": finite_or_none(results["kappa_eff"].get("x")),
            "kappa_eff_y": finite_or_none(results["kappa_eff"].get("y")),
            "kappa_eff_z": finite_or_none(results["kappa_eff"].get("z")),
            # Effective electronic conductivity
            "sigma_eff_x": finite_or_none(results["sigma_eff"].get("x")),
            "sigma_eff_y": finite_or_none(results["sigma_eff"].get("y")),
            "sigma_eff_z": finite_or_none(results["sigma_eff"].get("z")),
            # Effective thermal conductivity
            "lambda_eff_x": finite_or_none(results["lambda_eff"].get("x")),
            "lambda_eff_y": finite_or_none(results["lambda_eff"].get("y")),
            "lambda_eff_z": finite_or_none(results["lambda_eff"].get("z")),
        }
        records.append(record)
        print(
            f"tau_z={record['tortuosity_z']:.3f}, "
            f"D_eff_z={record['D_eff_z']:.3e}, "
            f"sigma_eff_z={record['sigma_eff_z']:.3e}"
        )

    return records


def compute_statistics(records):
    """Aggregate per-sub-volume records into mean +/- std."""
    scalar_keys = [
        "porosity", "connected_pore_fraction_z",
        "tortuosity_x", "tortuosity_y", "tortuosity_z",
        "D_eff_x", "D_eff_y", "D_eff_z",
        "kappa_eff_x", "kappa_eff_y", "kappa_eff_z",
        "sigma_eff_x", "sigma_eff_y", "sigma_eff_z",
        "lambda_eff_x", "lambda_eff_y", "lambda_eff_z",
    ]
    stats = {}
    for key in scalar_keys:
        vals = [r.get(key) for r in records]
        mean, std = safe_stats(vals)
        stats[key] = {
            "mean": mean,
            "std":  std,
            "n":    sum(1 for v in vals if v is not None),
        }
    return stats


# ---------------------------------------------------------------------------
# RVE size convergence study
# ---------------------------------------------------------------------------

def rve_convergence_study(compute, volume, sizes, n_seeds, seed=42):
    """
    For each RVE side length in sizes, extract n_seeds sub-volumes and
    run homogenization. Returns {size_int: [result_dict, ...]}.
    """
    rng = random.Random(seed)
    results_by_size = {}

    for size in sizes:
        print(f"\n  Size {size}^3 voxels ...", flush=True)
        subvols = extract_subvolumes(
            volume, size, max_subvolumes=None, seed=rng.randint(0, 999999)
        )
        if not subvols:
            print(f"    No valid sub-volumes at size {size}.")
            results_by_size[size] = []
            continue

        selected = subvols[:n_seeds]
        size_records = []
        for sv, origin in selected:
            res, _ = compute(sv, quiet=True)
            size_records.append({
                "origin_zyx":   list(origin),
                "porosity":     float(res["porosity"]),
                "tau_z":        finite_or_none(res["tortuosity"].get("z")),
                "D_eff_z":      finite_or_none(res["D_eff"].get("z")),
                "sigma_eff_z":  finite_or_none(res["sigma_eff"].get("z")),
                "lambda_eff_z": finite_or_none(res["lambda_eff"].get("z")),
            })

        taus = [r["tau_z"] for r in size_records if r["tau_z"] is not None]
        mu, sig = safe_stats(taus)
        print(
            f"    tau_z: mean={mu:.3f} +/- {sig:.3f}  (n={len(taus)})"
        )
        results_by_size[size] = size_records

    return results_by_size


# ---------------------------------------------------------------------------
# Synthetic comparison loader
# ---------------------------------------------------------------------------

def load_synthetic_comparison():
    """Load results from the existing synthetic electrode class comparison."""
    path = RESULTS_DIR / "realistic_electrode_class_comparison.json"
    if not path.exists():
        print("[WARNING] Synthetic comparison file not found; skipping comparison.")
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return {item["class"]: item for item in data["classes"]}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def generate_comparison_figure(stats, synthetic, output_path):
    """
    Bar chart: NREL mean +/- std vs 3 synthetic electrode classes.
    Properties: tau_z, D_eff_z, sigma_eff_z, lambda_eff_z.
    Saved at 300 DPI.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARNING] matplotlib not available; skipping figure.")
        return

    # (nrel_stats_key, synthetic_json_key, axis_label, log_scale)
    props = [
        ("tortuosity_z",  "tortuosity_z",       r"$\tau_z$ [–]",               False),
        ("D_eff_z",       "D_eff_z_m2_s",       r"$D_\mathrm{eff,z}$ [m²/s]",  True),
        ("sigma_eff_z",   "sigma_eff_z_S_m",    r"$\sigma_\mathrm{eff,z}$ [S/m]", True),
        ("lambda_eff_z",  "lambda_eff_z_W_m_K", r"$\lambda_\mathrm{eff,z}$ [W m⁻¹ K⁻¹]", False),
    ]

    class_order = [
        ("random_particle_packing", "Random\npacking",  "#4C72B0"),
        ("calendered_compressed",   "Calendered",       "#DD8452"),
        ("graded_porosity",         "Graded\nporosity", "#55A868"),
    ]
    nrel_color = "#C44E52"

    fig, axes = plt.subplots(1, 4, figsize=(15, 5))

    for ax, (nk, sk, ylabel, log_scale) in zip(axes, props):
        bars_data = []   # (label, value, error, color)

        nrel_mean = stats.get(nk, {}).get("mean")
        nrel_std  = stats.get(nk, {}).get("std") or 0.0
        if nrel_mean is not None:
            bars_data.append(("NREL NMC\ntomography", nrel_mean, nrel_std, nrel_color))

        for cls_key, cls_label, color in class_order:
            if synthetic and cls_key in synthetic:
                val = synthetic[cls_key].get(sk)
                if val is not None:
                    bars_data.append((cls_label, float(val), 0.0, color))

        if not bars_data:
            ax.set_visible(False)
            continue

        labels, heights, errors, colors = zip(*bars_data)
        xs = range(len(heights))
        ax.bar(xs, heights, yerr=errors, color=colors,
               capsize=5, edgecolor="black", linewidth=0.7, alpha=0.85, width=0.6)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=9)
        if log_scale:
            ax.set_yscale("log")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", labelsize=8)

    fig.suptitle(
        "NREL NMC Tomography vs Synthetic Electrode Classes\n"
        "(PUMA finite-volume homogenization, 32\u00b3 voxel RVEs, mean \u00b1 std)",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] Saved: {output_path}")


def generate_convergence_figure(convergence_data, output_path):
    """
    Errorbar plots of tau_z and D_eff_z vs RVE side length.
    Saved at 300 DPI.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARNING] matplotlib not available; skipping figure.")
        return

    sizes = sorted(convergence_data.keys())

    def collect(key):
        means, stds, ns = [], [], []
        for sz in sizes:
            vals = [r[key] for r in convergence_data[sz] if r.get(key) is not None]
            mu, sig = safe_stats(vals)
            means.append(mu)
            stds.append(sig if sig is not None else 0.0)
            ns.append(len(vals))
        return means, stds, ns

    tau_means, tau_stds, tau_ns = collect("tau_z")
    d_means,   d_stds,   d_ns   = collect("D_eff_z")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.5))

    for ax, means, stds, ns, ylabel, title in [
        (ax1, tau_means, tau_stds, tau_ns,
         r"$\tau_z$ [–]", "Tortuosity convergence"),
        (ax2, d_means,   d_stds,   d_ns,
         r"$D_\mathrm{eff,z}$ [m² s⁻¹]", "Diffusivity convergence"),
    ]:
        valid = [
            (sz, m, s, n)
            for sz, m, s, n in zip(sizes, means, stds, ns)
            if m is not None
        ]
        if not valid:
            ax.set_visible(False)
            continue
        xs, ys, es, ns_v = zip(*valid)
        ax.errorbar(xs, ys, yerr=es, marker="o", color="#4C72B0",
                    capsize=5, linewidth=1.8, markersize=7, markerfacecolor="white",
                    markeredgewidth=1.5)
        for x, y, n in zip(xs, ys, ns_v):
            ax.annotate(f"n={n}", (x, y), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=7, color="#555555")
        ax.set_xlabel("RVE side length [voxels]", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "RVE Size Convergence — NREL NMC 1-UNCAL Tomography",
        fontsize=11
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] Saved: {output_path}")


def generate_spatial_variability_figure(records, volume_shape, rve_size, output_path):
    """
    Heatmaps of tau_z and D_eff_z across the XY grid of sub-volumes.
    Only meaningful when volume is large enough for a grid (e.g. 252^3).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARNING] matplotlib not available; skipping figure.")
        return

    # Build a 2D grid from (iy, ix) sub-volume positions
    # Use the iy/ix origin to map into a grid
    stride = rve_size
    sz, sy, sx = volume_shape
    ny_grid = sy // stride
    nx_grid = sx // stride

    tau_grid   = np.full((ny_grid, nx_grid), np.nan)
    d_eff_grid = np.full((ny_grid, nx_grid), np.nan)

    for rec in records:
        _, iy, ix = rec["origin_zyx"]
        gy = iy // stride
        gx = ix // stride
        if 0 <= gy < ny_grid and 0 <= gx < nx_grid:
            if rec["tortuosity_z"] is not None:
                tau_grid[gy, gx]   = rec["tortuosity_z"]
            if rec["D_eff_z"] is not None:
                d_eff_grid[gy, gx] = rec["D_eff_z"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    for ax, grid, title, cmap, fmt in [
        (ax1, tau_grid,   r"$\tau_z$ spatial map", "viridis_r", "{:.2f}"),
        (ax2, d_eff_grid, r"$D_\mathrm{eff,z}$ spatial map [m² s⁻¹]", "plasma", "{:.2e}"),
    ]:
        im = ax.imshow(grid, cmap=cmap, origin="upper",
                       extent=[0, nx_grid*stride, ny_grid*stride, 0])
        ax.set_xlabel("x [voxels]", fontsize=9)
        ax.set_ylabel("y [voxels]", fontsize=9)
        ax.set_title(title, fontsize=10)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)
        # Annotate each cell
        for gy in range(ny_grid):
            for gx in range(nx_grid):
                val = grid[gy, gx]
                if not np.isnan(val):
                    ax.text(
                        gx * stride + stride / 2,
                        gy * stride + stride / 2,
                        fmt.format(val),
                        ha="center", va="center", fontsize=6, color="white",
                        fontweight="bold",
                    )

    fig.suptitle(
        f"Spatial variability across {rve_size}³ RVE grid — NREL NMC tomography",
        fontsize=11,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] Saved: {output_path}")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _fmt(val, spec=".4g"):
    if val is None:
        return "N/A"
    try:
        return format(float(val), spec)
    except (TypeError, ValueError):
        return str(val)


def build_report(stats, records, convergence_data, synthetic, volume_shape, rve_size):
    n = len(records)
    lines = [
        "# NREL NMC Tomography Homogenization Report",
        "",
        "## Source",
        "",
        "**Dataset:** NREL/NLR Battery Microstructure Library — NMC 1-UNCAL ternary "
        "segmented volume with CBD morphology (omega = 0.01)",
        f"**Full volume shape:** {volume_shape[0]} × {volume_shape[1]} × {volume_shape[2]} voxels",
        f"**RVE size:** {rve_size}³ voxels",
        f"**Sub-volumes analyzed:** {n}",
        "",
        "## Mean Properties Across Sub-volumes (mean ± std)",
        "",
        "| Property | Mean | Std | n |",
        "|---|---|---|---|",
    ]
    for prop, s in stats.items():
        lines.append(
            f"| {prop} | {_fmt(s['mean'])} | {_fmt(s['std'])} | {s['n']} |"
        )

    lines += [
        "",
        "## Comparison with Synthetic Electrode Classes",
        "",
        "| Class | Porosity | τ_z | D_eff_z [m²/s] | σ_eff_z [S/m] | λ_eff_z [W/(m·K)] |",
        "|---|---|---|---|---|---|",
    ]
    if synthetic:
        for cls, row in synthetic.items():
            lines.append(
                f"| {cls} "
                f"| {_fmt(row.get('pore_fraction'), '.3f')} "
                f"| {_fmt(row.get('tortuosity_z'), '.3f')} "
                f"| {_fmt(row.get('D_eff_z_m2_s'), '.3e')} "
                f"| {_fmt(row.get('sigma_eff_z_S_m'), '.3e')} "
                f"| {_fmt(row.get('lambda_eff_z_W_m_K'), '.4f')} |"
            )
    nrl_por = stats["porosity"]["mean"]
    nrl_tau = stats["tortuosity_z"]["mean"]
    nrl_d   = stats["D_eff_z"]["mean"]
    nrl_sig = stats["sigma_eff_z"]["mean"]
    nrl_lam = stats["lambda_eff_z"]["mean"]
    lines.append(
        f"| **NREL NMC (mean ± std)** "
        f"| {_fmt(nrl_por, '.3f')} ± {_fmt(stats['porosity']['std'], '.3f')} "
        f"| {_fmt(nrl_tau, '.3f')} ± {_fmt(stats['tortuosity_z']['std'], '.3f')} "
        f"| {_fmt(nrl_d, '.3e')} ± {_fmt(stats['D_eff_z']['std'], '.3e')} "
        f"| {_fmt(nrl_sig, '.3e')} ± {_fmt(stats['sigma_eff_z']['std'], '.3e')} "
        f"| {_fmt(nrl_lam, '.4f')} ± {_fmt(stats['lambda_eff_z']['std'], '.4f')} |"
    )

    lines += [
        "",
        "## RVE Size Convergence",
        "",
        "| RVE size [voxels] | τ_z mean | τ_z std | D_eff_z mean | D_eff_z std | n |",
        "|---|---|---|---|---|---|",
    ]
    for size in sorted(convergence_data.keys()):
        recs = convergence_data[size]
        taus = [r["tau_z"] for r in recs if r.get("tau_z") is not None]
        defs = [r["D_eff_z"] for r in recs if r.get("D_eff_z") is not None]
        tm, ts = safe_stats(taus)
        dm, ds = safe_stats(defs)
        lines.append(
            f"| {size} "
            f"| {_fmt(tm, '.3f')} | {_fmt(ts, '.3f')} "
            f"| {_fmt(dm, '.3e')} | {_fmt(ds, '.3e')} "
            f"| {len(taus)} |"
        )

    lines += [
        "",
        "## Scientific Notes",
        "",
        "The NREL NMC 1-UNCAL sample is an **uncalendered** (not calendered/compressed) "
        "electrode. Its high porosity (~52%) places it in a different regime from the "
        "synthetic calendered and random-packing classes (~30–35% porosity). "
        "Consequently, tortuosity is lower (transport is less impeded) while the "
        "volume fraction of active material is reduced. This comparison highlights "
        "the strong sensitivity of effective transport properties to electrode "
        "microstructure and processing history.",
        "",
        "Generated by run_nrel_homogenization.py using PUMA finite-volume solver.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    # Load PUMA compute function from notebook namespace
    print("[Setup] Loading PUMA compute function ...")
    namespace = load_battery_namespace()
    compute   = namespace["compute_battery_microstructure_metrics_puma"]

    # Load and normalize the NREL volume
    volume = load_and_normalize_volume()

    # ------------------------------------------------------------------
    # 1. Primary RVE study: 20 non-overlapping 32^3 sub-volumes
    # ------------------------------------------------------------------
    sep = "=" * 65
    print(f"\n{sep}")
    print(f"PRIMARY RVE STUDY  ({RVE_SIZE}^3 voxels, up to {MAX_SUBVOLUMES} sub-volumes)")
    print(sep)
    records = run_subvolume_study(compute, volume, RVE_SIZE, MAX_SUBVOLUMES, SEED)
    stats   = compute_statistics(records)

    print(f"\n[Summary] tau_z      = {stats['tortuosity_z']['mean']:.3f} +/- {stats['tortuosity_z']['std']:.3f}")
    print(f"[Summary] D_eff_z    = {stats['D_eff_z']['mean']:.3e} +/- {stats['D_eff_z']['std']:.3e} m2/s")
    print(f"[Summary] sigma_eff_z= {stats['sigma_eff_z']['mean']:.3e} +/- {stats['sigma_eff_z']['std']:.3e} S/m")
    print(f"[Summary] lambda_z   = {stats['lambda_eff_z']['mean']:.4f} +/- {stats['lambda_eff_z']['std']:.4f} W/(m.K)")

    # ------------------------------------------------------------------
    # 2. RVE size convergence study
    # ------------------------------------------------------------------
    print(f"\n{sep}")
    print(f"RVE SIZE CONVERGENCE  (sizes={RVE_SIZES_SWEEP}, n_seeds={N_SEEDS_SWEEP})")
    print(sep)
    convergence = rve_convergence_study(compute, volume, RVE_SIZES_SWEEP, N_SEEDS_SWEEP, SEED)

    # ------------------------------------------------------------------
    # 3. Load synthetic comparison
    # ------------------------------------------------------------------
    synthetic = load_synthetic_comparison()

    # ------------------------------------------------------------------
    # 4. Save results
    # ------------------------------------------------------------------
    print(f"\n{sep}")
    print("SAVING RESULTS")
    print(sep)

    nrel_output = {
        "source": {
            "dataset": "NREL/NLR Battery Microstructure Library — NMC 1-UNCAL "
                       "ternary segmented, CBD morphology omega=0.01",
            "local_file":        str(NREL_TIF.relative_to(ROOT)),
            "full_volume_shape": list(volume.shape),
            "rve_size":          RVE_SIZE,
            "n_subvolumes":      len(records),
            "seed":              SEED,
        },
        "statistics":   stats,
        "per_subvolume": records,
    }
    (RESULTS_DIR / "nrel_homogenization_rve_study.json").write_text(
        json.dumps(nrel_output, indent=2), encoding="utf-8"
    )
    print("[Saved] nrel_homogenization_rve_study.json")

    conv_output = {
        "sizes_voxels": RVE_SIZES_SWEEP,
        "n_seeds":      N_SEEDS_SWEEP,
        "seed":         SEED,
        "results":      {str(sz): v for sz, v in convergence.items()},
    }
    (RESULTS_DIR / "nrel_rve_convergence.json").write_text(
        json.dumps(conv_output, indent=2), encoding="utf-8"
    )
    print("[Saved] nrel_rve_convergence.json")

    stats_rows = [{"property": k, **v} for k, v in stats.items()]
    write_csv(stats_rows, RESULTS_DIR / "nrel_homogenization_statistics.csv")
    print("[Saved] nrel_homogenization_statistics.csv")

    write_csv(records, RESULTS_DIR / "nrel_homogenization_rve_study.csv")
    print("[Saved] nrel_homogenization_rve_study.csv")

    report = build_report(stats, records, convergence, synthetic, volume.shape, RVE_SIZE)
    (RESULTS_DIR / "nrel_homogenization_report.md").write_text(report, encoding="utf-8")
    print("[Saved] nrel_homogenization_report.md")

    # ------------------------------------------------------------------
    # 5. Figures
    # ------------------------------------------------------------------
    print(f"\n{sep}")
    print("GENERATING FIGURES")
    print(sep)

    generate_comparison_figure(
        stats, synthetic,
        FIGURES_DIR / "nrel_comparison.png",
    )
    generate_convergence_figure(
        convergence,
        FIGURES_DIR / "nrel_rve_convergence.png",
    )
    generate_spatial_variability_figure(
        records, volume.shape, RVE_SIZE,
        FIGURES_DIR / "nrel_spatial_variability.png",
    )

    print("\nDone. All results written to results/ and paper/figures/")


if __name__ == "__main__":
    main()
