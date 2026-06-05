"""
Generate all publication figures for the composite-electrode homogenization paper.

Saves each figure as:
  paper/figures/<name>.pdf   — vector, suitable for journal submission
  paper/figures/<name>.png   — raster at 300 DPI for previews and DOCX drafts

Colour palette: Okabe-Ito (universally colour-blind-safe)
  OI["blue"]       #0072B2
  OI["vermillion"] #D55E00
  OI["green"]      #009E73
  OI["orange"]     #E69F00
  OI["sky"]        #56B4E9
  OI["yellow"]     #F0E442
  OI["purple"]     #CC79A7
  OI["black"]      #000000
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT    = Path(__file__).resolve().parents[1]
PAPER   = ROOT / "paper"
FIGURES = PAPER / "figures"

RESULTS             = ROOT / "results" / "battery_homogenization_results.json"
CLASS_RESULTS       = ROOT / "results" / "realistic_electrode_class_comparison.json"
PARAMETRIC_RESULTS  = ROOT / "results" / "parametric_battery_design_study.json"
BATTERY_MODEL_RESULTS = ROOT / "results" / "battery_model_coupling_results.json"
VALIDATION_RESULTS  = ROOT / "results" / "validation_benchmarks.json"
UNCERTAINTY_RESULTS = ROOT / "results" / "uncertainty_rve_analysis.json"
SURROGATE_RESULTS   = ROOT / "results" / "surrogate_training_results.json"
MULTISEED_RESULTS   = ROOT / "results" / "parametric_multi_seed_results.json"
NREL_STATS          = ROOT / "results" / "nrel_homogenization_statistics.csv"
NREL_RVE_CSV        = ROOT / "results" / "nrel_homogenization_rve_study.csv"
NREL_RVE_JSON       = ROOT / "results" / "nrel_homogenization_rve_study.json"
PYBAMM_RESULTS      = ROOT / "results" / "pybamm_validation_results.json"

# ---------------------------------------------------------------------------
# Colour palette (Okabe-Ito, 2008 — universally colour-blind-safe)
# ---------------------------------------------------------------------------
OI = {
    "orange":    "#E69F00",
    "sky":       "#56B4E9",
    "green":     "#009E73",
    "yellow":    "#F0E442",
    "blue":      "#0072B2",
    "vermillion":"#D55E00",
    "purple":    "#CC79A7",
    "black":     "#000000",
}

# Convenience list for cycling
OI_CYCLE = [OI["blue"], OI["vermillion"], OI["green"],
            OI["orange"], OI["sky"], OI["purple"], OI["yellow"]]

# Per-electrode-class colours (consistent across all figures)
CLASS_COLORS = {
    "random_particle_packing": OI["blue"],
    "calendered_compressed":   OI["vermillion"],
    "graded_porosity":         OI["green"],
}
CLASS_LABELS = {
    "random_particle_packing": "Random\npacking",
    "calendered_compressed":   "Calendered",
    "graded_porosity":         "Graded\nporosity",
}

DPI = 300


# ---------------------------------------------------------------------------
# Helper: save figure as both PDF and PNG
# ---------------------------------------------------------------------------
def savefig(fig, name: str) -> None:
    """Save *fig* to paper/figures/ as both PDF (vector) and PNG (300 DPI)."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.pdf + .png")


# ---------------------------------------------------------------------------
# 1. Transport properties — baseline electrode
# ---------------------------------------------------------------------------
def save_transport_figure(results):
    rows       = results["directional_results"]
    directions = [row["direction"] for row in rows]
    x          = np.arange(len(directions))

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), constrained_layout=True)
    panels = [
        ("tortuosity",    "Tortuosity [-]",              "Tortuosity"),
        ("D_eff_m2_s",    r"$D_\mathrm{eff}$ [m² s⁻¹]",  "Effective diffusivity"),
        ("kappa_eff_S_m", r"$\kappa_\mathrm{eff}$ [S m⁻¹]", "Ionic conductivity"),
        ("sigma_eff_S_m", r"$\sigma_\mathrm{eff}$ [S m⁻¹]", "Electronic conductivity"),
    ]
    colors = [OI["blue"], OI["vermillion"], OI["green"]]

    for ax, (key, ylabel, title) in zip(axes.ravel(), panels):
        values = [row[key] for row in rows]
        ax.bar(x, values, color=colors, width=0.62)
        ax.set_xticks(x, directions)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        if key == "D_eff_m2_s":
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    fig.suptitle("Finite-volume homogenised electrode transport properties", fontsize=12)
    savefig(fig, "fig_transport_properties")


# ---------------------------------------------------------------------------
# 2. Connectivity + thermal
# ---------------------------------------------------------------------------
def save_thermal_connectivity_figure(results):
    rows       = results["directional_results"]
    directions = [row["direction"] for row in rows]
    x          = np.arange(len(directions))

    fig, ax1 = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    ax2 = ax1.twinx()

    connectivity = [row["connected_pore_fraction"] for row in rows]
    thermal      = [row["lambda_eff_W_m_K"] for row in rows]

    ax1.bar(x - 0.18, connectivity, width=0.36, color=OI["purple"],
            label="Connected pore fraction")
    ax2.bar(x + 0.18, thermal, width=0.36, color=OI["orange"],
            label=r"$\lambda_\mathrm{eff}$")

    ax1.set_xticks(x, directions)
    ax1.set_ylim(0.94, 1.0)
    ax1.set_ylabel("Connected pore fraction [-]")
    ax2.set_ylabel(r"$\lambda_\mathrm{eff}$ [W m⁻¹ K⁻¹]")
    ax1.grid(axis="y", alpha=0.25)
    ax1.set_title("Connectivity and effective thermal transport")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right")

    savefig(fig, "fig_connectivity_thermal")


# ---------------------------------------------------------------------------
# 3. Workflow pipeline
# ---------------------------------------------------------------------------
def save_pipeline_figure():
    fig, ax = plt.subplots(figsize=(9.2, 2.8), constrained_layout=True)
    ax.axis("off")

    boxes = [
        ("Voxel electrode\npore / active / CBD",           0.08),
        ("PUMA finite-volume\ncell problems",               0.31),
        ("Effective tensors\nD, κ, σ, λ",                  0.55),
        ("Battery model inputs\nSPMe / P2D / design maps", 0.80),
    ]

    for text, xpos in boxes:
        rect = plt.Rectangle(
            (xpos - 0.1, 0.38), 0.2, 0.32,
            facecolor="#eef4f7", edgecolor=OI["blue"], lw=1.4,
        )
        ax.add_patch(rect)
        ax.text(xpos, 0.54, text, ha="center", va="center", fontsize=9)

    for start, end in zip(boxes[:-1], boxes[1:]):
        ax.annotate(
            "",
            xy=(end[1] - 0.115, 0.54),
            xytext=(start[1] + 0.115, 0.54),
            arrowprops=dict(arrowstyle="->", lw=1.5, color=OI["blue"]),
        )

    ax.text(
        0.5, 0.16,
        "Microstructure-resolved homogenisation workflow for composite battery electrodes",
        ha="center", fontsize=11,
    )
    savefig(fig, "fig_workflow_pipeline")


# ---------------------------------------------------------------------------
# 4. Electrode-class slices
# ---------------------------------------------------------------------------
def save_electrode_class_slices():
    slices_dir = ROOT / "results" / "microstructure_slices"
    names = [
        ("random_particle_packing", "Random packing"),
        ("calendered_compressed",   "Calendered/compressed"),
        ("graded_porosity",         "Graded porosity"),
    ]
    # Phase 0 = pore (light), 1 = active (dark green), 2 = CBD (orange)
    cmap = mcolors.ListedColormap(["#f4f7fb", OI["green"], OI["orange"]])

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), constrained_layout=True)
    for ax, (name, title) in zip(axes, names):
        data = np.load(slices_dir / f"{name}_zmid.npy")
        ax.imshow(data.T, origin="lower", cmap=cmap,
                  vmin=0, vmax=2, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Representative explicit three-phase electrode microstructures", fontsize=12)
    savefig(fig, "fig_realistic_electrode_classes")


# ---------------------------------------------------------------------------
# 5. Electrode class comparison
# ---------------------------------------------------------------------------
def save_class_comparison_figure():
    if not CLASS_RESULTS.exists():
        return
    data  = json.loads(CLASS_RESULTS.read_text(encoding="utf-8"))
    rows  = data["classes"]
    order  = ["random_particle_packing", "calendered_compressed", "graded_porosity"]
    labels = [CLASS_LABELS[c] for c in order]
    colors = [CLASS_COLORS[c] for c in order]
    x      = np.arange(len(order))
    by_class = {row["class"]: row for row in rows}

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), constrained_layout=True)
    panels = [
        ("tortuosity_z",               r"$\tau_z$ [-]",                    "Through-thickness tortuosity"),
        ("D_eff_z_vs_bruggeman_ratio",  r"$D_{\mathrm{eff},z}$ / Bruggeman [-]", "Transport vs Bruggeman"),
        ("sigma_eff_z_S_m",            r"$\sigma_{\mathrm{eff},z}$ [S m⁻¹]",     "Electronic conductivity"),
        ("lambda_eff_z_W_m_K",         r"$\lambda_{\mathrm{eff},z}$ [W m⁻¹ K⁻¹]","Thermal conductivity"),
    ]

    for ax, (key, ylabel, title) in zip(axes.ravel(), panels):
        values = [by_class[c][key] for c in order]
        ax.bar(x, values, color=colors, width=0.62)
        ax.set_xticks(x, labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        if key == "D_eff_z_vs_bruggeman_ratio":
            ax.axhline(1.0, color=OI["black"], lw=1.0, ls="--")

    fig.suptitle("Impact of electrode class on homogenised effective properties", fontsize=12)
    savefig(fig, "fig_realistic_class_comparison")


# ---------------------------------------------------------------------------
# 6. Anisotropic tensor heatmaps
# ---------------------------------------------------------------------------
def save_anisotropic_tensor_heatmaps():
    if not CLASS_RESULTS.exists():
        return
    data     = json.loads(CLASS_RESULTS.read_text(encoding="utf-8"))["classes"]
    classes  = ["random_particle_packing", "calendered_compressed", "graded_porosity"]
    labels   = ["Random packing", "Calendered", "Graded"]
    properties = [
        ("D_eff",      r"$D_\mathrm{eff}$ [m² s⁻¹]",          "D_eff_{}_m2_s"),
        ("kappa_eff",  r"$\kappa_\mathrm{eff}$ [S m⁻¹]",       "kappa_eff_{}_S_m"),
        ("sigma_eff",  r"$\sigma_\mathrm{eff}$ [S m⁻¹]",       "sigma_eff_{}_S_m"),
        ("lambda_eff", r"$\lambda_\mathrm{eff}$ [W m⁻¹ K⁻¹]",  "lambda_eff_{}_W_m_K"),
        ("tortuosity", "Tortuosity [-]",                        "tortuosity_{}"),
        ("connectivity","Connectivity [-]",                      "connectivity_{}"),
    ]
    by_class = {row["class"]: row for row in data}

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), constrained_layout=True)
    for ax, (_name, title, template) in zip(axes.ravel(), properties):
        matrix = np.array(
            [
                [float(by_class[cls][template.format(d)]) for d in ("x", "y", "z")]
                for cls in classes
            ]
        )
        image = ax.imshow(matrix, aspect="auto", cmap="viridis")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([0, 1, 2], ["x", "y", "z"])
        ax.set_yticks(range(len(labels)), labels)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                v    = matrix[i, j]
                text = f"{v:.1e}" if abs(v) >= 1e3 or (0 < abs(v) < 1e-2) else f"{v:.2f}"
                ax.text(j, i, text, ha="center", va="center", color="white", fontsize=7)
        fig.colorbar(image, ax=ax, shrink=0.78)

    fig.suptitle("Full anisotropic tensor components by electrode class", fontsize=13)
    savefig(fig, "fig_anisotropic_tensor_heatmaps")


# ---------------------------------------------------------------------------
# 7. Parametric design maps (single-seed)
# ---------------------------------------------------------------------------
def _param_rows(study):
    data = json.loads(PARAMETRIC_RESULTS.read_text(encoding="utf-8"))
    return [row for row in data["cases"] if row["study"] == study]


def save_parametric_design_maps():
    if not PARAMETRIC_RESULTS.exists():
        return

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4), constrained_layout=True)

    # --- Porosity ---
    porosity = sorted(_param_rows("porosity"), key=lambda r: r["porosity_target"])
    axes[0, 0].plot(
        [r["porosity_target"] for r in porosity],
        [r["D_eff_z_vs_bruggeman_ratio"] for r in porosity],
        marker="o", color=OI["blue"],
    )
    axes[0, 0].set_title("Porosity")
    axes[0, 0].set_xlabel("Target porosity")
    axes[0, 0].set_ylabel(r"$D_{\mathrm{eff},z}$ / Bruggeman")

    # --- CBD loading ---
    cbd = sorted(_param_rows("cbd_loading"), key=lambda r: r["cbd_fraction_target"])
    axes[0, 1].plot(
        [r["cbd_fraction_target"] for r in cbd],
        [r["sigma_eff_z_S_m"] for r in cbd],
        marker="o", color=OI["vermillion"],
    )
    axes[0, 1].set_title("CBD fraction / active loading")
    axes[0, 1].set_xlabel("CBD volume fraction")
    axes[0, 1].set_ylabel(r"$\sigma_{\mathrm{eff},z}$ [S m⁻¹]")

    # --- Particle-size distribution ---
    psd = _param_rows("particle_size_distribution")
    axes[0, 2].bar(
        [r["particle_size_distribution"] for r in psd],
        [r["tortuosity_z"] for r in psd],
        color=OI["green"],
    )
    axes[0, 2].set_title("Particle-size distribution")
    axes[0, 2].set_xlabel("PSD class")
    axes[0, 2].set_ylabel(r"$\tau_z$")

    # --- Calendering ---
    compression = sorted(_param_rows("calendering"), key=lambda r: r["compression_ratio"])
    axes[1, 0].plot(
        [r["compression_ratio"] for r in compression],
        [r["D_eff_z_m2_s"] for r in compression],
        marker="o", color=OI["blue"],
        label=r"$D_{\mathrm{eff},z}$",
    )
    ax2 = axes[1, 0].twinx()
    ax2.plot(
        [r["compression_ratio"] for r in compression],
        [r["sigma_eff_z_S_m"] for r in compression],
        marker="s", color=OI["vermillion"],
        label=r"$\sigma_{\mathrm{eff},z}$",
    )
    axes[1, 0].set_title("Calendering compression")
    axes[1, 0].set_xlabel("Compression ratio")
    axes[1, 0].set_ylabel(r"$D_{\mathrm{eff},z}$ [m² s⁻¹]")
    ax2.set_ylabel(r"$\sigma_{\mathrm{eff},z}$ [S m⁻¹]")
    axes[1, 0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    lines1, lab1 = axes[1, 0].get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    axes[1, 0].legend(lines1 + lines2, lab1 + lab2, fontsize=7)

    # --- Electrode thickness ---
    thickness = sorted(_param_rows("electrode_thickness"), key=lambda r: r["thickness_voxels"])
    axes[1, 1].plot(
        [r["thickness_voxels"] for r in thickness],
        [r["D_eff_anisotropy"] for r in thickness],
        marker="o", color=OI["purple"],
    )
    axes[1, 1].set_title("Electrode thickness")
    axes[1, 1].set_xlabel("Thickness [voxels]")
    axes[1, 1].set_ylabel(r"$D_\mathrm{eff}$ anisotropy (max/min)")

    # --- Architecture ---
    architecture = _param_rows("architecture")
    axes[1, 2].bar(
        ["Uniform", "Graded"],
        [r["D_eff_z_vs_bruggeman_ratio"] for r in architecture],
        color=[OI["blue"], OI["green"]],
    )
    axes[1, 2].set_title("Architecture")
    axes[1, 2].set_xlabel("Architecture")
    axes[1, 2].set_ylabel(r"$D_{\mathrm{eff},z}$ / Bruggeman")
    axes[1, 2].axhline(1.0, color=OI["black"], lw=1.0, ls="--")

    for ax in axes.ravel():
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Systematic finite-volume parametric design study", fontsize=13)
    savefig(fig, "fig_parametric_design_maps")


# ---------------------------------------------------------------------------
# 8. Battery-model coupling
# ---------------------------------------------------------------------------
def save_battery_model_coupling_figures():
    if not BATTERY_MODEL_RESULTS.exists():
        return
    data   = json.loads(BATTERY_MODEL_RESULTS.read_text(encoding="utf-8"))
    rows   = data["class_coupling"]
    order  = ["random_particle_packing", "calendered_compressed", "graded_porosity"]
    labels = {k: v.replace("\n", " ") for k, v in CLASS_LABELS.items()}

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    metrics = [
        ("terminal_voltage_V",        "Terminal voltage [V]",               "Voltage–rate response"),
        ("concentration_polarization", "Diffusion time / discharge time [-]", "Concentration polarisation"),
        ("heat_generation_W_m2",       r"Heat generation [W m⁻²]",           "Ohmic + kinetic heat"),
        ("voltage_loss_V",             "Voltage loss [V]",                   "Total voltage loss"),
    ]
    for ax, (metric, ylabel, title) in zip(axes.ravel(), metrics):
        for cls in order:
            for model, ls, marker in [("PUMA tensor z", "-", "o"), ("Bruggeman scalar", "--", "s")]:
                selected = sorted(
                    [r for r in rows if r["electrode_class"] == cls and r["model"] == model],
                    key=lambda r: r["c_rate"],
                )
                ax.plot(
                    [r["c_rate"] for r in selected],
                    [r[metric] for r in selected],
                    marker=marker, linestyle=ls,
                    color=CLASS_COLORS[cls],
                    label=f"{labels[cls]} – {'PUMA' if 'PUMA' in model else 'Bruggeman'}",
                    alpha=0.92,
                )
        ax.set_xlabel("C-rate")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Battery-model coupling: PUMA tensors vs Bruggeman corrections", fontsize=13)
    savefig(fig, "fig_battery_model_coupling")

    # Rate-capability indicator
    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    limiting = []
    for cls in order:
        selected = [r for r in rows if r["electrode_class"] == cls and r["model"] == "PUMA tensor z"]
        limiting.append(selected[0]["limiting_c_rate"])
    ax.bar(
        [CLASS_LABELS[c].replace("\n", " ") for c in order],
        limiting,
        color=[CLASS_COLORS[c] for c in order],
    )
    ax.set_ylabel("Transport-limited C-rate [-]")
    ax.set_title("Rate-capability indicator from PUMA-derived diffusivity")
    ax.grid(axis="y", alpha=0.25)
    savefig(fig, "fig_rate_capability_indicator")


# ---------------------------------------------------------------------------
# 9. Validation benchmarks
# ---------------------------------------------------------------------------
def save_validation_benchmark_figures():
    if not VALIDATION_RESULTS.exists():
        return
    data   = json.loads(VALIDATION_RESULTS.read_text(encoding="utf-8"))
    rows   = data["literature_envelope_validation"] + [data["published_geometry_benchmark"]["validation"]]
    labels = ["Random", "Calendered", "Graded", "NREL crop"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), constrained_layout=True)
    x = np.arange(len(rows))
    tau      = [row["tau_z"] for row in rows]
    tau_brug = [row["tau_bruggeman"] for row in rows]
    sigma    = [row["sigma_z_S_m"] for row in rows]

    axes[0].bar(x - 0.18, tau,      width=0.36, label=r"PUMA $\tau_z$",     color=OI["blue"])
    axes[0].bar(x + 0.18, tau_brug, width=0.36, label="Bruggeman $\\tau$",   color=OI["orange"])
    axes[0].axhspan(2.5, 30, color=OI["green"], alpha=0.12, label="Literature range")
    axes[0].set_xticks(x, labels, rotation=20)
    axes[0].set_ylabel(r"Tortuosity $\tau_z$ [-]")
    axes[0].set_title("Tortuosity benchmark")
    axes[0].legend(fontsize=7)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, sigma, color=OI["vermillion"])
    axes[1].axhspan(1e-2, 1e2, color=OI["green"], alpha=0.12)
    axes[1].set_yscale("log")
    axes[1].set_xticks(x, labels, rotation=20)
    axes[1].set_ylabel(r"$\sigma_{\mathrm{eff},z}$ [S m⁻¹]")
    axes[1].set_title("Electronic conductivity screening envelope")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Validation: Bruggeman, literature envelopes, and NREL benchmark", fontsize=12)
    savefig(fig, "fig_validation_benchmarks")

    # Calendering trend
    trend = data["calendering_trend_validation"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), constrained_layout=True)
    pairs = [
        ("Porosity",              [trend["random_porosity"],  trend["calendered_porosity"]]),
        (r"$\tau_z$",             [trend["random_tau_z"],     trend["calendered_tau_z"]]),
        (r"$\sigma_{\mathrm{eff},z}$ [S m⁻¹]",
                                  [trend["random_sigma_z"],   trend["calendered_sigma_z"]]),
    ]
    for ax, (title, values) in zip(axes, pairs):
        ax.bar(["Random", "Calendered"], values, color=[OI["blue"], OI["vermillion"]])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Calendering trend validation", fontsize=12)
    savefig(fig, "fig_calendering_validation")


# ---------------------------------------------------------------------------
# 10. Uncertainty / RVE analysis (3-class multi-seed)
# ---------------------------------------------------------------------------
def save_uncertainty_rve_figures():
    if not UNCERTAINTY_RESULTS.exists():
        return
    data   = json.loads(UNCERTAINTY_RESULTS.read_text(encoding="utf-8"))
    multi  = data["multi_seed_summary"]
    volume = data["volume_sensitivity_summary"]

    order  = ["random_particle_packing", "calendered_compressed", "graded_porosity"]
    labels = [CLASS_LABELS[c] for c in order]
    colors = [CLASS_COLORS[c] for c in order]
    x      = np.arange(len(order))
    by_cls = {row["electrode_class"]: row for row in multi}

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), constrained_layout=True)
    panels = [
        ("D_eff_z_m2_s",    r"$D_{\mathrm{eff},z}$ [m² s⁻¹]", "Effective diffusivity"),
        ("tortuosity_z",    r"$\tau_z$ [-]",                    "Tortuosity"),
        ("sigma_eff_z_S_m", r"$\sigma_{\mathrm{eff},z}$ [S m⁻¹]","Electronic conductivity"),
    ]
    for ax, (metric, ylabel, title) in zip(axes, panels):
        means  = [by_cls[c][f"{metric}_mean"] for c in order]
        errors = [by_cls[c][f"{metric}_ci95"] for c in order]
        ax.bar(x, means, yerr=errors, capsize=4, color=colors)
        ax.set_xticks(x, labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Multi-seed uncertainty: mean ± 95% CI (three electrode classes)", fontsize=12)
    savefig(fig, "fig_uncertainty_confidence_intervals")

    # RVE size sensitivity
    fig, ax = plt.subplots(figsize=(7.6, 4.4), constrained_layout=True)
    for cls in ["random_particle_packing", "graded_porosity"]:
        selected = sorted(
            [r for r in volume if r["electrode_class"] == cls],
            key=lambda r: r["size_z"],
        )
        ax.plot(
            [r["size_z"] for r in selected],
            [r["D_eff_z_m2_s_cv"] for r in selected],
            marker="o", label=cls.replace("_", " "),
            color=CLASS_COLORS[cls],
        )
    ax.axhline(0.25, color=OI["black"], ls="--", lw=1.0, label="RVE CV threshold = 0.25")
    ax.set_xlabel("Cubic volume edge length [voxels]")
    ax.set_ylabel(r"CV of $D_{\mathrm{eff},z}$")
    ax.set_title("Representative volume element sensitivity")
    ax.grid(alpha=0.25)
    ax.legend()
    savefig(fig, "fig_rve_size_sensitivity")


# ---------------------------------------------------------------------------
# 11. NREL multi-RVE statistical homogenisation
# ---------------------------------------------------------------------------
def save_nrel_multirve_figures():
    """Figures from nrel_homogenization_rve_study.csv and nrel_rve_convergence.json.

    nrel_homogenization_rve_study.csv has one row per sub-volume (20 rows) with
    columns: sub_volume_index, tortuosity_z, D_eff_z, porosity, ...
    nrel_homogenization_statistics.csv is the aggregate summary (long format) and
    is NOT used for per-RVE strip charts.
    """
    import csv

    if not NREL_RVE_CSV.exists():
        print("  [skip] NREL per-RVE CSV not found")
        return

    # Load per-RVE rows (one row per sub-volume)
    with NREL_RVE_CSV.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)

    if not rows:
        return

    def _f(row, key):
        v = row.get(key, "")
        return float(v) if v not in ("", "nan", "NaN") else math.nan

    tau_z  = [_f(r, "tortuosity_z") for r in rows]
    d_eff  = [_f(r, "D_eff_z") for r in rows]   # column is D_eff_z in rve_study.csv
    rve_ids = list(range(1, len(rows) + 1))

    tau_z_finite = [v for v in tau_z if math.isfinite(v)]
    d_eff_finite = [v for v in d_eff if math.isfinite(v)]

    # --- Strip-chart: τ_z per RVE ---
    fig, ax = plt.subplots(figsize=(9, 3.8), constrained_layout=True)
    ax.scatter(rve_ids, tau_z, color=OI["blue"], s=36, zorder=3, label="Per-RVE")
    if tau_z_finite:
        mean_tau = np.nanmean(tau_z)
        std_tau  = np.nanstd(tau_z)
        ax.axhline(mean_tau, color=OI["vermillion"], lw=1.5, label=f"Mean = {mean_tau:.2f}")
        ax.axhspan(mean_tau - std_tau, mean_tau + std_tau, alpha=0.18,
                   color=OI["vermillion"], label=f"±1 SD = {std_tau:.2f}")
    ax.set_xlabel("RVE index")
    ax.set_ylabel(r"$\tau_z$ [-]")
    ax.set_title("NREL NMC 1-UNCAL: through-thickness tortuosity across 20 RVEs")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    savefig(fig, "fig_nrel_tau_strip")

    # --- Strip-chart: D_eff,z per RVE ---
    fig, ax = plt.subplots(figsize=(9, 3.8), constrained_layout=True)
    ax.scatter(rve_ids, d_eff, color=OI["green"], s=36, zorder=3, label="Per-RVE")
    if d_eff_finite:
        mean_d = np.nanmean(d_eff)
        std_d  = np.nanstd(d_eff)
        ax.axhline(mean_d, color=OI["orange"], lw=1.5,
                   label=f"Mean = {mean_d:.2e} m² s⁻¹")
        ax.axhspan(mean_d - std_d, mean_d + std_d, alpha=0.18,
                   color=OI["orange"], label=f"±1 SD")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.set_xlabel("RVE index")
    ax.set_ylabel(r"$D_{\mathrm{eff},z}$ [m² s⁻¹]")
    ax.set_title(r"NREL NMC 1-UNCAL: effective diffusivity across 20 RVEs")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    savefig(fig, "fig_nrel_deff_strip")

    # --- RVE size convergence ---
    rve_conv_path = ROOT / "results" / "nrel_rve_convergence.json"
    if rve_conv_path.exists():
        rve_data = json.loads(rve_conv_path.read_text(encoding="utf-8"))
        # Structure: {sizes_voxels: [...], results: {"16": [{tau_z, D_eff_z, ...}, ...]}}
        sizes_raw = rve_data.get("sizes_voxels", [])
        results   = rve_data.get("results", {})
        sizes  = []
        cv_tau = []
        cv_deff = []
        for sz in sizes_raw:
            rows_for_sz = results.get(str(sz), [])
            tau_vals  = [float(r["tau_z"]) for r in rows_for_sz if math.isfinite(float(r["tau_z"]))]
            deff_vals = [float(r["D_eff_z"]) for r in rows_for_sz if math.isfinite(float(r["D_eff_z"]))]
            if len(tau_vals) >= 2 and len(deff_vals) >= 2:
                sizes.append(float(sz))
                cv_tau.append(float(np.std(tau_vals) / np.mean(tau_vals)))
                cv_deff.append(float(np.std(deff_vals) / np.mean(deff_vals)))

        if sizes:
            fig, ax = plt.subplots(figsize=(7.6, 4.4), constrained_layout=True)
            ax.plot(sizes, cv_tau,  marker="o", color=OI["blue"],
                    label=r"CV($\tau_z$)")
            ax.plot(sizes, cv_deff, marker="s", color=OI["vermillion"],
                    label=r"CV($D_{\mathrm{eff},z}$)")
            ax.axhline(0.25, color=OI["black"], ls="--", lw=1.0,
                       label="RVE threshold = 0.25")
            ax.set_xlabel("Cubic RVE edge length [voxels]")
            ax.set_ylabel("Coefficient of variation")
            ax.set_title("NREL RVE size convergence study")
            ax.grid(alpha=0.25)
            ax.legend()
            savefig(fig, "fig_nrel_rve_convergence")


# ---------------------------------------------------------------------------
# 12. Parametric multi-seed figures (5-seed, 22 cases)
# ---------------------------------------------------------------------------
def save_parametric_multiseed_figures():
    if not MULTISEED_RESULTS.exists():
        print("  [skip] parametric multi-seed results not found")
        return

    data         = json.loads(MULTISEED_RESULTS.read_text(encoding="utf-8"))
    case_summary = data["case_summary"]

    def by_study(name):
        return [r for r in case_summary if r["study"] == name]

    # --- Porosity sweep ---
    rows = by_study("porosity")
    if rows:
        x = [float(r["case"].split("_")[1]) for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        for ax, metric, ylabel in [
            (axes[0], "D_eff_z_m2_s",  r"$D_{\mathrm{eff},z}$ [m² s⁻¹]"),
            (axes[1], "tortuosity_z",   r"$\tau_z$"),
        ]:
            means = [r[f"{metric}_mean"] for r in rows]
            ci95  = [r[f"{metric}_ci95"] for r in rows]
            ax.errorbar(x, means, yerr=ci95, fmt="o-", capsize=5,
                        color=OI["blue"], linewidth=1.5,
                        label="PUMA mean ± 95% CI")
            ax.set_xlabel("Porosity target")
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
        fig.suptitle("Porosity sweep: effective properties with 95% CI (N=5 seeds)")
        savefig(fig, "fig_multiseed_porosity")

    # --- CBD loading sweep ---
    rows = by_study("cbd_loading")
    if rows:
        x = [float(r["case"].split("_")[1]) for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        for ax, metric, ylabel in [
            (axes[0], "D_eff_z_m2_s",    r"$D_{\mathrm{eff},z}$ [m² s⁻¹]"),
            (axes[1], "sigma_eff_z_S_m",  r"$\sigma_{\mathrm{eff},z}$ [S m⁻¹]"),
        ]:
            means = [r[f"{metric}_mean"] for r in rows]
            ci95  = [r[f"{metric}_ci95"] for r in rows]
            ax.errorbar(x, means, yerr=ci95, fmt="s-", capsize=5,
                        color=OI["vermillion"], linewidth=1.5,
                        label="PUMA mean ± 95% CI")
            ax.set_xlabel("CBD volume fraction target")
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
        fig.suptitle("CBD loading sweep: effective properties with 95% CI (N=5 seeds)")
        savefig(fig, "fig_multiseed_cbd")

    # --- Calendering sweep ---
    rows = by_study("calendering")
    if rows:
        x = [float(r["case"].split("_")[1]) for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        for ax, metric, ylabel in [
            (axes[0], "D_eff_z_m2_s",  r"$D_{\mathrm{eff},z}$ [m² s⁻¹]"),
            (axes[1], "tortuosity_z",   r"$\tau_z$"),
        ]:
            means = [r[f"{metric}_mean"] for r in rows]
            ci95  = [r[f"{metric}_ci95"] for r in rows]
            ax.errorbar(x, means, yerr=ci95, fmt="D-", capsize=5,
                        color=OI["green"], linewidth=1.5,
                        label="PUMA mean ± 95% CI")
            ax.set_xlabel("Compression ratio")
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
        fig.suptitle("Calendering sweep: effective properties with 95% CI (N=5 seeds)")
        savefig(fig, "fig_multiseed_calendering")

    # --- Architecture comparison ---
    rows = by_study("architecture")
    if rows:
        labels = [r["case"].replace("_", "\n") for r in rows]
        colors = [OI["blue"], OI["green"]]
        fig, axes = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)
        x_pos = np.arange(len(rows))
        for ax, metric, ylabel in [
            (axes[0], "D_eff_z_m2_s",  r"$D_{\mathrm{eff},z}$ [m² s⁻¹]"),
            (axes[1], "tortuosity_z",   r"$\tau_z$"),
        ]:
            means = [r[f"{metric}_mean"] for r in rows]
            ci95  = [r[f"{metric}_ci95"] for r in rows]
            ax.bar(x_pos, means, color=colors, alpha=0.85, width=0.5)
            ax.errorbar(x_pos, means, yerr=ci95, fmt="none",
                        color=OI["black"], capsize=8, linewidth=2)
            ax.set_xticks(x_pos, labels, fontsize=9)
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=0.25)
        fig.suptitle("Architecture comparison with 95% CI (N=5 seeds)")
        savefig(fig, "fig_multiseed_architecture")

    # --- CV heatmap ---
    metrics_plot  = ["D_eff_z_m2_s", "tortuosity_z", "kappa_eff_z_S_m",
                     "sigma_eff_z_S_m", "lambda_eff_z_W_m_K"]
    metric_labels = [r"$D_{\mathrm{eff},z}$", r"$\tau_z$",
                     r"$\kappa_{\mathrm{eff},z}$", r"$\sigma_{\mathrm{eff},z}$",
                     r"$\lambda_{\mathrm{eff},z}$"]
    case_labels = [f"{r['study']}/{r['case']}" for r in case_summary]
    cv_matrix   = np.array(
        [[min(r.get(f"{m}_cv", math.nan), 2.0) for m in metrics_plot]
         for r in case_summary],
        dtype=float,
    )
    cv_matrix = np.nan_to_num(cv_matrix, nan=2.0)

    fig, ax = plt.subplots(figsize=(7, max(4, len(case_summary) * 0.4)))
    im = ax.imshow(cv_matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=0.5)
    ax.set_xticks(range(len(metrics_plot)), metric_labels, fontsize=10)
    ax.set_yticks(range(len(case_labels)), case_labels, fontsize=7)
    plt.colorbar(im, ax=ax, label="CV = std / mean")
    ax.set_title("Seed-to-seed variability across 22 parametric cases")
    fig.tight_layout()
    savefig(fig, "fig_multiseed_cv_heatmap")


# ---------------------------------------------------------------------------
# 13. GPR surrogate: LOO cross-validation
# ---------------------------------------------------------------------------
def save_surrogate_figures():
    if not SURROGATE_RESULTS.exists():
        print("  [skip] surrogate results not found")
        return
    data = json.loads(SURROGATE_RESULTS.read_text(encoding="utf-8"))

    # --- Predicted vs true (GPR LOO) ---
    predictions = data.get("loo_predictions", data.get("predictions", []))
    targets     = ["D_eff_z_m2_s", "kappa_eff_z_S_m", "sigma_eff_z_S_m", "lambda_eff_z_W_m_K"]

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 7), constrained_layout=True)
    for ax, target in zip(axes.ravel(), targets):
        true = np.array([row[f"true_{target}"] for row in predictions], dtype=float)
        # Support both old ("pred_") and new ("gpr_loo_mean_") key formats
        pred_key = (f"gpr_loo_mean_{target}" if f"gpr_loo_mean_{target}" in predictions[0]
                    else f"pred_{target}")
        pred = np.array([row[pred_key] for row in predictions], dtype=float)

        # Uncertainty bars if available
        std_key = f"gpr_loo_std_{target}"
        if std_key in predictions[0]:
            std = np.array([row[std_key] for row in predictions], dtype=float)
            ax.errorbar(true, pred, yerr=1.96 * std, fmt="o",
                        color=OI["blue"], ecolor=OI["sky"],
                        elinewidth=1.0, capsize=3, ms=5, zorder=3)
        else:
            ax.scatter(true, pred, color=OI["blue"], s=42, zorder=3)

        lo = min(true.min(), pred.min())
        hi = max(true.max(), pred.max())
        ax.plot([lo, hi], [lo, hi], color=OI["black"], ls="--", lw=1)
        ax.set_xlabel(f"True {target}")
        ax.set_ylabel(f"GPR LOO predicted")
        ax.set_title(target.replace("_", " "), fontsize=9)
        ax.grid(alpha=0.25)
        if "D_eff" in target or "kappa" in target:
            ax.ticklabel_format(axis="both", style="sci", scilimits=(0, 0))

    fig.suptitle("GPR surrogate: LOO cross-validation (N=22 cases)", fontsize=12)
    savefig(fig, "fig_surrogate_predicted_vs_true")

    # --- LOO R² per target ---
    loo_scores = data.get("gpr", {}).get("loo_scores", [])
    if loo_scores:
        target_names = [s["target"] for s in loo_scores]
        r2_vals      = [s["r2"] for s in loo_scores]
        coverage     = [s["coverage_95"] for s in loo_scores]
        x            = np.arange(len(target_names))

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
        axes[0].barh(x, r2_vals, color=[OI["blue"] if v >= 0 else OI["vermillion"] for v in r2_vals])
        axes[0].axvline(0, color=OI["black"], lw=0.8)
        axes[0].set_yticks(x, target_names, fontsize=7)
        axes[0].set_xlabel("LOO R²")
        axes[0].set_title("GPR LOO R² per target")
        axes[0].grid(axis="x", alpha=0.25)

        axes[1].barh(x, coverage, color=OI["green"])
        axes[1].axvline(0.95, color=OI["vermillion"], lw=1.2, ls="--",
                        label="Nominal 95% level")
        axes[1].set_yticks(x, target_names, fontsize=7)
        axes[1].set_xlim(0, 1.05)
        axes[1].set_xlabel("Empirical 95% CI coverage")
        axes[1].set_title("GPR LOO coverage per target")
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="x", alpha=0.25)

        fig.suptitle("GPR surrogate LOO evaluation (analytic Rasmussen–Williams §5.4.2)", fontsize=12)
        savefig(fig, "fig_surrogate_loo_scores")

    # --- Speedup bar ---
    gpr_meta = data.get("gpr", {})
    speedup  = gpr_meta.get("speedup_vs_puma", None)
    gpr_secs = gpr_meta.get("inference_seconds_per_case", None)
    if speedup and gpr_secs:
        fv_secs = gpr_secs * speedup
        fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
        ax.bar(["PUMA finite volume", "GPR surrogate"],
               [fv_secs, gpr_secs],
               color=[OI["vermillion"], OI["green"]])
        ax.set_yscale("log")
        ax.set_ylabel("Seconds per case (log scale)")
        ax.set_title(f"GPR surrogate speedup: {speedup:.2e}×")
        ax.grid(axis="y", alpha=0.25)
        savefig(fig, "fig_surrogate_speedup")


# ---------------------------------------------------------------------------
# PyBaMM DFN Transport Validation
# ---------------------------------------------------------------------------
def save_pybamm_validation_figures() -> None:
    """Discharge voltage curves: Bruggeman vs PUMA transport (DFN, Ecker2015)."""
    if not PYBAMM_RESULTS.exists():
        print("[skip] pybamm_validation_results.json not found")
        return

    data = json.loads(PYBAMM_RESULTS.read_text(encoding="utf-8"))
    scenarios = data.get("scenarios", [])
    if not scenarios:
        return

    # Colour and style maps (Bruggeman = dashed black; PUMA classes = colours)
    style_map = {
        "Bruggeman_default":    {"color": OI["black"],     "ls": "--",  "lw": 1.8, "label": "Bruggeman (τ≈1.94)"},
        "random_particle_packing": {"color": OI["blue"],      "ls": "-",   "lw": 1.6, "label": "Random packing (τ=11.2)"},
        "calendered_compressed":   {"color": OI["vermillion"],"ls": "-",   "lw": 1.6, "label": "Calendered (τ=18.2)"},
        "graded_porosity":         {"color": OI["green"],     "ls": "-",   "lw": 1.6, "label": "Graded porosity (τ=3.2)"},
    }

    c_rate_keys = [("C0p5rate", "0.5 C"), ("C1p0rate", "1 C")]

    # ── Figure 1: side-by-side voltage vs SoD at 0.5C and 1C ──
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)

    for ax, (c_key, c_label) in zip(axes, c_rate_keys):
        for s in scenarios:
            ec = s["electrode_class"]
            style = style_map.get(ec, {"color": OI["purple"], "ls": "-", "lw": 1.4, "label": ec})
            if c_key not in s:
                continue
            sod = np.array(s[c_key]["sod"])
            V   = np.array(s[c_key]["voltage_V"])
            ax.plot(sod * 100, V, **style)

        ax.set_xlabel("State of discharge (%)")
        ax.set_ylabel("Terminal voltage (V)")
        ax.set_title(f"DFN discharge — {c_label}")
        ax.set_xlim(0, 100)
        ax.set_ylim(2.4, 4.3)
        ax.axhline(2.5, color=OI["orange"], lw=0.8, ls=":", label="Cutoff 2.5 V")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(alpha=0.25)

    fig.suptitle(
        "PyBaMM DFN — PUMA vs Bruggeman transport (Ecker2015, LCO/graphite)",
        fontsize=11,
    )
    savefig(fig, "fig_pybamm_voltage_curves")

    # ── Figure 2: voltage depression bar chart at 90% SoD ──
    fig2, axes2 = plt.subplots(1, 2, figsize=(9, 4.5), constrained_layout=True)

    puma_classes = [
        s for s in scenarios if s["electrode_class"] != "Bruggeman_default"
    ]
    brugge = next(
        (s for s in scenarios if s["electrode_class"] == "Bruggeman_default"), None
    )

    for ax2, (c_key, c_label) in zip(axes2, c_rate_keys):
        if brugge is None or c_key not in brugge:
            continue
        v_ref = brugge[c_key]["v_at_sod"]["0.9"]

        classes = [s["electrode_class"] for s in puma_classes if c_key in s]
        delta_mv = [
            (s[c_key]["v_at_sod"]["0.9"] - v_ref) * 1000
            for s in puma_classes if c_key in s
        ]
        colors = [
            style_map.get(ec, {}).get("color", OI["purple"]) for ec in classes
        ]
        x_labels = [
            style_map.get(ec, {}).get("label", ec).split("(")[0].strip()
            for ec in classes
        ]

        bars = ax2.barh(x_labels, delta_mv, color=colors, edgecolor="white", height=0.5)
        ax2.axvline(0, color=OI["black"], lw=0.8)
        ax2.set_xlabel("ΔV vs Bruggeman at 90% SoD (mV)")
        ax2.set_title(f"{c_label} — voltage depression (PUMA vs Bruggeman)")
        ax2.grid(axis="x", alpha=0.25)

        for bar, dv in zip(bars, delta_mv):
            ax2.text(
                dv - 0.5 if dv < 0 else dv + 0.5,
                bar.get_y() + bar.get_height() / 2,
                f"{dv:.1f} mV",
                va="center",
                ha="right" if dv < 0 else "left",
                fontsize=9,
            )

    fig2.suptitle(
        "PUMA vs Bruggeman voltage depression at 90% SoD (DFN, Ecker2015)",
        fontsize=11,
    )
    savefig(fig2, "fig_pybamm_voltage_depression")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    print(f"Saving figures to {FIGURES} (PDF + PNG @ {DPI} DPI)")

    if RESULTS.exists():
        results = json.loads(RESULTS.read_text(encoding="utf-8"))
        print("Transport figure …")
        save_transport_figure(results)
        print("Connectivity/thermal figure …")
        save_thermal_connectivity_figure(results)
    else:
        print("[skip] battery_homogenization_results.json not found")

    print("Pipeline figure …")
    save_pipeline_figure()

    if CLASS_RESULTS.exists():
        print("Electrode-class slices …")
        save_electrode_class_slices()
        print("Class comparison …")
        save_class_comparison_figure()
        print("Anisotropic heatmaps …")
        save_anisotropic_tensor_heatmaps()
    else:
        print("[skip] CLASS_RESULTS not found")

    if PARAMETRIC_RESULTS.exists():
        print("Parametric design maps …")
        save_parametric_design_maps()
    else:
        print("[skip] PARAMETRIC_RESULTS not found")

    print("Battery-model coupling …")
    save_battery_model_coupling_figures()

    print("Validation benchmarks …")
    save_validation_benchmark_figures()

    print("Uncertainty/RVE figures …")
    save_uncertainty_rve_figures()

    print("NREL multi-RVE figures …")
    save_nrel_multirve_figures()

    print("Parametric multi-seed figures …")
    save_parametric_multiseed_figures()

    print("Surrogate figures …")
    save_surrogate_figures()

    print("PyBaMM validation figures …")
    save_pybamm_validation_figures()

    print("Done.")


if __name__ == "__main__":
    main()
