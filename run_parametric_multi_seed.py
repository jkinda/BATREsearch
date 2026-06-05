"""
Parametric multi-seed uncertainty study for publication-quality design maps.

Runs every case from the 18-case parametric sweep (make_cases) with
N_SEEDS different random seeds so that each design-map data point is
reported as mean ± std with a 95% confidence interval.

Outputs (all written to results/):
  parametric_multi_seed_raw.csv          one row per (case, seed)
  parametric_multi_seed_summary.csv      mean, std, 95% CI per case
  parametric_multi_seed_results.json     full structured data
  parametric_multi_seed_report.md        Markdown summary table
  parametric_multiseed_porosity.png      Figure: D_eff,z and tau_z vs porosity
  parametric_multiseed_cbd.png           Figure: D_eff,z and sigma_eff,z vs CBD
  parametric_multiseed_calendering.png   Figure: D_eff,z and tau_z vs compression
  parametric_multiseed_architecture.png  Figure: architecture comparison bars
  parametric_multiseed_cv_heatmap.png    Figure: CV heatmap across all cases
"""

import csv
import json
import math
from pathlib import Path

import numpy as np

from electrode_microstructures import phase_fractions
from run_parametric_battery_design_study import build_volume, make_cases
from run_realistic_electrode_study import load_battery_namespace
from run_uncertainty_rve_analysis import METRICS, confidence_summary, write_csv


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

# Five statistically independent seeds per parametric case.
# Offsets are spaced widely to avoid overlap with the base seed range (101-120)
# and with the RVE analysis seeds (31-35, 41-43).
N_SEEDS = 5
SEED_OFFSETS = [0, 300, 600, 900, 1200]


# ---------------------------------------------------------------------------
# Row builders (mirror the interface of run_uncertainty_rve_analysis)
# ---------------------------------------------------------------------------

# A direction with connected_pore_fraction below this threshold is treated as
# disconnected; the corresponding D_eff and tortuosity are physically meaningless
# (PUMA produces a near-zero D_eff / astronomical tau) and must be NaN-masked.
CONN_THRESHOLD = 0.05


def _anisotropy(d_eff: dict, conn: dict) -> float:
    """max/min D_eff ratio, excluding directions with near-zero connectivity."""
    finite = [
        float(v)
        for k, v in d_eff.items()
        if math.isfinite(float(v))
        and float(v) > 0
        and float(conn.get(k, 1.0)) >= CONN_THRESHOLD
    ]
    return max(finite) / min(finite) if len(finite) >= 2 else math.nan


def _result_row(case: dict, seed_offset: int, results: dict, volume: np.ndarray) -> dict:
    fracs = phase_fractions(volume)
    conn = results["connected_pore_fraction_by_direction"]
    conn_z = conn.get("z", 1.0)
    # If the z-pore path is disconnected, D_eff_z and tortuosity_z are meaningless.
    d_eff_z = results["D_eff"]["z"] if conn_z >= CONN_THRESHOLD else math.nan
    tau_z   = results["tortuosity"]["z"] if conn_z >= CONN_THRESHOLD else math.nan
    return {
        "study": case["study"],
        "case": case["case"],
        "architecture": case["architecture"],
        "seed_offset": seed_offset,
        "seed": case["seed"] + seed_offset,
        "porosity_target": case["porosity_target"],
        "pore_fraction_actual": fracs["pore"],
        "active_fraction_actual": fracs["active"],
        "cbd_fraction_actual": fracs["cbd"],
        "D_eff_z_m2_s": d_eff_z,
        "kappa_eff_z_S_m": results["kappa_eff"]["z"],
        "sigma_eff_z_S_m": results["sigma_eff"]["z"],
        "lambda_eff_z_W_m_K": results["lambda_eff"]["z"],
        "tortuosity_z": tau_z,
        "D_eff_anisotropy": _anisotropy(results["D_eff"], conn),
        "connectivity_z": conn_z,
        "status": "ok",
        "error": "",
    }


def _failure_row(case: dict, seed_offset: int, volume: np.ndarray, error: Exception) -> dict:
    fracs = phase_fractions(volume)
    row = {
        "study": case["study"],
        "case": case["case"],
        "architecture": case["architecture"],
        "seed_offset": seed_offset,
        "seed": case["seed"] + seed_offset,
        "porosity_target": case["porosity_target"],
        "pore_fraction_actual": fracs["pore"],
        "active_fraction_actual": fracs["active"],
        "cbd_fraction_actual": fracs["cbd"],
        "connectivity_z": math.nan,
        "status": "failed",
        "error": str(error),
    }
    for metric in METRICS:
        row[metric] = math.nan
    return row


# ---------------------------------------------------------------------------
# Figure generation
# ---------------------------------------------------------------------------

def _make_figures(case_summary: list[dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available -- skipping figures")
        return

    def by_study(name):
        return [r for r in case_summary if r["study"] == name]

    # --- Porosity sweep ---
    rows = by_study("porosity")
    if rows:
        x = [float(r["case"].split("_")[1]) for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, metric, ylabel in [
            (axes[0], "D_eff_z_m2_s", r"$D_{\mathrm{eff},z}$ [m$^2$/s]"),
            (axes[1], "tortuosity_z", r"$\tau_z$"),
        ]:
            means = [r[f"{metric}_mean"] for r in rows]
            ci95 = [r[f"{metric}_ci95"] for r in rows]
            ax.errorbar(x, means, yerr=ci95, fmt="o-", capsize=5,
                        color="steelblue", linewidth=1.5, label="PUMA mean ± 95% CI")
            ax.set_xlabel("Porosity target")
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=8)
        fig.suptitle("Porosity sweep: effective properties with 95% CI")
        fig.tight_layout()
        path = RESULTS_DIR / "parametric_multiseed_porosity.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")

    # --- CBD loading sweep ---
    rows = by_study("cbd_loading")
    if rows:
        x = [float(r["case"].split("_")[1]) for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, metric, ylabel in [
            (axes[0], "D_eff_z_m2_s", r"$D_{\mathrm{eff},z}$ [m$^2$/s]"),
            (axes[1], "sigma_eff_z_S_m", r"$\sigma_{\mathrm{eff},z}$ [S/m]"),
        ]:
            means = [r[f"{metric}_mean"] for r in rows]
            ci95 = [r[f"{metric}_ci95"] for r in rows]
            ax.errorbar(x, means, yerr=ci95, fmt="s-", capsize=5,
                        color="darkorange", linewidth=1.5, label="PUMA mean ± 95% CI")
            ax.set_xlabel("CBD volume fraction target")
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=8)
        fig.suptitle("CBD loading sweep: effective properties with 95% CI")
        fig.tight_layout()
        path = RESULTS_DIR / "parametric_multiseed_cbd.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")

    # --- Calendering sweep ---
    rows = by_study("calendering")
    if rows:
        x = [float(r["case"].split("_")[1]) for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, metric, ylabel in [
            (axes[0], "D_eff_z_m2_s", r"$D_{\mathrm{eff},z}$ [m$^2$/s]"),
            (axes[1], "tortuosity_z", r"$\tau_z$"),
        ]:
            means = [r[f"{metric}_mean"] for r in rows]
            ci95 = [r[f"{metric}_ci95"] for r in rows]
            ax.errorbar(x, means, yerr=ci95, fmt="D-", capsize=5,
                        color="firebrick", linewidth=1.5, label="PUMA mean ± 95% CI")
            ax.set_xlabel("Compression ratio")
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=8)
        fig.suptitle("Calendering sweep: effective properties with 95% CI")
        fig.tight_layout()
        path = RESULTS_DIR / "parametric_multiseed_calendering.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")

    # --- Architecture comparison ---
    rows = by_study("architecture")
    if rows:
        labels = [r["case"].replace("_", "\n") for r in rows]
        colors = ["steelblue", "coral"]
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        x_pos = np.arange(len(rows))
        for ax, metric, ylabel in [
            (axes[0], "D_eff_z_m2_s", r"$D_{\mathrm{eff},z}$ [m$^2$/s]"),
            (axes[1], "tortuosity_z", r"$\tau_z$"),
        ]:
            means = [r[f"{metric}_mean"] for r in rows]
            ci95 = [r[f"{metric}_ci95"] for r in rows]
            ax.bar(x_pos, means, color=colors, alpha=0.8, width=0.5)
            ax.errorbar(x_pos, means, yerr=ci95, fmt="none",
                        color="black", capsize=8, linewidth=2)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(labels, fontsize=9)
            ax.set_ylabel(ylabel)
        fig.suptitle("Architecture comparison with 95% CI")
        fig.tight_layout()
        path = RESULTS_DIR / "parametric_multiseed_architecture.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")

    # --- CV heatmap across all cases and metrics ---
    metrics_plot = ["D_eff_z_m2_s", "tortuosity_z", "kappa_eff_z_S_m",
                    "sigma_eff_z_S_m", "lambda_eff_z_W_m_K"]
    metric_labels = [r"$D_{\mathrm{eff},z}$", r"$\tau_z$",
                     r"$\kappa_{\mathrm{eff},z}$", r"$\sigma_{\mathrm{eff},z}$",
                     r"$\lambda_{\mathrm{eff},z}$"]
    case_labels = [f"{r['study']} / {r['case']}" for r in case_summary]
    cv_matrix = np.array(
        [[min(r.get(f"{m}_cv", math.nan), 2.0) for m in metrics_plot]
         for r in case_summary],
        dtype=float,
    )
    cv_matrix = np.nan_to_num(cv_matrix, nan=2.0)

    fig, ax = plt.subplots(figsize=(7, max(4, len(case_summary) * 0.4)))
    im = ax.imshow(cv_matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=0.5)
    ax.set_xticks(range(len(metrics_plot)))
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_yticks(range(len(case_labels)))
    ax.set_yticklabels(case_labels, fontsize=7)
    plt.colorbar(im, ax=ax, label="Coefficient of variation (CV = std/mean)")
    ax.set_title("Seed-to-seed variability across all parametric cases")
    fig.tight_layout()
    path = RESULTS_DIR / "parametric_multiseed_cv_heatmap.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    namespace = load_battery_namespace()
    compute = namespace["compute_battery_microstructure_metrics_puma"]

    raw_rows: list[dict] = []
    cases = make_cases()

    for case in cases:
        print(f"\n[{case['study']}] {case['case']}")
        for offset in SEED_OFFSETS:
            seeded_case = dict(case)
            seeded_case["seed"] = case["seed"] + offset
            print(f"  seed={seeded_case['seed']}", end=" ", flush=True)
            volume = build_volume(seeded_case)
            try:
                results, _ = compute(volume, quiet=True)
                row = _result_row(case, offset, results, volume)
                print("ok")
            except Exception as exc:
                row = _failure_row(case, offset, volume, exc)
                print(f"FAILED ({exc})")
            raw_rows.append(row)

    # Summaries grouped by (study, case, architecture) and by study only
    case_summary = confidence_summary(raw_rows, ["study", "case", "architecture"])
    study_summary = confidence_summary(raw_rows, ["study"])

    write_csv(raw_rows, RESULTS_DIR / "parametric_multi_seed_raw.csv")
    write_csv(case_summary, RESULTS_DIR / "parametric_multi_seed_summary.csv")

    output = {
        "n_cases": len(cases),
        "n_seeds": N_SEEDS,
        "seed_offsets": SEED_OFFSETS,
        "metrics": METRICS,
        "raw": raw_rows,
        "case_summary": case_summary,
        "study_summary": study_summary,
    }
    (RESULTS_DIR / "parametric_multi_seed_results.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )

    # Markdown report
    report = ["# Parametric multi-seed uncertainty analysis", ""]
    n_ok = sum(r["status"] == "ok" for r in raw_rows)
    report.append(
        f"Cases: {len(cases)} | Seeds per case: {N_SEEDS} | "
        f"Total runs: {len(raw_rows)} | Successful: {n_ok}"
    )
    report.append("")
    report.append(
        "## Per-case 95% confidence intervals\n\n"
        "| Study | Case | n_ok | D_eff,z mean | D_eff,z 95% CI | "
        "tau_z mean | tau_z 95% CI | sigma_z mean | sigma_z 95% CI |"
    )
    report.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in case_summary:
        report.append(
            f"| {row['study']} | {row['case']} | {row['n_ok']}/{row['n']} "
            f"| {row['D_eff_z_m2_s_mean']:.3e} | ±{row['D_eff_z_m2_s_ci95']:.3e} "
            f"| {row['tortuosity_z_mean']:.3f} | ±{row['tortuosity_z_ci95']:.3f} "
            f"| {row['sigma_eff_z_S_m_mean']:.3f} | ±{row['sigma_eff_z_S_m_ci95']:.3f} |"
        )
    (RESULTS_DIR / "parametric_multi_seed_report.md").write_text(
        "\n".join(report), encoding="utf-8"
    )

    _make_figures(case_summary)

    print(json.dumps({"n_total": len(raw_rows), "n_ok": n_ok,
                      "n_cases": len(cases), "n_seeds": N_SEEDS}, indent=2))


if __name__ == "__main__":
    main()
