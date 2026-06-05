import csv
import json
import math
from pathlib import Path

import numpy as np

from electrode_microstructures import (
    generate_calendered_electrode,
    generate_graded_porosity_electrode,
    generate_random_particle_electrode,
    phase_fractions,
)
from run_realistic_electrode_study import load_battery_namespace


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

METRICS = [
    "D_eff_z_m2_s",
    "kappa_eff_z_S_m",
    "sigma_eff_z_S_m",
    "lambda_eff_z_W_m_K",
    "tortuosity_z",
    "D_eff_anisotropy",
]


def anisotropy(values):
    finite = [float(value) for value in values.values() if math.isfinite(float(value)) and float(value) > 0]
    return max(finite) / min(finite) if finite else math.inf


def build_volume(electrode_class, size, seed):
    if electrode_class == "random_particle_packing":
        return generate_random_particle_electrode(size=size, seed=seed)
    if electrode_class == "calendered_compressed":
        base = generate_random_particle_electrode(size=size, seed=seed)
        return generate_calendered_electrode(base, compression_ratio=0.25, seed=seed + 1000)
    if electrode_class == "graded_porosity":
        return generate_graded_porosity_electrode(size=size, seed=seed)
    raise ValueError(f"Unknown electrode class: {electrode_class}")


def summarize_result(electrode_class, size, seed, results, volume, study):
    fractions = phase_fractions(volume)
    return {
        "study": study,
        "electrode_class": electrode_class,
        "seed": seed,
        "size_x": size[0],
        "size_y": size[1],
        "size_z": size[2],
        "n_voxels": size[0] * size[1] * size[2],
        "pore_fraction": fractions["pore"],
        "active_fraction": fractions["active"],
        "cbd_fraction": fractions["cbd"],
        "D_eff_z_m2_s": results["D_eff"]["z"],
        "kappa_eff_z_S_m": results["kappa_eff"]["z"],
        "sigma_eff_z_S_m": results["sigma_eff"]["z"],
        "lambda_eff_z_W_m_K": results["lambda_eff"]["z"],
        "tortuosity_z": results["tortuosity"]["z"],
        "connectivity_z": results["connected_pore_fraction_by_direction"]["z"],
        "D_eff_anisotropy": anisotropy(results["D_eff"]),
        "sigma_eff_anisotropy": anisotropy(results["sigma_eff"]),
        "lambda_eff_anisotropy": anisotropy(results["lambda_eff"]),
        "status": "ok",
        "error": "",
    }


def summarize_failure(electrode_class, size, seed, volume, study, error):
    fractions = phase_fractions(volume)
    row = {
        "study": study,
        "electrode_class": electrode_class,
        "seed": seed,
        "size_x": size[0],
        "size_y": size[1],
        "size_z": size[2],
        "n_voxels": size[0] * size[1] * size[2],
        "pore_fraction": fractions["pore"],
        "active_fraction": fractions["active"],
        "cbd_fraction": fractions["cbd"],
        "status": "failed",
        "error": str(error),
    }
    for metric in METRICS + ["connectivity_z", "sigma_eff_anisotropy", "lambda_eff_anisotropy"]:
        row[metric] = math.nan
    return row


def confidence_summary(rows, group_keys):
    groups = {}
    for row in rows:
        key = tuple(row[item] for item in group_keys)
        groups.setdefault(key, []).append(row)

    summaries = []
    for key, group in groups.items():
        out = {name: value for name, value in zip(group_keys, key)}
        out["n"] = len(group)
        out["n_ok"] = sum(row.get("status") == "ok" for row in group)
        for metric in METRICS:
            values = np.array(
                [float(row[metric]) for row in group if row.get("status") == "ok"],
                dtype=float,
            )
            values = values[np.isfinite(values)]
            if len(values) == 0:
                mean = std = ci95 = cv = math.inf
            else:
                mean = float(np.mean(values))
                std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                ci95 = float(1.96 * std / math.sqrt(len(values))) if len(values) > 1 else 0.0
                cv = float(std / abs(mean)) if mean != 0 else math.inf
            out[f"{metric}_mean"] = mean
            out[f"{metric}_std"] = std
            out[f"{metric}_ci95"] = ci95
            out[f"{metric}_cv"] = cv
        summaries.append(out)
    return summaries


def rve_threshold(size_summaries, metric="D_eff_z_m2_s", cv_threshold=0.25):
    thresholds = {}
    for electrode_class in sorted({row["electrode_class"] for row in size_summaries}):
        candidates = [
            row
            for row in size_summaries
            if row["electrode_class"] == electrode_class and row[f"{metric}_cv"] <= cv_threshold
        ]
        candidates = sorted(candidates, key=lambda row: row["n_voxels"])
        thresholds[electrode_class] = candidates[0]["size_z"] if candidates else None
    return thresholds


def write_csv(rows, path):
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    namespace = load_battery_namespace()
    compute = namespace["compute_battery_microstructure_metrics_puma"]

    rows = []
    seed_values = [31, 32, 33, 34, 35]
    for electrode_class in ["random_particle_packing", "calendered_compressed", "graded_porosity"]:
        for seed in seed_values:
            size = (18, 18, 18)
            print(f"Uncertainty run: {electrode_class}, seed={seed}, size={size}")
            volume = build_volume(electrode_class, size, seed)
            try:
                results, _fields = compute(volume, quiet=True)
                rows.append(summarize_result(electrode_class, size, seed, results, volume, "multi_seed"))
            except Exception as error:
                rows.append(summarize_failure(electrode_class, size, seed, volume, "multi_seed", error))

    for electrode_class in ["random_particle_packing", "graded_porosity"]:
        for size_z in [12, 18, 24, 30]:
            for seed in [41, 42, 43]:
                size = (size_z, size_z, size_z)
                print(f"RVE run: {electrode_class}, seed={seed}, size={size}")
                volume = build_volume(electrode_class, size, seed)
                try:
                    results, _fields = compute(volume, quiet=True)
                    rows.append(summarize_result(electrode_class, size, seed, results, volume, "volume_sensitivity"))
                except Exception as error:
                    rows.append(summarize_failure(electrode_class, size, seed, volume, "volume_sensitivity", error))

    multi_seed = [row for row in rows if row["study"] == "multi_seed"]
    volume_rows = [row for row in rows if row["study"] == "volume_sensitivity"]
    multi_seed_summary = confidence_summary(multi_seed, ["electrode_class"])
    volume_summary = confidence_summary(volume_rows, ["electrode_class", "size_z", "n_voxels"])
    thresholds = rve_threshold(volume_summary, metric="D_eff_z_m2_s", cv_threshold=0.25)

    write_csv(rows, RESULTS_DIR / "uncertainty_rve_raw.csv")
    write_csv(multi_seed_summary, RESULTS_DIR / "uncertainty_multi_seed_summary.csv")
    write_csv(volume_summary, RESULTS_DIR / "rve_volume_sensitivity_summary.csv")
    (RESULTS_DIR / "uncertainty_rve_analysis.json").write_text(
        json.dumps(
            {
                "raw": rows,
                "multi_seed_summary": multi_seed_summary,
                "volume_sensitivity_summary": volume_summary,
                "rve_threshold_cv_0p25_by_D_eff_z": thresholds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    report = ["# Uncertainty and RVE analysis", ""]
    report.append("## Multi-seed 95% confidence intervals")
    report.append("")
    report.append("| Class | n ok / n | D_eff,z mean | D_eff,z 95% CI | tau_z mean | tau_z 95% CI | sigma_z mean | sigma_z 95% CI |")
    report.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in multi_seed_summary:
        report.append(
            f"| {row['electrode_class']} | {row['n_ok']}/{row['n']} | {row['D_eff_z_m2_s_mean']:.3e} | {row['D_eff_z_m2_s_ci95']:.3e} | "
            f"{row['tortuosity_z_mean']:.3f} | {row['tortuosity_z_ci95']:.3f} | "
            f"{row['sigma_eff_z_S_m_mean']:.3f} | {row['sigma_eff_z_S_m_ci95']:.3f} |"
        )
    report.append("")
    report.append("## RVE threshold")
    report.append("")
    report.append("RVE threshold is the smallest tested cubic edge length whose D_eff,z coefficient of variation is <= 0.25.")
    report.append("")
    report.append("| Class | RVE threshold [voxels] |")
    report.append("|---|---:|")
    for electrode_class, threshold in thresholds.items():
        report.append(f"| {electrode_class} | {threshold if threshold is not None else 'not reached'} |")
    (RESULTS_DIR / "uncertainty_rve_report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"rve_threshold_cv_0p25_by_D_eff_z": thresholds}, indent=2))


if __name__ == "__main__":
    main()
