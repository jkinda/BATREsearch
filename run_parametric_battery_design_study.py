import csv
import json
import math
from pathlib import Path

from electrode_microstructures import (
    generate_calendered_electrode,
    generate_graded_porosity_electrode,
    generate_random_particle_electrode,
    phase_fractions,
)
from run_realistic_electrode_study import load_battery_namespace


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def bruggeman(epsilon, bulk_property=2.6e-10, exponent=1.5):
    return bulk_property * epsilon**exponent


def anisotropy(values):
    finite = [float(v) for v in values.values() if math.isfinite(float(v)) and float(v) > 0]
    return max(finite) / min(finite) if finite else None


def summarize(case, volume, results):
    fractions = phase_fractions(volume)
    d_brug = bruggeman(results["porosity"])
    k_brug = bruggeman(results["porosity"], bulk_property=1.0)
    row = {
        **case,
        "pore_fraction_actual": fractions["pore"],
        "active_fraction_actual": fractions["active"],
        "cbd_fraction_actual": fractions["cbd"],
        "connected_pore_fraction_z": results["connected_pore_fraction_by_direction"]["z"],
        "tortuosity_z": results["tortuosity"]["z"],
        "D_eff_z_m2_s": results["D_eff"]["z"],
        "D_eff_z_bruggeman_m2_s": d_brug,
        "D_eff_z_vs_bruggeman_ratio": results["D_eff"]["z"] / d_brug if d_brug else None,
        "kappa_eff_z_S_m": results["kappa_eff"]["z"],
        "kappa_eff_z_bruggeman_S_m": k_brug,
        "kappa_eff_z_vs_bruggeman_ratio": results["kappa_eff"]["z"] / k_brug if k_brug else None,
        "sigma_eff_z_S_m": results["sigma_eff"]["z"],
        "lambda_eff_z_W_m_K": results["lambda_eff"]["z"],
        "D_eff_anisotropy": anisotropy(results["D_eff"]),
        "sigma_eff_anisotropy": anisotropy(results["sigma_eff"]),
        "lambda_eff_anisotropy": anisotropy(results["lambda_eff"]),
    }
    for direction in ("x", "y", "z"):
        row[f"connectivity_{direction}"] = results["connected_pore_fraction_by_direction"][direction]
        row[f"tortuosity_{direction}"] = results["tortuosity"][direction]
        row[f"D_eff_{direction}_m2_s"] = results["D_eff"][direction]
        row[f"kappa_eff_{direction}_S_m"] = results["kappa_eff"][direction]
        row[f"sigma_eff_{direction}_S_m"] = results["sigma_eff"][direction]
        row[f"lambda_eff_{direction}_W_m_K"] = results["lambda_eff"][direction]
    return row


def make_cases():
    cases = []
    base_size = (18, 18, 18)
    seed = 101

    for porosity in [0.20, 0.30, 0.40, 0.50]:
        cases.append(
            {
                "study": "porosity",
                "case": f"porosity_{porosity:.2f}",
                "architecture": "uniform_random_packing",
                "porosity_target": porosity,
                "active_fraction_target": 1.0 - porosity - 0.12,
                "cbd_fraction_target": 0.12,
                "particle_size_distribution": "baseline",
                "compression_ratio": 0.0,
                "thickness_voxels": base_size[2],
                "seed": seed,
            }
        )
        seed += 1

    for cbd_fraction in [0.06, 0.12, 0.18, 0.24]:
        porosity = 0.34
        cases.append(
            {
                "study": "cbd_loading",
                "case": f"cbd_{cbd_fraction:.2f}",
                "architecture": "uniform_random_packing",
                "porosity_target": porosity,
                "active_fraction_target": 1.0 - porosity - cbd_fraction,
                "cbd_fraction_target": cbd_fraction,
                "particle_size_distribution": "baseline",
                "compression_ratio": 0.0,
                "thickness_voxels": base_size[2],
                "seed": seed,
            }
        )
        seed += 1

    particle_distributions = [
        ("fine", (1.6, 3.4), 95),
        ("baseline", (2.2, 5.2), 55),
        ("coarse", (3.8, 7.0), 28),
        ("bimodal", (1.6, 6.8), 70),
    ]
    for label, radius_range, particle_count in particle_distributions:
        cases.append(
            {
                "study": "particle_size_distribution",
                "case": f"psd_{label}",
                "architecture": "uniform_random_packing",
                "porosity_target": 0.34,
                "active_fraction_target": 0.54,
                "cbd_fraction_target": 0.12,
                "particle_size_distribution": label,
                "radius_min": radius_range[0],
                "radius_max": radius_range[1],
                "particle_count": particle_count,
                "compression_ratio": 0.0,
                "thickness_voxels": base_size[2],
                "seed": seed,
            }
        )
        seed += 1

    for compression in [0.0, 0.15, 0.30, 0.45]:
        cases.append(
            {
                "study": "calendering",
                "case": f"compression_{compression:.2f}",
                "architecture": "calendered" if compression else "uniform_random_packing",
                "porosity_target": 0.34,
                "active_fraction_target": 0.54,
                "cbd_fraction_target": 0.12,
                "particle_size_distribution": "baseline",
                "compression_ratio": compression,
                "thickness_voxels": base_size[2],
                "seed": seed,
            }
        )
        seed += 1

    for thickness in [12, 18, 24, 30]:
        cases.append(
            {
                "study": "electrode_thickness",
                "case": f"thickness_{thickness}",
                "architecture": "uniform_random_packing",
                "porosity_target": 0.34,
                "active_fraction_target": 0.54,
                "cbd_fraction_target": 0.12,
                "particle_size_distribution": "baseline",
                "compression_ratio": 0.0,
                "thickness_voxels": thickness,
                "seed": seed,
            }
        )
        seed += 1

    for architecture in ["uniform_random_packing", "graded_porosity"]:
        cases.append(
            {
                "study": "architecture",
                "case": architecture,
                "architecture": architecture,
                "porosity_target": 0.34,
                "active_fraction_target": 0.54,
                "cbd_fraction_target": 0.12,
                "particle_size_distribution": "baseline",
                "compression_ratio": 0.0,
                "thickness_voxels": base_size[2],
                "seed": seed,
            }
        )
        seed += 1

    return cases


def build_volume(case):
    size = (18, 18, int(case["thickness_voxels"]))
    if case["architecture"] == "graded_porosity":
        return generate_graded_porosity_electrode(
            size=size,
            porosity_inlet=0.48,
            porosity_outlet=0.22,
            cbd_fraction=case["cbd_fraction_target"],
            seed=case["seed"],
        )

    radius_range = (
        float(case.get("radius_min", 2.2)),
        float(case.get("radius_max", 5.2)),
    )
    particle_count = int(case.get("particle_count", 55))
    base = generate_random_particle_electrode(
        size=size,
        porosity=case["porosity_target"],
        cbd_fraction=case["cbd_fraction_target"],
        particle_count=particle_count,
        radius_range=radius_range,
        seed=case["seed"],
    )
    if case["compression_ratio"] > 0:
        return generate_calendered_electrode(
            base,
            compression_ratio=case["compression_ratio"],
            seed=case["seed"] + 1000,
        )
    return base


def write_csv(rows, path):
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    namespace = load_battery_namespace()
    compute = namespace["compute_battery_microstructure_metrics_puma"]

    rows = []
    full = {}
    for case in make_cases():
        print(f"Running parametric case: {case['study']} / {case['case']}")
        volume = build_volume(case)
        results, _fields = compute(volume, quiet=True)
        rows.append(summarize(case, volume, results))
        full[case["case"]] = {
            "case": case,
            "results": results,
            "phase_fractions": phase_fractions(volume),
        }

    write_csv(rows, RESULTS_DIR / "parametric_battery_design_study.csv")
    (RESULTS_DIR / "parametric_battery_design_study.json").write_text(
        json.dumps({"cases": rows, "full": full}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"n_cases": len(rows), "output": "results/parametric_battery_design_study.csv"}, indent=2))


if __name__ == "__main__":
    main()
