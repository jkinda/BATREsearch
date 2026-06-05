import csv
import json
from pathlib import Path

import numpy as np
import tifffile

from run_realistic_electrode_study import load_battery_namespace


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
NREL_TIF = ROOT / "data" / "nrel_battery_microstructures" / "nmc_1_uncal_withcbd_w001_binarized.tif"


def bruggeman_tortuosity(porosity, exponent=1.5):
    return porosity / (porosity**exponent)


def center_crop(volume, shape=(32, 32, 32)):
    starts = [(dim - target) // 2 for dim, target in zip(volume.shape, shape)]
    slices = tuple(slice(start, start + target) for start, target in zip(starts, shape))
    return volume[slices]


def phase_fractions(volume):
    total = volume.size
    return {
        "pore": float(np.count_nonzero(volume == 0) / total),
        "active": float(np.count_nonzero(volume == 1) / total),
        "cbd": float(np.count_nonzero(volume == 2) / total),
    }


def validate_against_envelopes(name, porosity, tau_z, sigma_z):
    return {
        "case": name,
        "porosity": porosity,
        "tau_z": tau_z,
        "tau_bruggeman": bruggeman_tortuosity(porosity),
        "tau_vs_bruggeman": tau_z / bruggeman_tortuosity(porosity),
        "within_broad_literature_tau_2p5_to_30": 2.5 <= tau_z <= 30.0,
        "sigma_z_S_m": sigma_z,
        "within_screening_electrode_conductivity_1e_minus2_to_1e2_S_m": 1e-2 <= sigma_z <= 1e2,
    }


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    class_data = json.loads((RESULTS_DIR / "realistic_electrode_class_comparison.json").read_text(encoding="utf-8"))[
        "classes"
    ]
    by_class = {item["class"]: item for item in class_data}

    validations = []
    for item in class_data:
        validations.append(
            validate_against_envelopes(
                item["class"],
                item["pore_fraction"],
                item["tortuosity_z"],
                item["sigma_eff_z_S_m"],
            )
        )

    random_case = by_class["random_particle_packing"]
    calendered_case = by_class["calendered_compressed"]
    calendering_trend = {
        "lower_porosity_after_calendering": calendered_case["pore_fraction"] < random_case["pore_fraction"],
        "higher_tortuosity_after_calendering": calendered_case["tortuosity_z"] > random_case["tortuosity_z"],
        "higher_electronic_conductivity_after_calendering": calendered_case["sigma_eff_z_S_m"]
        > random_case["sigma_eff_z_S_m"],
        "random_porosity": random_case["pore_fraction"],
        "calendered_porosity": calendered_case["pore_fraction"],
        "random_tau_z": random_case["tortuosity_z"],
        "calendered_tau_z": calendered_case["tortuosity_z"],
        "random_sigma_z": random_case["sigma_eff_z_S_m"],
        "calendered_sigma_z": calendered_case["sigma_eff_z_S_m"],
    }

    namespace = load_battery_namespace()
    compute = namespace["compute_battery_microstructure_metrics_puma"]
    benchmark_volume = tifffile.imread(NREL_TIF)
    crop = center_crop(benchmark_volume, shape=(32, 32, 32))
    benchmark_results, _fields = compute(crop, quiet=True)
    benchmark_fractions = phase_fractions(crop)
    benchmark_validation = validate_against_envelopes(
        "nrel_nmc_1_uncal_with_cbd_w001_center_crop_32",
        benchmark_results["porosity"],
        benchmark_results["tortuosity"]["z"],
        benchmark_results["sigma_eff"]["z"],
    )

    output = {
        "benchmark_source": {
            "name": "NREL/NLR Battery Microstructure Library, NMC 1-UNCAL ternary segmented volume, CBD morphology omega=0.01",
            "url": "https://www.nlr.gov/transportation/battery-microstructure-library-data",
            "local_file": str(NREL_TIF.relative_to(ROOT)),
            "full_volume_shape": list(benchmark_volume.shape),
            "crop_shape": list(crop.shape),
            "crop_phase_fractions": benchmark_fractions,
        },
        "literature_envelope_validation": validations,
        "calendering_trend_validation": calendering_trend,
        "published_geometry_benchmark": {
            "validation": benchmark_validation,
            "phase_fractions": benchmark_fractions,
            "results": benchmark_results,
        },
    }

    (RESULTS_DIR / "validation_benchmarks.json").write_text(json.dumps(output, indent=2), encoding="utf-8")

    rows = validations + [benchmark_validation]
    with (RESULTS_DIR / "validation_benchmarks.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report = f"""# Validation and benchmarking report

## Bruggeman and Literature Envelope Checks

| Case | Porosity | tau_z | tau_Bruggeman | tau/tau_Bruggeman | tau in 2.5-30 range | sigma_z [S/m] | sigma in 1e-2-1e2 S/m envelope |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join('| {case} | {porosity:.3f} | {tau_z:.3f} | {tau_bruggeman:.3f} | {tau_vs_bruggeman:.3f} | {within_broad_literature_tau_2p5_to_30} | {sigma_z_S_m:.3f} | {within_screening_electrode_conductivity_1e_minus2_to_1e2_S_m} |'.format(**row) for row in rows)}

## Calendering Trend Check

| Trend | Result |
|---|---:|
| Lower porosity after calendering | {calendering_trend['lower_porosity_after_calendering']} |
| Higher tortuosity after calendering | {calendering_trend['higher_tortuosity_after_calendering']} |
| Higher electronic conductivity after calendering | {calendering_trend['higher_electronic_conductivity_after_calendering']} |

Random packing: porosity={calendering_trend['random_porosity']:.3f}, tau_z={calendering_trend['random_tau_z']:.3f}, sigma_z={calendering_trend['random_sigma_z']:.3f} S/m.

Calendered: porosity={calendering_trend['calendered_porosity']:.3f}, tau_z={calendering_trend['calendered_tau_z']:.3f}, sigma_z={calendering_trend['calendered_sigma_z']:.3f} S/m.

## Published Geometry Benchmark

Source: NREL/NLR Battery Microstructure Library, NMC 1-UNCAL ternary segmented volume with CBD morphology omega=0.01.

Full volume shape: {benchmark_volume.shape}; center crop shape: {crop.shape}.

Crop phase fractions: pore={benchmark_fractions['pore']:.3f}, active={benchmark_fractions['active']:.3f}, CBD={benchmark_fractions['cbd']:.3f}.

PUMA center-crop benchmark: tau_z={benchmark_results['tortuosity']['z']:.3f}, D_eff_z={benchmark_results['D_eff']['z']:.3e} m2/s, kappa_eff_z={benchmark_results['kappa_eff']['z']:.3e} S/m, sigma_eff_z={benchmark_results['sigma_eff']['z']:.3e} S/m.
"""
    (RESULTS_DIR / "validation_benchmarks_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(output["calendering_trend_validation"], indent=2))


if __name__ == "__main__":
    main()
