import csv
import json
import math
from pathlib import Path

import numpy as np

from electrode_microstructures import (
    build_realistic_electrode_classes,
    phase_fractions,
    porosity_profile,
)


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "Multiscale_homogenization_composites.ipynb"
RESULTS_DIR = ROOT / "results"
SECTION_TITLE = "Battery electrode microstructure workflow"


def _source(cell):
    return "".join(cell.get("source", []))


def load_battery_namespace():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    section_index = next(
        index
        for index, cell in enumerate(cells)
        if cell.get("cell_type") == "markdown" and SECTION_TITLE in _source(cell)
    )

    code_cells = []
    for cell in cells[section_index + 1 :]:
        source = _source(cell)
        if cell.get("cell_type") == "markdown" and source.lstrip().startswith("## "):
            break
        if cell.get("cell_type") == "code":
            code_cells.append(source)

    namespace = {}
    # The first code cell defines functions. Running the second cell would execute
    # the original single-example study, so only execute definitions here.
    exec(compile(code_cells[0], str(NOTEBOOK), "exec"), namespace)
    return namespace


def anisotropy(values):
    finite = [float(value) for value in values.values() if math.isfinite(float(value)) and float(value) > 0]
    if not finite:
        return None
    return max(finite) / min(finite)


def bruggeman(epsilon, bulk_property, exponent=1.5):
    return bulk_property * epsilon**exponent


def summarize_microstructure(spec, results):
    profile = porosity_profile(spec.volume, axis=2)
    fractions = phase_fractions(spec.volume)
    z = "z"
    bruggeman_d = bruggeman(results["porosity"], 2.6e-10)
    bruggeman_kappa = bruggeman(results["porosity"], 1.0)
    row = {
        "class": spec.name,
        "description": spec.description,
        "pore_fraction": fractions["pore"],
        "active_fraction": fractions["active"],
        "cbd_fraction": fractions["cbd"],
        "z_porosity_inlet": float(profile[0]),
        "z_porosity_outlet": float(profile[-1]),
        "z_porosity_gradient": float(profile[0] - profile[-1]),
        "connected_pore_fraction_z": results["connected_pore_fraction_by_direction"][z],
        "tortuosity_z": results["tortuosity"][z],
        "D_eff_z_m2_s": results["D_eff"][z],
        "D_eff_z_bruggeman_m2_s": bruggeman_d,
        "D_eff_z_vs_bruggeman_ratio": results["D_eff"][z] / bruggeman_d if bruggeman_d else None,
        "kappa_eff_z_S_m": results["kappa_eff"][z],
        "kappa_eff_z_bruggeman_S_m": bruggeman_kappa,
        "kappa_eff_z_vs_bruggeman_ratio": results["kappa_eff"][z] / bruggeman_kappa if bruggeman_kappa else None,
        "sigma_eff_z_S_m": results["sigma_eff"][z],
        "lambda_eff_z_W_m_K": results["lambda_eff"][z],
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


def write_csv(rows, path):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_volume_slices(specs):
    arrays_dir = RESULTS_DIR / "microstructure_slices"
    arrays_dir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        z_mid = spec.volume.shape[2] // 2
        np.save(arrays_dir / f"{spec.name}_zmid.npy", spec.volume[:, :, z_mid])


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    namespace = load_battery_namespace()
    compute = namespace["compute_battery_microstructure_metrics_puma"]

    specs = build_realistic_electrode_classes(size=(20, 20, 20), seed=21)
    summaries = []
    full = {}

    for spec in specs:
        print(f"Running PUMA finite-volume study: {spec.name}")
        results, _fields = compute(spec.volume, quiet=True)
        summaries.append(summarize_microstructure(spec, results))
        full[spec.name] = {
            "description": spec.description,
            "shape": list(spec.volume.shape),
            "phase_fractions": phase_fractions(spec.volume),
            "results": results,
        }

    write_csv(summaries, RESULTS_DIR / "realistic_electrode_class_comparison.csv")
    (RESULTS_DIR / "realistic_electrode_class_comparison.json").write_text(
        json.dumps({"classes": summaries, "full": full}, indent=2),
        encoding="utf-8",
    )
    write_volume_slices(specs)
    print(json.dumps({"classes": summaries}, indent=2))


if __name__ == "__main__":
    main()
