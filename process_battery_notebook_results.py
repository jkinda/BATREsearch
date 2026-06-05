import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "Multiscale_homogenization_composites.ipynb"
RESULTS_DIR = ROOT / "results"
SECTION_TITLE = "Battery electrode microstructure workflow"


def _source(cell):
    return "".join(cell.get("source", []))


def _battery_code_cells(notebook):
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
    return code_cells


def _finite(value):
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return value


def _anisotropy(values):
    finite_values = [float(value) for value in values.values() if math.isfinite(float(value))]
    if not finite_values or min(finite_values) == 0:
        return None
    return max(finite_values) / min(finite_values)


def _write_csv(rows, path):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {}

    for source in _battery_code_cells(notebook):
        exec(compile(source, str(NOTEBOOK), "exec"), namespace)

    battery_results = namespace["battery_results"]
    RESULTS_DIR.mkdir(exist_ok=True)

    directions = ("x", "y", "z")
    rows = []
    for direction in directions:
        rows.append(
            {
                "direction": direction,
                "connected_pore_fraction": battery_results["connected_pore_fraction_by_direction"][direction],
                "tortuosity": battery_results["tortuosity"][direction],
                "D_eff_m2_s": battery_results["D_eff"][direction],
                "kappa_eff_S_m": battery_results["kappa_eff"][direction],
                "sigma_eff_S_m": battery_results["sigma_eff"][direction],
                "lambda_eff_W_m_K": battery_results["lambda_eff"][direction],
            }
        )

    through_thickness = {
        "direction": "z",
        "D_eff_m2_s": battery_results["D_eff"]["z"],
        "kappa_eff_S_m": battery_results["kappa_eff"]["z"],
        "sigma_eff_S_m": battery_results["sigma_eff"]["z"],
        "lambda_eff_W_m_K": battery_results["lambda_eff"]["z"],
        "tortuosity": battery_results["tortuosity"]["z"],
        "porosity": battery_results["porosity"],
        "connected_pore_fraction": battery_results["connected_pore_fraction_by_direction"]["z"],
    }

    processed = {
        "solver_backend": battery_results["solver_backend"],
        "phase_fractions": battery_results["phase_fractions"],
        "porosity": battery_results["porosity"],
        "puma_porosity": battery_results["puma_porosity"],
        "directional_results": rows,
        "through_thickness_inputs_for_1d_model": through_thickness,
        "anisotropy_ratios_max_over_min": {
            "D_eff": _anisotropy(battery_results["D_eff"]),
            "kappa_eff": _anisotropy(battery_results["kappa_eff"]),
            "sigma_eff": _anisotropy(battery_results["sigma_eff"]),
            "lambda_eff": _anisotropy(battery_results["lambda_eff"]),
            "tortuosity": _anisotropy(battery_results["tortuosity"]),
        },
    }

    _write_csv(rows, RESULTS_DIR / "battery_homogenization_directional_results.csv")
    (RESULTS_DIR / "battery_homogenization_results.json").write_text(
        json.dumps(processed, indent=2), encoding="utf-8"
    )

    z = through_thickness
    report = f"""# Battery finite-volume homogenization results

Source notebook: `{NOTEBOOK.name}`

Solver backend: `{processed["solver_backend"]}`

## Phase Fractions

| Phase | Volume fraction |
|---|---:|
{chr(10).join(f"| {phase} | {fraction:.6f} |" for phase, fraction in processed["phase_fractions"].items())}

Notebook porosity: `{processed["porosity"]:.6f}`  
PUMA porosity check: `{processed["puma_porosity"]:.6f}`

## Directional Results

| Direction | Connected pore fraction | Tortuosity | D_eff [m2/s] | kappa_eff [S/m] | sigma_eff [S/m] | lambda_eff [W/m/K] |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join("| {direction} | {connected_pore_fraction:.6f} | {tortuosity:.6f} | {D_eff_m2_s:.6e} | {kappa_eff_S_m:.6e} | {sigma_eff_S_m:.6e} | {lambda_eff_W_m_K:.6e} |".format(**row) for row in rows)}

## Through-Thickness Inputs

Use the `z` direction as the first set of inputs for a 1D porous-electrode or SPMe/P2D model:

| Parameter | Value |
|---|---:|
| porosity | {z["porosity"]:.6f} |
| connected pore fraction | {z["connected_pore_fraction"]:.6f} |
| tortuosity_z | {z["tortuosity"]:.6f} |
| D_eff_z [m2/s] | {z["D_eff_m2_s"]:.6e} |
| kappa_eff_z [S/m] | {z["kappa_eff_S_m"]:.6e} |
| sigma_eff_z [S/m] | {z["sigma_eff_S_m"]:.6e} |
| lambda_eff_z [W/m/K] | {z["lambda_eff_W_m_K"]:.6e} |

## Anisotropy

| Quantity | max/min ratio |
|---|---:|
{chr(10).join(f"| {name} | {value:.6f} |" for name, value in processed["anisotropy_ratios_max_over_min"].items() if value is not None)}
"""
    (RESULTS_DIR / "battery_homogenization_report.md").write_text(report, encoding="utf-8")

    print(json.dumps(processed, indent=2))


if __name__ == "__main__":
    main()
