import csv
import json
from pathlib import Path

from battery_model_coupling import compare_puma_to_bruggeman


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
CLASS_RESULTS = RESULTS_DIR / "realistic_electrode_class_comparison.json"
PARAM_RESULTS = RESULTS_DIR / "parametric_battery_design_study.json"


def class_property_rows():
    data = json.loads(CLASS_RESULTS.read_text(encoding="utf-8"))["classes"]
    rows = []
    for item in data:
        properties = {
            "porosity": item["pore_fraction"],
            "D_eff_z_m2_s": item["D_eff_z_m2_s"],
            "kappa_eff_z_S_m": item["kappa_eff_z_S_m"],
            "sigma_eff_z_S_m": item["sigma_eff_z_S_m"],
            "lambda_eff_z_W_m_K": item["lambda_eff_z_W_m_K"],
            "tortuosity_z": item["tortuosity_z"],
        }
        for row in compare_puma_to_bruggeman(properties):
            row["electrode_class"] = item["class"]
            row["study"] = "realistic_class"
            rows.append(row)
    return rows


def parametric_property_rows():
    data = json.loads(PARAM_RESULTS.read_text(encoding="utf-8"))["cases"]
    rows = []
    for item in data:
        properties = {
            "porosity": item["pore_fraction_actual"],
            "D_eff_z_m2_s": item["D_eff_z_m2_s"],
            "kappa_eff_z_S_m": item["kappa_eff_z_S_m"],
            "sigma_eff_z_S_m": item["sigma_eff_z_S_m"],
            "lambda_eff_z_W_m_K": item["lambda_eff_z_W_m_K"],
            "tortuosity_z": item["tortuosity_z"],
        }
        for row in compare_puma_to_bruggeman(properties):
            row["electrode_class"] = item["case"]
            row["study"] = item["study"]
            row["architecture"] = item["architecture"]
            rows.append(row)
    return rows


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


def summarize(rows):
    puma_rows = [row for row in rows if row["model"] == "PUMA tensor z"]
    return {
        "n_rows": len(rows),
        "min_limiting_c_rate_puma": min(row["limiting_c_rate"] for row in puma_rows),
        "max_heat_generation_4C_puma": max(
            row["heat_generation_W_m2"] for row in puma_rows if row["c_rate"] == 4.0
        ),
        "min_terminal_voltage_4C_puma": min(
            row["terminal_voltage_V"] for row in puma_rows if row["c_rate"] == 4.0
        ),
    }


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    class_rows = class_property_rows()
    param_rows = parametric_property_rows()
    all_rows = class_rows + param_rows

    write_csv(class_rows, RESULTS_DIR / "battery_model_class_coupling.csv")
    write_csv(param_rows, RESULTS_DIR / "battery_model_parametric_coupling.csv")
    write_csv(all_rows, RESULTS_DIR / "battery_model_all_coupling.csv")

    output = {
        "class_coupling": class_rows,
        "parametric_coupling": param_rows,
        "summary": summarize(all_rows),
    }
    (RESULTS_DIR / "battery_model_coupling_results.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps(output["summary"], indent=2))


if __name__ == "__main__":
    main()
