import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "realistic_electrode_class_comparison.csv"
OUT = ROOT / "results" / "anisotropic_tensor_report.md"


PROPERTIES = [
    ("D_eff", "m2 s-1", "D_eff_{}_m2_s"),
    ("kappa_eff", "S m-1", "kappa_eff_{}_S_m"),
    ("sigma_eff", "S m-1", "sigma_eff_{}_S_m"),
    ("lambda_eff", "W m-1 K-1", "lambda_eff_{}_W_m_K"),
    ("tortuosity", "-", "tortuosity_{}"),
    ("connectivity", "-", "connectivity_{}"),
]


def fmt(value):
    value = float(value)
    if abs(value) >= 1e3 or (0 < abs(value) < 1e-2):
        return f"{value:.3e}"
    return f"{value:.3f}"


def main():
    rows = list(csv.DictReader(RESULTS.open(encoding="utf-8")))
    lines = [
        "# Full anisotropic tensor report",
        "",
        "Each diagonal tensor is reported in the order `(x, y, z)`. Connectivity is the spanning pore fraction by direction.",
        "",
    ]

    for row in rows:
        lines.extend(
            [
                f"## {row['class']}",
                "",
                "| Quantity | Unit | x | y | z | max/min |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for name, unit, key_template in PROPERTIES:
            values = [float(row[key_template.format(direction)]) for direction in ("x", "y", "z")]
            finite_positive = [value for value in values if value > 0]
            ratio = max(finite_positive) / min(finite_positive) if finite_positive else 0.0
            lines.append(
                f"| {name} | {unit} | {fmt(values[0])} | {fmt(values[1])} | {fmt(values[2])} | {fmt(ratio)} |"
            )
        lines.append("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
