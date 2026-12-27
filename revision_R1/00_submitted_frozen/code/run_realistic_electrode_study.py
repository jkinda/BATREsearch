"""run_realistic_electrode_study.py
===================================
Three-class electrode comparison with multi-seed averaging at a converged domain size.

Domain and seed configuration
------------------------------
- Domain size : 32 x 32 x 32 voxels (increased from 20³ to reach RVE convergence;
  the RVE size study shows random-packing converges at ~30 voxels for D_eff_z CV ≤ 0.25)
- Seeds       : 5 independent realisations per class (offsets 21, 41, 61, 81, 101)
- Reported    : mean ± 95% Student-t CI across seeds for all properties

Rationale for the change
-------------------------
The previous single-seed 20³ study used seed=21, which produced an extreme outlier
(tau_z = 11.2 for random packing, 18.2 for calendered). The volume-sensitivity study
shows that at 20³ the D_eff_z coefficient of variation for random-packing is ≈ 0.67,
meaning results are not statistically stable. Multi-seed averaging at 32³ is the
minimum defensible approach for publication-quality results.

Outputs
-------
results/realistic_electrode_class_comparison.json   -- mean values (backward compatible)
results/realistic_electrode_class_comparison.csv    -- mean values per class
results/realistic_electrode_class_per_seed.json     -- full per-seed data
"""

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

DOMAIN_SIZE = (32, 32, 32)
SEEDS = [21, 41, 61, 81, 101]   # 5 independent seeds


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
    for cell in cells[section_index + 1:]:
        source = _source(cell)
        if cell.get("cell_type") == "markdown" and source.lstrip().startswith("## "):
            break
        if cell.get("cell_type") == "code":
            code_cells.append(source)
    namespace = {}
    exec(compile(code_cells[0], str(NOTEBOOK), "exec"), namespace)
    return namespace


def anisotropy(values):
    finite = [float(v) for v in values.values() if math.isfinite(float(v)) and float(v) > 0]
    return max(finite) / min(finite) if len(finite) >= 2 else None


def bruggeman(epsilon, bulk_property, exponent=1.5):
    return bulk_property * epsilon**exponent


def summarize_one_seed(spec, results):
    """Return per-seed property dict (same schema as before)."""
    profile = porosity_profile(spec.volume, axis=2)
    fracs = phase_fractions(spec.volume)
    z = "z"
    brugg_d = bruggeman(results["porosity"], 2.6e-10)
    brugg_k = bruggeman(results["porosity"], 1.0)
    row = {
        "class": spec.name,
        "description": spec.description,
        "pore_fraction": fracs["pore"],
        "active_fraction": fracs["active"],
        "cbd_fraction": fracs["cbd"],
        "z_porosity_inlet": float(profile[0]),
        "z_porosity_outlet": float(profile[-1]),
        "z_porosity_gradient": float(profile[0] - profile[-1]),
        "connected_pore_fraction_z": results["connected_pore_fraction_by_direction"][z],
        "tortuosity_z": results["tortuosity"][z],
        "D_eff_z_m2_s": results["D_eff"][z],
        "D_eff_z_bruggeman_m2_s": brugg_d,
        "D_eff_z_vs_bruggeman_ratio": results["D_eff"][z] / brugg_d if brugg_d else None,
        "kappa_eff_z_S_m": results["kappa_eff"][z],
        "kappa_eff_z_bruggeman_S_m": brugg_k,
        "kappa_eff_z_vs_bruggeman_ratio": results["kappa_eff"][z] / brugg_k if brugg_k else None,
        "sigma_eff_z_S_m": results["sigma_eff"][z],
        "lambda_eff_z_W_m_K": results["lambda_eff"][z],
        "D_eff_anisotropy": anisotropy(results["D_eff"]),
        "sigma_eff_anisotropy": anisotropy(results["sigma_eff"]),
        "lambda_eff_anisotropy": anisotropy(results["lambda_eff"]),
    }
    for d in ("x", "y", "z"):
        row[f"connectivity_{d}"] = results["connected_pore_fraction_by_direction"][d]
        row[f"tortuosity_{d}"] = results["tortuosity"][d]
        row[f"D_eff_{d}_m2_s"] = results["D_eff"][d]
        row[f"kappa_eff_{d}_S_m"] = results["kappa_eff"][d]
        row[f"sigma_eff_{d}_S_m"] = results["sigma_eff"][d]
        row[f"lambda_eff_{d}_W_m_K"] = results["lambda_eff"][d]
    return row


def aggregate_seeds(per_seed_rows):
    """Compute mean, std, and 95% Student-t CI across seeds for all numeric fields."""
    from scipy import stats

    n = len(per_seed_rows)
    keys = list(per_seed_rows[0].keys())
    agg = {}
    numeric_keys = []

    for k in keys:
        vals = []
        for r in per_seed_rows:
            v = r[k]
            if isinstance(v, (int, float)) and v is not None and math.isfinite(float(v)):
                vals.append(float(v))
        if len(vals) == n:
            numeric_keys.append(k)

    # Non-numeric fields: take from first seed
    for k in keys:
        if k not in numeric_keys:
            agg[k] = per_seed_rows[0][k]

    # Numeric fields: mean (used as the main value, backward-compatible)
    for k in numeric_keys:
        vals = np.array([float(r[k]) for r in per_seed_rows])
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        ci95 = float(stats.t.ppf(0.975, df=n - 1) * std / np.sqrt(n)) if n > 1 else 0.0
        cv = float(std / mean) if mean != 0 else float("nan")
        agg[k] = mean                    # main field = mean (backward compatible)
        agg[f"{k}_std"] = std
        agg[f"{k}_ci95"] = ci95
        agg[f"{k}_cv"] = cv

    agg["n_seeds"] = n
    agg["seeds"] = [r["seed"] for r in per_seed_rows]
    agg["domain_size"] = list(DOMAIN_SIZE)
    return agg


def write_csv(rows, path):
    # Only write the scalar mean fields (not _std, _ci95, _cv extras) for readability
    base_keys = [k for k in rows[0].keys() if not any(k.endswith(s) for s in ("_std", "_ci95", "_cv"))]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=base_keys, extrasaction="ignore")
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

    print(f"Domain size : {DOMAIN_SIZE}")
    print(f"Seeds       : {SEEDS}  (n={len(SEEDS)})")
    print()

    # per_class[class_name] = list of per-seed summary dicts
    per_class: dict[str, list[dict]] = {}
    last_specs_by_seed: dict[int, list] = {}  # seed -> specs list (for slices)

    failed_seeds = []
    for seed in SEEDS:
        specs = build_realistic_electrode_classes(size=DOMAIN_SIZE, seed=seed)
        last_specs_by_seed[seed] = specs
        seed_ok = True
        for spec in specs:
            print(f"  seed={seed}  {spec.name}")
            try:
                results, _fields = compute(spec.volume, quiet=True)
            except Exception as exc:
                print(f"    WARNING: PUMA solver failed for seed={seed} {spec.name}: {exc}")
                print(f"    Skipping this seed entirely.")
                seed_ok = False
                break
            row = summarize_one_seed(spec, results)
            row["seed"] = seed
            per_class.setdefault(spec.name, []).append(row)
        if not seed_ok:
            # Remove any partial results already appended for this seed
            for cls_name in list(per_class.keys()):
                per_class[cls_name] = [r for r in per_class[cls_name] if r["seed"] != seed]
            failed_seeds.append(seed)

    if failed_seeds:
        print(f"\nFailed seeds (excluded from aggregation): {failed_seeds}")

    # Aggregate across seeds
    summaries = []
    per_seed_output = {}
    for cls_name, seed_rows in per_class.items():
        agg = aggregate_seeds(seed_rows)
        summaries.append(agg)
        per_seed_output[cls_name] = seed_rows

        print(
            f"\n{cls_name}:"
            f"\n  tau_z  = {agg['tortuosity_z']:.3f} +/- {agg['tortuosity_z_ci95']:.3f} (95% CI)"
            f"\n  D_eff_z = {agg['D_eff_z_m2_s']:.3e} +/- {agg['D_eff_z_m2_s_ci95']:.3e}"
            f"\n  Bruggeman D_eff_z = {agg['D_eff_z_bruggeman_m2_s']:.3e}"
            f"\n  D_eff ratio (Brugg/PUMA) = {agg['D_eff_z_bruggeman_m2_s']/agg['D_eff_z_m2_s']:.2f}x"
        )

    # Count actually used seeds (may be fewer if solver failures occurred)
    used_seeds = [s for s in SEEDS if s not in failed_seeds]

    # Save JSON (backward-compatible: "classes" list with mean values as main fields)
    out_json = {
        "classes": summaries,
        "methodology": {
            "domain_size_voxels": list(DOMAIN_SIZE),
            "n_seeds_requested": len(SEEDS),
            "n_seeds_used": len(used_seeds),
            "seeds_requested": SEEDS,
            "seeds_used": used_seeds,
            "seeds_failed": failed_seeds,
            "note": (
                "Values are means across seeds. _std, _ci95, _cv suffixed fields "
                "provide per-seed statistics. Domain size increased from 20^3 to 32^3 "
                "to satisfy the RVE convergence criterion (CV(D_eff_z) <= 0.25 at ~30 voxels "
                "for random-packing electrodes)."
            ),
        },
    }
    json_path = RESULTS_DIR / "realistic_electrode_class_comparison.json"
    json_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Per-seed detail file
    per_seed_path = RESULTS_DIR / "realistic_electrode_class_per_seed.json"
    per_seed_path.write_text(json.dumps(per_seed_output, indent=2), encoding="utf-8")

    write_csv(summaries, RESULTS_DIR / "realistic_electrode_class_comparison.csv")

    # Save z-mid slices from the first seed for visualisation
    write_volume_slices(last_specs_by_seed[SEEDS[0]])

    print(f"\nSaved: {json_path}")
    print(f"Saved: {per_seed_path}")


if __name__ == "__main__":
    main()
