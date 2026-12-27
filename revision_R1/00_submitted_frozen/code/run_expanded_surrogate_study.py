"""
Expanded parametric surrogate training dataset: 22 original + 78 LHS cases = 100 total.

Generates 78 new cases via Latin Hypercube Sampling (scipy.stats.qmc), runs PUMA with
5 independent seeds per case to compute z-direction 5-seed means (matching the
convention in parametric_multi_seed_results.json), and saves all 100 cases to
results/expanded_surrogate_study.json.

The original 22 cases from results/parametric_battery_design_study.json are included
unchanged.  New LHS cases store five extra keys in their case row:
  D_eff_z_m2_s_mean, kappa_eff_z_S_m_mean, sigma_eff_z_S_m_mean,
  lambda_eff_z_W_m_K_mean, tortuosity_z_mean
These are loaded by run_surrogate_training.py as denoised z-direction labels.

Runtime: ~390 PUMA calls for 78 cases x 5 seeds (~12-15 min on a single core).
"""

import json
import math
from pathlib import Path

import numpy as np

from run_parametric_battery_design_study import build_volume, summarize
from run_realistic_electrode_study import load_battery_namespace


ROOT        = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

CONN_THRESHOLD = 0.05
SEED_OFFSETS   = [0, 300, 600, 900, 1200]
LHS_BASE_SEED  = 200   # new cases: base seeds 200..277 (offset 0)
LHS_RNG_SEED   = 42    # reproduces scipy LHS + discrete sampling
N_NEW          = 78

# Particle-size configs — must match run_parametric_battery_design_study.py
PSD_CONFIG = {
    "fine":     {"radius_min": 1.6, "radius_max": 3.4, "particle_count": 95},
    "baseline": {"radius_min": 2.2, "radius_max": 5.2, "particle_count": 55},
    "coarse":   {"radius_min": 3.8, "radius_max": 7.0, "particle_count": 28},
    "bimodal":  {"radius_min": 1.6, "radius_max": 6.8, "particle_count": 70},
}

# z-direction transport keys whose 5-seed means will be stored in each new case row
Z_TRANSPORT = [
    "D_eff_z_m2_s",
    "kappa_eff_z_S_m",
    "sigma_eff_z_S_m",
    "lambda_eff_z_W_m_K",
    "tortuosity_z",
]


def make_lhs_cases(n: int = N_NEW) -> list[dict]:
    """Sample n cases via 4-D LHS (continuous) + stratified discrete sampling.

    Continuous dimensions (d=4):
      0  porosity_target  in [0.15, 0.55]
      1  cbd_fraction     in [0.04, 0.25]
      2  compression      in [0.00, 0.45]
      3  thickness_voxels in [12, 30]  (rounded to int)

    Discrete:
      psd   ~ uniform over {"fine","baseline","coarse","bimodal"}
      arch  ~ {"uniform_random_packing": 75%, "graded_porosity": 25%}
    """
    try:
        from scipy.stats import qmc
    except ImportError as exc:
        raise ImportError("scipy is required for LHS: pip install scipy") from exc

    sampler = qmc.LatinHypercube(d=4, seed=LHS_RNG_SEED)
    raw    = sampler.random(n=n)
    scaled = qmc.scale(raw,
                       l_bounds=[0.15, 0.04, 0.00, 12.0],
                       u_bounds=[0.55, 0.25, 0.45, 30.0])

    rng          = np.random.default_rng(LHS_RNG_SEED)
    psd_labels   = list(PSD_CONFIG.keys())
    psd_choices  = rng.choice(psd_labels, size=n)
    arch_choices = rng.choice(
        ["uniform_random_packing", "graded_porosity"],
        size=n,
        p=[0.75, 0.25],
    )

    cases = []
    for i in range(n):
        porosity = float(scaled[i, 0])
        cbd      = float(scaled[i, 1])
        active   = max(0.02, 1.0 - porosity - cbd)
        total    = porosity + cbd + active
        # Re-normalise so fractions sum to exactly 1
        porosity = round(porosity / total, 4)
        cbd      = round(cbd / total, 4)
        active   = round(1.0 - porosity - cbd, 4)

        compression = float(scaled[i, 2])
        thickness   = int(round(float(scaled[i, 3])))
        thickness   = max(12, min(30, thickness))

        psd  = str(psd_choices[i])
        arch = str(arch_choices[i])

        # Graded electrodes: no compression (hardcoded inlet/outlet gradient)
        if arch == "graded_porosity":
            compression = 0.0

        case = {
            "study":                    "lhs_expansion",
            "case":                     f"lhs_{i:03d}",
            "architecture":             arch,
            "porosity_target":          porosity,
            "active_fraction_target":   active,
            "cbd_fraction_target":      cbd,
            "particle_size_distribution": psd,
            "compression_ratio":        round(compression, 4),
            "thickness_voxels":         thickness,
            "seed":                     LHS_BASE_SEED + i,
            **PSD_CONFIG[psd],
        }
        cases.append(case)
    return cases


def run_case_with_seeds(case_meta: dict, compute_fn) -> dict:
    """Run PUMA with 5 seeds; return base-seed summary row + z-direction 5-seed means.

    Only the base seed (offset=0) is used to generate the case row (x, y, z labels,
    connectivity, etc.).  The four extra seeds are used solely to compute denoised
    z-direction means.  Z-direction values from seeds with connectivity_z < CONN_THRESHOLD
    are excluded from the mean.
    """
    base_seed      = int(case_meta["seed"])
    z_vals         = {key: [] for key in Z_TRANSPORT}
    n_connected_z  = 0
    base_row       = None

    for idx, offset in enumerate(SEED_OFFSETS):
        seed_case      = {**case_meta, "seed": base_seed + offset}
        volume         = build_volume(seed_case)
        puma_results, _ = compute_fn(volume, quiet=True)
        conn_z         = puma_results["connected_pore_fraction_by_direction"]["z"]
        print(f"      offset+{offset:04d}  conn_z={conn_z:.3f}")

        if idx == 0:
            # Full 3-direction summary for the base seed
            base_row = summarize(seed_case, volume, puma_results)
            # Restore original (non-offset) seed in the case metadata stored in the row
            base_row["seed"] = base_seed

        if conn_z >= CONN_THRESHOLD:
            n_connected_z += 1
            val_map = {
                "D_eff_z_m2_s":       puma_results["D_eff"]["z"],
                "kappa_eff_z_S_m":    puma_results["kappa_eff"]["z"],
                "sigma_eff_z_S_m":    puma_results["sigma_eff"]["z"],
                "lambda_eff_z_W_m_K": puma_results["lambda_eff"]["z"],
                "tortuosity_z":       puma_results["tortuosity"]["z"],
            }
            for key in Z_TRANSPORT:
                val = val_map[key]
                if math.isfinite(val):
                    z_vals[key].append(val)

    # Store 5-seed z-means (key names match MULTISEED_Z_TARGETS in training script)
    for key in Z_TRANSPORT:
        vals = z_vals[key]
        base_row[f"{key}_mean"] = float(np.mean(vals)) if vals else math.nan

    base_row["_n_z_seeds_connected"] = n_connected_z
    return base_row


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    # ---- Load original 22 cases ----------------------------------------
    src = RESULTS_DIR / "parametric_battery_design_study.json"
    original_cases = json.loads(src.read_text(encoding="utf-8"))["cases"]
    print(f"Loaded {len(original_cases)} original cases from {src.name}")

    # ---- Generate 78 LHS case parameter sets ----------------------------
    print(f"\nGenerating {N_NEW} LHS case parameter sets (rng_seed={LHS_RNG_SEED}) ...")
    lhs_params = make_lhs_cases(N_NEW)
    print(f"  Architecture breakdown: "
          f"{sum(1 for c in lhs_params if c['architecture'] == 'graded_porosity')} graded, "
          f"{sum(1 for c in lhs_params if c['architecture'] != 'graded_porosity')} random/calendered")

    # ---- Load PUMA compute function ------------------------------------
    print("\nLoading PUMA compute function ...")
    namespace = load_battery_namespace()
    compute   = namespace["compute_battery_microstructure_metrics_puma"]

    # ---- Run each LHS case with 5 seeds --------------------------------
    total_calls = N_NEW * len(SEED_OFFSETS)
    print(f"\nRunning PUMA: {N_NEW} cases × {len(SEED_OFFSETS)} seeds = {total_calls} calls\n")
    lhs_results = []
    for i, case_meta in enumerate(lhs_params):
        print(f"  [{i + 1:03d}/{N_NEW}] {case_meta['case']}  "
              f"por={case_meta['porosity_target']:.3f}  "
              f"cbd={case_meta['cbd_fraction_target']:.3f}  "
              f"psd={case_meta['particle_size_distribution']}  "
              f"arch={case_meta['architecture']}  "
              f"comp={case_meta['compression_ratio']:.3f}  "
              f"thick={case_meta['thickness_voxels']}")
        try:
            row = run_case_with_seeds(case_meta, compute)
            lhs_results.append(row)
        except Exception as exc:
            print(f"    ERROR — {exc!r} — case skipped")

    # ---- Combine and save ----------------------------------------------
    all_cases = original_cases + lhs_results
    n_total   = len(all_cases)

    output = {
        "n_cases":        n_total,
        "n_original":     len(original_cases),
        "n_new":          len(lhs_results),
        "conn_threshold": CONN_THRESHOLD,
        "seed_offsets":   SEED_OFFSETS,
        "lhs_rng_seed":   LHS_RNG_SEED,
        "cases":          all_cases,
    }

    out_path = RESULTS_DIR / "expanded_surrogate_study.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\n{'='*60}")
    print(f"Saved {n_total} cases to {out_path}")
    print(f"  Original : {len(original_cases)} cases")
    print(f"  New LHS  : {len(lhs_results)} cases ({total_calls} PUMA calls)")
    print(f"  Failed   : {N_NEW - len(lhs_results)} cases skipped")


if __name__ == "__main__":
    main()
