"""
Surrogate effective-property model training and LOO cross-validation.

Trains two surrogate models on the 100-case expanded dataset
(results/expanded_surrogate_study.json: 22 original + 78 LHS cases) with four
improvements over the baseline v1 surrogate:

  1. Log-transform: pore-transport targets (D_eff, kappa_eff, tortuosity) are
     fitted in log-space.  The RBF kernel then interpolates a near-linear
     function, dramatically improving LOO R² for targets that span orders of
     magnitude.  LOO metrics are reported on the native (back-transformed) scale.

  2. Multi-seed z-direction labels: the z-direction pore-transport and
     solid-phase targets use 5-seed means rather than single-seed values,
     reducing label noise variance by ~5x.  For the original 22 cases the means
     come from results/parametric_multi_seed_results.json; for the 78 new LHS
     cases they are stored directly in expanded_surrogate_study.json.

  3. Expanded training set: n=100 cases (up from 22).

  4. Percolation-regime classification: one LogisticRegression per direction
     (x, y, z) predicts whether the pore network is geometrically connected
     (spanning fraction >= 0.05).  Classifiers are saved to the JSON output
     for downstream two-stage inference.

Connectivity screening (CONN_THRESHOLD = 0.05):
  When the base-seed pore spanning fraction for a case is below this threshold
  in a given direction, the corresponding pore-transport labels are treated as
  PUMA artefacts and excluded from that direction's GPR training (NaN-masked).

ARD GPR kernel: ConstantKernel * RBF(one length-scale per feature) + WhiteKernel.
ARD is viable at n >= 50 and captures feature-specific sensitivities.

Outputs (all in results/):
  surrogate_microstructure_descriptors.csv   one row per training case
  surrogate_loo_scores.csv                   LOO metrics per target
  surrogate_loo_predictions.csv              per-case LOO mean, std, true
  surrogate_training_results.json            full structured data incl. classifiers
  surrogate_training_report.md               Markdown table
"""

import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from run_parametric_battery_design_study import build_volume
from surrogate_effective_properties import (
    TARGET_COLUMNS,
    analytic_loo_gpr_surrogate,
    extract_microstructure_descriptors,
    timed_prediction_with_uncertainty,
    train_gpr_surrogate,
    train_ridge_surrogate,
)


ROOT        = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

# Primary data source: 100-case expanded dataset
EXPANDED_RESULTS  = RESULTS_DIR / "expanded_surrogate_study.json"
# Multi-seed z-means for the original 22 cases
MULTISEED_RESULTS = RESULTS_DIR / "parametric_multi_seed_results.json"

# Pore-connectivity screening threshold
CONN_THRESHOLD = 0.05

_CONN_COL = {
    "x": "connectivity_x",
    "y": "connectivity_y",
    "z": "connectivity_z",
}
_CONN_COL_FALLBACK = {
    "z": "connected_pore_fraction_z",
}

# Pore-transport targets contaminated by geometric disconnection
PORE_TRANSPORT_TARGETS = {
    "x": frozenset({"D_eff_x_m2_s", "kappa_eff_x_S_m", "tortuosity_x"}),
    "y": frozenset({"D_eff_y_m2_s", "kappa_eff_y_S_m", "tortuosity_y"}),
    "z": frozenset({"D_eff_z_m2_s", "kappa_eff_z_S_m", "tortuosity_z"}),
}

# Log-transform applied before GPR fitting (back-transformed for LOO metrics)
LOG_TARGETS = frozenset({
    "D_eff_x_m2_s", "D_eff_y_m2_s", "D_eff_z_m2_s",
    "kappa_eff_x_S_m", "kappa_eff_y_S_m", "kappa_eff_z_S_m",
    "tortuosity_x", "tortuosity_y", "tortuosity_z",
})

# Multi-seed z-target → stored mean column name (same key in both
# parametric_multi_seed_results.json case_summary AND expanded_surrogate_study.json LHS rows)
MULTISEED_Z_TARGETS = {
    "D_eff_z_m2_s":       "D_eff_z_m2_s_mean",
    "kappa_eff_z_S_m":    "kappa_eff_z_S_m_mean",
    "sigma_eff_z_S_m":    "sigma_eff_z_S_m_mean",
    "lambda_eff_z_W_m_K": "lambda_eff_z_W_m_K_mean",
    "tortuosity_z":       "tortuosity_z_mean",
}


def _connectivity(label_row: dict, direction: str) -> float:
    col = _CONN_COL[direction]
    if col in label_row:
        return float(label_row[col])
    fallback = _CONN_COL_FALLBACK.get(direction)
    if fallback and fallback in label_row:
        return float(label_row[fallback])
    return 1.0  # assume connected if column absent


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


def load_training_rows():
    """Load 100-case expanded training set with connectivity screening + multi-seed injection.

    Processing order per case:
      1. Rebuild voxel volume from case parameters (for feature extraction).
      2. Extract 13 microstructure descriptors from the volume.
      3. Read single-seed PUMA labels from the expanded JSON.
      4. Inject 5-seed z-direction means (override single-seed z labels).
      5. NaN-mask pore-transport targets for geometrically disconnected directions.

    Returns
    -------
    features  : list of descriptor dicts (100 entries)
    targets   : list of target dicts — may contain NaN for screened entries
    metadata  : list of case row dicts
    """
    if not EXPANDED_RESULTS.exists():
        raise FileNotFoundError(
            f"{EXPANDED_RESULTS} not found. Run run_expanded_surrogate_study.py first."
        )
    expanded_cases = json.loads(EXPANDED_RESULTS.read_text(encoding="utf-8"))["cases"]

    # Build multi-seed z-means lookup for the original 22 cases
    multiseed_lookup = {}
    if MULTISEED_RESULTS.exists():
        ms_data = json.loads(MULTISEED_RESULTS.read_text(encoding="utf-8"))
        for row in ms_data.get("case_summary", []):
            multiseed_lookup[row["case"]] = row

    features, targets, metadata = [], [], []

    for case_row in expanded_cases:
        # Rebuild volume to extract microstructure features
        volume = build_volume(case_row)
        descriptor = extract_microstructure_descriptors(
            volume,
            particle_size_label=case_row.get("particle_size_distribution", "baseline"),
            compression_ratio=case_row.get("compression_ratio", 0.0),
            architecture_code=1.0 if case_row.get("architecture") == "graded_porosity" else 0.0,
        )

        # Read single-seed PUMA labels
        target = {name: float(case_row[name])
                  for name in TARGET_COLUMNS if name in case_row}

        # Inject 5-seed z-direction means.
        # New LHS cases: mean stored directly as "{col}_mean" in case_row.
        # Original 22 cases: mean from parametric_multi_seed_results.json lookup.
        ms_row = multiseed_lookup.get(case_row.get("case", ""), {})
        for tname, ms_col in MULTISEED_Z_TARGETS.items():
            val = case_row.get(ms_col)       # LHS cases
            if val is None:
                val = ms_row.get(ms_col)     # original 22 cases
            if val is not None and not math.isnan(float(val)):
                target[tname] = float(val)

        # NaN-mask pore-transport targets whose base-seed direction is disconnected
        for direction, bad_targets in PORE_TRANSPORT_TARGETS.items():
            if _connectivity(case_row, direction) < CONN_THRESHOLD:
                for tname in bad_targets:
                    if tname in target:
                        target[tname] = math.nan

        if set(target) != set(TARGET_COLUMNS):
            missing = sorted(set(TARGET_COLUMNS) - set(target))
            raise ValueError(f"Missing targets for {case_row.get('case')}: {missing}")

        features.append(descriptor)
        targets.append(target)
        metadata.append(case_row)

    return features, targets, metadata


def train_and_loo_one_target(
    target_name: str,
    features: list,
    targets: list,
    metadata: list,
    n_restarts: int = 5,
) -> dict:
    """Train a single-target ARD GPR and compute analytic LOO on its valid subset.

    For targets in LOG_TARGETS: training is done in log-space; LOO predictions and
    metrics are back-transformed to native scale.  Coverage is computed from the
    asymmetric log-normal PI: [exp(mu_log - 1.96*sigma_log), exp(mu_log + 1.96*sigma_log)].

    Returns
    -------
    dict with keys: target, n_train, masked_cases, valid_cases, gpr_model,
                    loo_mean (native scale), loo_std (native scale),
                    y_true (native scale), use_log, coverage_95
    """
    valid_idx = [
        i for i, t in enumerate(targets)
        if not math.isnan(t.get(target_name, math.nan))
    ]
    masked_cases  = [metadata[i]["case"]
                     for i in range(len(metadata)) if i not in set(valid_idx)]
    valid_features = [features[i] for i in valid_idx]
    y_true_native  = np.array([targets[i][target_name] for i in valid_idx], dtype=float)

    print(f"  [{target_name}] n_train={len(valid_idx)}"
          + (f", masked: {masked_cases}" if masked_cases else ""))

    use_log = (target_name in LOG_TARGETS) and bool(np.all(y_true_native > 0))

    y_train_vals  = np.log(y_true_native) if use_log else y_true_native
    valid_single  = [{target_name: float(v)} for v in y_train_vals]

    gpr_model = train_gpr_surrogate(
        valid_features, valid_single, n_restarts_optimizer=n_restarts
    )

    # Analytic LOO in the GPR's output space (log-space if use_log)
    loo_mean_tf, loo_std_tf = analytic_loo_gpr_surrogate(gpr_model, valid_features)
    loo_mean_tf = loo_mean_tf[:, 0]
    loo_std_tf  = loo_std_tf[:, 0]

    if use_log:
        # Median back-transform: exp(mu_log)
        loo_mean = np.exp(loo_mean_tf)
        # 95% PI in native scale: [exp(mu - 1.96*sigma), exp(mu + 1.96*sigma)]
        loo_lower = np.exp(loo_mean_tf - 1.96 * loo_std_tf)
        loo_upper = np.exp(loo_mean_tf + 1.96 * loo_std_tf)
        coverage  = float(np.mean(
            (y_true_native >= loo_lower) & (y_true_native <= loo_upper)
        ))
        # Delta-method native-scale std: sigma_native ≈ mu_native * sigma_log
        loo_std = loo_mean * loo_std_tf
    else:
        loo_mean  = loo_mean_tf
        loo_std   = loo_std_tf
        loo_lower = loo_mean - 1.96 * loo_std
        loo_upper = loo_mean + 1.96 * loo_std
        coverage  = float(np.mean(
            (y_true_native >= loo_lower) & (y_true_native <= loo_upper)
        ))

    return {
        "target":       target_name,
        "n_train":      len(valid_idx),
        "masked_cases": masked_cases,
        "valid_cases":  [metadata[i]["case"] for i in valid_idx],
        "gpr_model":    gpr_model,
        "loo_mean":     loo_mean,
        "loo_std":      loo_std,
        "y_true":       y_true_native,
        "use_log":      use_log,
        "coverage_95":  coverage,
    }


def loo_ridge_one_target(target_name, features, targets, metadata, alpha=1e-5):
    """Brute-force LOO for Ridge on a single target's valid subset."""
    valid_idx = [
        i for i, t in enumerate(targets)
        if not math.isnan(t.get(target_name, math.nan))
    ]
    valid_features = [features[i] for i in valid_idx]
    valid_single   = [{target_name: targets[i][target_name]} for i in valid_idx]
    n = len(valid_idx)
    loo_preds = []
    for i in range(n):
        train_f = [valid_features[j] for j in range(n) if j != i]
        train_t = [valid_single[j]   for j in range(n) if j != i]
        model   = train_ridge_surrogate(train_f, train_t, alpha=alpha)
        pred    = model.predict_matrix([valid_features[i]])
        loo_preds.append(pred[0, 0])
    y_true = np.array([targets[i][target_name] for i in valid_idx], dtype=float)
    y_pred = np.array(loo_preds, dtype=float)
    mae    = float(np.mean(np.abs(y_pred - y_true)))
    rmse   = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    denom  = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2     = float(1.0 - np.sum((y_true - y_pred) ** 2) / denom) if denom > 0 else 0.0
    return {"target": target_name, "ridge_loo_mae": mae, "ridge_loo_rmse": rmse, "ridge_loo_r2": r2}


def _loo_metrics(r: dict) -> dict:
    """Compute MAE, RMSE, R² from a train_and_loo_one_target result dict (native scale)."""
    y_true   = r["y_true"]
    loo_mean = r["loo_mean"]
    mae   = float(np.mean(np.abs(loo_mean - y_true)))
    rmse  = float(np.sqrt(np.mean((loo_mean - y_true) ** 2)))
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2    = float(1.0 - np.sum((y_true - loo_mean) ** 2) / denom) if denom > 0 else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2,
            "coverage_95": r["coverage_95"],
            "mean_std": float(np.mean(r["loo_std"]))}


def train_percolation_classifiers(features: list, metadata: list) -> dict:
    """Train one LogisticRegression per direction predicting connectivity >= CONN_THRESHOLD.

    Classifiers are saved in a JSON-serialisable format for downstream two-stage
    inference (predict connectivity first; run GPR regressor only if connected).

    Returns
    -------
    dict mapping direction -> {feature_names, x_mean, x_scale, coef, intercept,
                               train_accuracy, n_connected, n_disconnected}
    """
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError as exc:
        raise ImportError("scikit-learn is required: pip install scikit-learn") from exc

    feature_names = sorted({k for f in features for k in f})
    X  = np.array([[f.get(k, 0.0) for k in feature_names] for f in features])
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    X_sc = (X - mu) / sd

    classifiers = {}
    print("\nTraining percolation classifiers ...")
    for direction in ("x", "y", "z"):
        conn_col = f"connectivity_{direction}"
        y = np.array(
            [1 if f.get(conn_col, 1.0) >= CONN_THRESHOLD else 0 for f in features]
        )
        n_conn  = int(y.sum())
        n_disc  = int(len(y) - n_conn)
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
        clf.fit(X_sc, y)
        acc = float(clf.score(X_sc, y))
        print(f"  [{direction}]  connected={n_conn}  disconnected={n_disc}  "
              f"train_acc={acc:.3f}")
        classifiers[direction] = {
            "feature_names":  feature_names,
            "x_mean":         mu.tolist(),
            "x_scale":        sd.tolist(),
            "coef":           clf.coef_[0].tolist(),
            "intercept":      float(clf.intercept_[0]),
            "train_accuracy": acc,
            "n_connected":    n_conn,
            "n_disconnected": n_disc,
        }
    return classifiers


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    # ---- Load training rows -----------------------------------------------
    print("Loading training rows from expanded dataset ...")
    features, targets, metadata = load_training_rows()
    n_total = len(features)
    print(f"  Total cases loaded: {n_total}")

    # Print connectivity screening summary
    print(f"\nConnectivity screening (threshold = {CONN_THRESHOLD}):")
    for tname in TARGET_COLUMNS:
        masked = [metadata[i]["case"] for i, t in enumerate(targets)
                  if math.isnan(t.get(tname, math.nan))]
        if masked:
            print(f"  {tname}: {len(masked)} cases masked — {masked}")

    # ---- Per-target GPR training and analytic LOO -------------------------
    print(f"\nTraining {len(TARGET_COLUMNS)} per-target ARD GPR surrogates ...")
    t0_gpr  = time.perf_counter()
    per_target = {}
    for tname in TARGET_COLUMNS:
        result = train_and_loo_one_target(tname, features, targets, metadata, n_restarts=5)
        per_target[tname] = result
    gpr_training_time = time.perf_counter() - t0_gpr

    # ---- Speedup estimate -------------------------------------------------
    ref_model = per_target["sigma_eff_z_S_m"]["gpr_model"]
    _, _, gpr_pred_time = timed_prediction_with_uncertainty(ref_model, features)
    gpr_seconds_per_case = gpr_pred_time / max(1, n_total)
    fv_seconds_per_case  = 1.8   # ~1.8 s per 18³ PUMA case (measured on this hardware)
    speedup = fv_seconds_per_case / max(gpr_seconds_per_case, 1e-12)

    # ---- Per-target Ridge LOO (brute-force, fast baseline) ----------------
    print("\nComputing Ridge LOO scores ...")
    ridge_loo = {}
    for tname in TARGET_COLUMNS:
        ridge_loo[tname] = loo_ridge_one_target(
            tname, features, targets, metadata, alpha=1e-5
        )

    # ---- Percolation classifiers ------------------------------------------
    classifiers = train_percolation_classifiers(features, metadata)

    # ---- Aggregate LOO scores (native scale) ------------------------------
    gpr_loo_scores = []
    for tname in TARGET_COLUMNS:
        r  = per_target[tname]
        m  = _loo_metrics(r)
        gpr_loo_scores.append({
            "target":       tname,
            "n_train":      r["n_train"],
            "masked_cases": r["masked_cases"],
            "mae":          m["mae"],
            "rmse":         m["rmse"],
            "r2":           m["r2"],
            "coverage_95":  m["coverage_95"],
            "mean_std":     m["mean_std"],
            "use_log":      r["use_log"],
        })

    mean_r2  = float(np.mean([s["r2"]         for s in gpr_loo_scores]))
    mean_cov = float(np.mean([s["coverage_95"] for s in gpr_loo_scores]))
    print(f"\nGPR LOO summary: mean R² = {mean_r2:.3f}  "
          f"mean 95% cov = {mean_cov:.3f}  speedup = {speedup:.0f}×")

    # ---- Build flat LOO predictions table --------------------------------
    loo_pred_rows = []
    for tname in TARGET_COLUMNS:
        r = per_target[tname]
        for j, case_name in enumerate(r["valid_cases"]):
            loo_pred_rows.append({
                "case":         case_name,
                "target":       tname,
                "true":         float(r["y_true"][j]),
                "gpr_loo_mean": float(r["loo_mean"][j]),
                "gpr_loo_std":  float(r["loo_std"][j]),
                "use_log":      r["use_log"],
            })

    descriptor_rows = [{**meta, **feat} for feat, meta in zip(features, metadata)]

    # ---- Merged score comparison table -----------------------------------
    score_comparison = []
    for gs in gpr_loo_scores:
        tname = gs["target"]
        rs    = ridge_loo[tname]
        score_comparison.append({
            "target":             tname,
            "n_train":            gs["n_train"],
            "masked_cases":       "; ".join(gs["masked_cases"]) if gs["masked_cases"] else "",
            "use_log":            gs["use_log"],
            "gpr_loo_mae":        gs["mae"],
            "gpr_loo_rmse":       gs["rmse"],
            "gpr_loo_r2":         gs["r2"],
            "gpr_loo_coverage_95":gs["coverage_95"],
            "gpr_loo_mean_std":   gs["mean_std"],
            "ridge_loo_mae":      rs["ridge_loo_mae"],
            "ridge_loo_rmse":     rs["ridge_loo_rmse"],
            "ridge_loo_r2":       rs["ridge_loo_r2"],
        })

    # ---- Build full output dict ------------------------------------------
    output = {
        "n_cases_total":    n_total,
        "conn_threshold":   CONN_THRESHOLD,
        "feature_names":    sorted({key for row in features for key in row}),
        "target_names":     TARGET_COLUMNS,
        "improvements":     [
            "log-transform pore-transport targets",
            "5-seed z-direction mean labels",
            "100-case LHS-expanded training set",
            "ARD RBF kernel (one length-scale per feature)",
            "per-direction percolation classifiers",
        ],
        "evaluation_protocol": "per-target LOO on connectivity-screened valid subset (native scale)",
        "gpr": {
            "kernel":                   "ConstantKernel * ARD-RBF(n_features) + WhiteKernel",
            "log_transform_targets":    sorted(LOG_TARGETS),
            "training_time_s":          gpr_training_time,
            "inference_seconds_per_case": gpr_seconds_per_case,
            "speedup_vs_puma":          speedup,
            "gpr_loo_mean_r2":          mean_r2,
            "gpr_loo_mean_coverage_95": mean_cov,
            "loo_scores":               gpr_loo_scores,
        },
        "ridge": {
            "loo_scores": list(ridge_loo.values()),
        },
        "percolation_classifiers": classifiers,
        "loo_predictions":         loo_pred_rows,
    }

    # ---- Save outputs ----------------------------------------------------
    write_csv(descriptor_rows,   RESULTS_DIR / "surrogate_microstructure_descriptors.csv")
    write_csv(score_comparison,  RESULTS_DIR / "surrogate_loo_scores.csv")
    write_csv(loo_pred_rows,     RESULTS_DIR / "surrogate_loo_predictions.csv")
    (RESULTS_DIR / "surrogate_training_results.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )

    # ---- Markdown report -------------------------------------------------
    report = [
        "# GPR surrogate: LOO cross-validation report (v2 — expanded + improved)",
        "",
        f"Total cases: {n_total}  |  "
        f"Connectivity threshold: {CONN_THRESHOLD}  |  "
        f"Evaluation: per-target LOO (native scale)",
        "",
        f"Improvements: log-transform, 5-seed z-means, n=100 LHS, ARD kernel, "
        f"percolation classifiers",
        f"GPR speedup vs PUMA: {speedup:.0f}×  |  "
        f"Mean LOO R² = {mean_r2:.3f}  |  "
        f"Mean 95% cov = {mean_cov:.3f}",
        "",
        "## LOO scores — GPR (ARD kernel, log-transform, 5-seed z-means)",
        "",
        "| Target | n | log? | LOO MAE | LOO RMSE | LOO R² | 95% cov | Masked |",
        "|---|---:|:---:|---:|---:|---:|---:|---|",
    ]
    for s in gpr_loo_scores:
        log_marker = "✓" if s["use_log"] else ""
        masked_str = "; ".join(s["masked_cases"]) if s["masked_cases"] else "—"
        report.append(
            f"| {s['target']} | {s['n_train']} | {log_marker} "
            f"| {s['mae']:.4g} | {s['rmse']:.4g} "
            f"| {s['r2']:.3f} | {s['coverage_95']:.3f} | {masked_str} |"
        )
    report += [
        f"| **Mean** | — | — | — | — | **{mean_r2:.3f}** | **{mean_cov:.3f}** | — |",
        "",
        "## Percolation classifiers",
        "",
        "| Direction | Connected | Disconnected | Train accuracy |",
        "|---|---:|---:|---:|",
    ]
    for direction, clf in classifiers.items():
        report.append(
            f"| {direction} | {clf['n_connected']} | {clf['n_disconnected']} "
            f"| {clf['train_accuracy']:.3f} |"
        )
    (RESULTS_DIR / "surrogate_training_report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )

    print(f"\nOutputs written to {RESULTS_DIR}/")
    print(f"  surrogate_loo_scores.csv")
    print(f"  surrogate_training_results.json")
    print(f"  surrogate_training_report.md")


if __name__ == "__main__":
    main()
