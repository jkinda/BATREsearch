"""
Surrogate effective-property model training and LOO cross-validation.

Trains two surrogate models on the full 22-case parametric dataset:
  1. GPR (Gaussian Process Regression) — primary model with uncertainty.
  2. Ridge regression              — baseline for comparison.

Both are evaluated via leave-one-out (LOO) cross-validation, which is the
appropriate protocol for a dataset of this size (n = 22).  The GPR uses the
analytic LOO formula from Rasmussen & Williams (2006) §5.4.2 — no refitting
required.  Ridge uses brute-force LOO (22 trivially fast refits).

Outputs (all in results/):
  surrogate_microstructure_descriptors.csv   one row per training case
  surrogate_loo_scores.csv                   LOO metrics per target
  surrogate_loo_predictions.csv              per-case LOO mean, std, true
  surrogate_training_results.json            full structured data
  surrogate_training_report.md               Markdown table
"""

import csv
import json
import time
from pathlib import Path

import numpy as np

from run_parametric_battery_design_study import build_volume, make_cases
from surrogate_effective_properties import (
    TARGET_COLUMNS,
    analytic_loo_gpr_surrogate,
    extract_microstructure_descriptors,
    score_predictions_with_uncertainty,
    timed_prediction_with_uncertainty,
    train_gpr_surrogate,
    train_ridge_surrogate,
)


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
PARAM_RESULTS = RESULTS_DIR / "parametric_battery_design_study.json"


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
    puma_rows = json.loads(PARAM_RESULTS.read_text(encoding="utf-8"))["cases"]
    by_case = {row["case"]: row for row in puma_rows}
    features, targets, metadata = [], [], []

    for case in make_cases():
        if case["case"] not in by_case:
            continue
        volume = build_volume(case)
        descriptor = extract_microstructure_descriptors(
            volume,
            particle_size_label=case.get("particle_size_distribution", "baseline"),
            compression_ratio=case.get("compression_ratio", 0.0),
            architecture_code=1.0 if case.get("architecture") == "graded_porosity" else 0.0,
        )
        label_row = by_case[case["case"]]
        target = {name: float(label_row[name]) for name in TARGET_COLUMNS if name in label_row}
        if set(target) != set(TARGET_COLUMNS):
            missing = sorted(set(TARGET_COLUMNS) - set(target))
            raise ValueError(f"Missing targets for {case['case']}: {missing}")
        features.append(descriptor)
        targets.append(target)
        metadata.append(case)

    return features, targets, metadata


def matrix_from_targets(targets_list, target_names):
    return np.array([[row[name] for name in target_names] for row in targets_list], dtype=float)


def loo_ridge(features, targets, alpha=1e-5):
    """Brute-force LOO for Ridge surrogate (trivially fast for n ~ 22)."""
    n = len(features)
    loo_preds = []
    for i in range(n):
        train_f = [features[j] for j in range(n) if j != i]
        train_t = [targets[j] for j in range(n) if j != i]
        model = train_ridge_surrogate(train_f, train_t, alpha=alpha)
        pred = model.predict_matrix([features[i]])  # (1, n_targets)
        loo_preds.append(pred[0])
    return np.array(loo_preds)


def score_ridge_loo(y_true, y_pred_loo, target_names):
    """R², RMSE, MAE for Ridge LOO predictions (no std available)."""
    rows = []
    for idx, target in enumerate(target_names):
        true = y_true[:, idx]
        pred = y_pred_loo[:, idx]
        mae = float(np.mean(np.abs(pred - true)))
        rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
        denom = float(np.sum((true - np.mean(true)) ** 2))
        r2 = float(1.0 - np.sum((true - pred) ** 2) / denom) if denom > 0 else 0.0
        rows.append({"target": target, "ridge_loo_mae": mae, "ridge_loo_rmse": rmse, "ridge_loo_r2": r2})
    return rows


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    features, targets, metadata = load_training_rows()
    n = len(features)

    # ------------------------------------------------------------------
    # Primary model: GPR — trained on ALL n cases
    # ------------------------------------------------------------------
    print(f"Training GPR surrogate on {n} cases ...")
    gpr_t0 = time.perf_counter()
    gpr_model = train_gpr_surrogate(features, targets, n_restarts_optimizer=5)
    gpr_training_time = time.perf_counter() - gpr_t0

    # Analytic LOO — no refitting
    print("Computing analytic LOO predictions for GPR ...")
    gpr_loo_mean, gpr_loo_std = analytic_loo_gpr_surrogate(gpr_model, features)
    y_all = matrix_from_targets(targets, gpr_model.target_names)
    gpr_loo_scores = score_predictions_with_uncertainty(
        y_all, gpr_loo_mean, gpr_loo_std, gpr_model.target_names
    )

    # Deployment-time inference speed
    _, _, gpr_pred_time = timed_prediction_with_uncertainty(gpr_model, features)
    gpr_seconds_per_case = gpr_pred_time / max(1, n)

    # ------------------------------------------------------------------
    # Baseline: Ridge — LOO via brute-force re-fits (< 1 s for n = 22)
    # ------------------------------------------------------------------
    print("Training Ridge baseline + brute-force LOO ...")
    ridge_t0 = time.perf_counter()
    ridge_loo_pred = loo_ridge(features, targets, alpha=1e-5)
    ridge_loo_time = time.perf_counter() - ridge_t0
    ridge_full = train_ridge_surrogate(features, targets, alpha=1e-5)
    ridge_loo_scores = score_ridge_loo(
        matrix_from_targets(targets, ridge_full.target_names),
        ridge_loo_pred,
        ridge_full.target_names,
    )

    # ------------------------------------------------------------------
    # Speedup estimate
    # Conservative: 39.6 s for 22 PUMA cases in this environment.
    # ------------------------------------------------------------------
    fv_seconds_per_case = 39.6 / 22.0
    speedup = fv_seconds_per_case / max(gpr_seconds_per_case, 1e-12)

    # ------------------------------------------------------------------
    # Build output rows
    # ------------------------------------------------------------------
    loo_pred_rows = []
    for i in range(n):
        row = {
            "case": metadata[i]["case"],
            "study": metadata[i]["study"],
            "architecture": metadata[i]["architecture"],
        }
        for t_idx, tname in enumerate(gpr_model.target_names):
            row[f"true_{tname}"] = float(y_all[i, t_idx])
            row[f"gpr_loo_mean_{tname}"] = float(gpr_loo_mean[i, t_idx])
            row[f"gpr_loo_std_{tname}"] = float(gpr_loo_std[i, t_idx])
        for t_idx, tname in enumerate(ridge_full.target_names):
            row[f"ridge_loo_{tname}"] = float(ridge_loo_pred[i, t_idx])
        loo_pred_rows.append(row)

    descriptor_rows = [{**meta, **feat} for feat, meta in zip(features, metadata)]

    # Merged score comparison: one row per target
    ridge_by_target = {r["target"]: r for r in ridge_loo_scores}
    score_comparison = []
    for gs in gpr_loo_scores:
        tname = gs["target"]
        rs = ridge_by_target.get(tname, {})
        score_comparison.append({
            "target": tname,
            "gpr_loo_mae": gs["mae"],
            "gpr_loo_rmse": gs["rmse"],
            "gpr_loo_r2": gs["r2"],
            "gpr_loo_coverage_95": gs["coverage_95"],
            "gpr_loo_mean_std": gs["mean_std"],
            "ridge_loo_mae": rs.get("ridge_loo_mae", float("nan")),
            "ridge_loo_rmse": rs.get("ridge_loo_rmse", float("nan")),
            "ridge_loo_r2": rs.get("ridge_loo_r2", float("nan")),
        })

    output = {
        "n_cases": n,
        "feature_names": gpr_model.feature_names,
        "target_names": gpr_model.target_names,
        "evaluation_protocol": "leave-one-out (LOO) cross-validation",
        "gpr": {
            "kernel": "ConstantKernel * RBF(isotropic) + WhiteKernel",
            "training_time_s": gpr_training_time,
            "inference_seconds_per_case": gpr_seconds_per_case,
            "speedup_vs_puma": speedup,
            "loo_scores": gpr_loo_scores,
        },
        "ridge": {
            "loo_time_s": ridge_loo_time,
            "loo_scores": ridge_loo_scores,
        },
        "loo_predictions": loo_pred_rows,
    }

    write_csv(descriptor_rows, RESULTS_DIR / "surrogate_microstructure_descriptors.csv")
    write_csv(score_comparison, RESULTS_DIR / "surrogate_loo_scores.csv")
    write_csv(loo_pred_rows, RESULTS_DIR / "surrogate_loo_predictions.csv")
    (RESULTS_DIR / "surrogate_training_results.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # Markdown report
    # ------------------------------------------------------------------
    report = ["# GPR surrogate: LOO cross-validation report", ""]
    report.append(
        f"Training cases: {n}  |  Features: {len(gpr_model.feature_names)}  |  "
        f"Targets: {len(gpr_model.target_names)}  |  "
        f"Evaluation: leave-one-out (analytic for GPR, brute-force for Ridge)"
    )
    report.append(f"GPR speedup vs PUMA: {speedup:.2e}x")
    report.append("")
    report.append("## LOO scores — GPR (primary model)")
    report.append("")
    report.append(
        "| Target | LOO MAE | LOO RMSE | LOO R² | 95% coverage | Mean pred. std |"
    )
    report.append("|---|---:|---:|---:|---:|---:|")
    for s in gpr_loo_scores:
        report.append(
            f"| {s['target']} "
            f"| {s['mae']:.3e} "
            f"| {s['rmse']:.3e} "
            f"| {s['r2']:.3f} "
            f"| {s['coverage_95']:.2f} "
            f"| {s['mean_std']:.3e} |"
        )
    report.append("")
    report.append("## LOO scores — Ridge (baseline)")
    report.append("")
    report.append("| Target | LOO MAE | LOO RMSE | LOO R² |")
    report.append("|---|---:|---:|---:|")
    for s in ridge_loo_scores:
        report.append(
            f"| {s['target']} "
            f"| {s['ridge_loo_mae']:.3e} "
            f"| {s['ridge_loo_rmse']:.3e} "
            f"| {s['ridge_loo_r2']:.3f} |"
        )
    (RESULTS_DIR / "surrogate_training_report.md").write_text(
        "\n".join(report), encoding="utf-8"
    )

    gpr_mean_r2 = float(np.mean([s["r2"] for s in gpr_loo_scores]))
    ridge_mean_r2 = float(np.mean([s["ridge_loo_r2"] for s in ridge_loo_scores]))
    gpr_mean_cov = float(np.mean([s["coverage_95"] for s in gpr_loo_scores]))
    print(json.dumps(
        {
            "n_cases": n,
            "speedup_vs_puma": speedup,
            "gpr_loo_mean_r2": gpr_mean_r2,
            "ridge_loo_mean_r2": ridge_mean_r2,
            "gpr_loo_mean_coverage_95": gpr_mean_cov,
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
