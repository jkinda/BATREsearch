from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from electrode_microstructures import PHASE_ACTIVE, PHASE_CBD, PHASE_PORE


TARGET_COLUMNS = [
    "D_eff_x_m2_s",
    "D_eff_y_m2_s",
    "D_eff_z_m2_s",
    "kappa_eff_x_S_m",
    "kappa_eff_y_S_m",
    "kappa_eff_z_S_m",
    "sigma_eff_x_S_m",
    "sigma_eff_y_S_m",
    "sigma_eff_z_S_m",
    "lambda_eff_x_W_m_K",
    "lambda_eff_y_W_m_K",
    "lambda_eff_z_W_m_K",
    "tortuosity_x",
    "tortuosity_y",
    "tortuosity_z",
]


PARTICLE_SIZE_CODES = {
    "fine": 0.25,
    "baseline": 0.50,
    "bimodal": 0.75,
    "coarse": 1.00,
}


def _spanning_fraction(mask: np.ndarray, axis: int) -> float:
    mask = np.asarray(mask, dtype=bool)
    total = int(mask.sum())
    if total == 0:
        return 0.0

    start = [slice(None)] * 3
    start[axis] = 0
    visited = np.zeros_like(mask, dtype=bool)
    stack = [tuple(index) for index in np.argwhere(mask[tuple(start)])]
    for index in stack:
        full = list(index)
        full.insert(axis, 0)
        visited[tuple(full)] = True

    offsets = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    shape = mask.shape
    while stack:
        current = list(stack.pop())
        if len(current) == 2:
            current.insert(axis, 0)
        i, j, k = current
        for di, dj, dk in offsets:
            ni, nj, nk = i + di, j + dj, k + dk
            if 0 <= ni < shape[0] and 0 <= nj < shape[1] and 0 <= nk < shape[2]:
                if mask[ni, nj, nk] and not visited[ni, nj, nk]:
                    visited[ni, nj, nk] = True
                    stack.append([ni, nj, nk])

    end = [slice(None)] * 3
    end[axis] = -1
    if not visited[tuple(end)].any():
        return 0.0
    return float(visited.sum() / total)


def _specific_surface_area(volume: np.ndarray) -> float:
    pore = volume == PHASE_PORE
    interface_count = 0
    for axis in range(3):
        interface_count += int(np.count_nonzero(pore != np.roll(pore, -1, axis=axis)))
    return float(interface_count / volume.size)


def _mean_chord_length(mask: np.ndarray, axis: int) -> float:
    mask = np.moveaxis(np.asarray(mask, dtype=bool), axis, 0)
    lengths = []
    for line_index in np.ndindex(mask.shape[1:]):
        line = mask[(slice(None),) + line_index]
        run = 0
        for value in line:
            if value:
                run += 1
            elif run:
                lengths.append(run)
                run = 0
        if run:
            lengths.append(run)
    return float(np.mean(lengths)) if lengths else 0.0


def extract_microstructure_descriptors(
    volume: np.ndarray,
    particle_size_label: str = "baseline",
    compression_ratio: float = 0.0,
    architecture_code: float = 0.0,
) -> dict[str, float]:
    volume = np.asarray(volume)
    pore = volume == PHASE_PORE
    active = volume == PHASE_ACTIVE
    cbd = volume == PHASE_CBD

    descriptors = {
        "porosity": float(pore.mean()),
        "active_fraction": float(active.mean()),
        "cbd_fraction": float(cbd.mean()),
        "specific_surface_area": _specific_surface_area(volume),
        "particle_size_code": PARTICLE_SIZE_CODES.get(particle_size_label, 0.50),
        "compression_ratio": float(compression_ratio),
        "architecture_code": float(architecture_code),
    }
    for direction, axis in {"x": 0, "y": 1, "z": 2}.items():
        descriptors[f"connectivity_{direction}"] = _spanning_fraction(pore, axis)
        descriptors[f"chord_length_{direction}"] = _mean_chord_length(pore, axis)
    return descriptors


@dataclass
class RidgeSurrogate:
    feature_names: list[str]
    target_names: list[str]
    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: np.ndarray
    coefficients: np.ndarray

    def predict_matrix(self, features: list[dict[str, float]]) -> np.ndarray:
        x = np.array([[row.get(name, 0.0) for name in self.feature_names] for row in features], dtype=float)
        x_scaled = (x - self.x_mean) / self.x_scale
        design = np.column_stack([np.ones(x_scaled.shape[0]), x_scaled])
        return design @ self.coefficients + self.y_mean

    def predict_one(self, features: dict[str, float]) -> dict[str, float]:
        prediction = self.predict_matrix([features])[0]
        return {name: float(value) for name, value in zip(self.target_names, prediction)}


def train_ridge_surrogate(
    features: list[dict[str, float]],
    targets: list[dict[str, float]],
    alpha: float = 1e-6,
) -> RidgeSurrogate:
    feature_names = sorted({key for row in features for key in row})
    target_names = sorted({key for row in targets for key in row})

    x = np.array([[row.get(name, 0.0) for name in feature_names] for row in features], dtype=float)
    y = np.array([[row.get(name, math.nan) for name in target_names] for row in targets], dtype=float)
    if np.isnan(y).any():
        raise ValueError("Targets contain missing values")

    x_mean = x.mean(axis=0)
    x_scale = x.std(axis=0)
    x_scale[x_scale == 0] = 1.0
    y_mean = y.mean(axis=0)

    x_scaled = (x - x_mean) / x_scale
    design = np.column_stack([np.ones(x_scaled.shape[0]), x_scaled])
    regularization = alpha * np.eye(design.shape[1])
    regularization[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + regularization, design.T @ (y - y_mean))

    return RidgeSurrogate(feature_names, target_names, x_mean, x_scale, y_mean, coefficients)


def score_predictions(y_true: np.ndarray, y_pred: np.ndarray, target_names: list[str]) -> list[dict[str, float | str]]:
    rows = []
    for index, target in enumerate(target_names):
        true = y_true[:, index]
        pred = y_pred[:, index]
        mae = float(np.mean(np.abs(pred - true)))
        rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
        denom = np.sum((true - np.mean(true)) ** 2)
        r2 = float(1.0 - np.sum((true - pred) ** 2) / denom) if denom > 0 else 0.0
        rows.append({"target": target, "mae": mae, "rmse": rmse, "r2": r2})
    return rows


def timed_prediction(model: RidgeSurrogate, features: list[dict[str, float]]) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    prediction = model.predict_matrix(features)
    elapsed = time.perf_counter() - start
    return prediction, elapsed


# ---------------------------------------------------------------------------
# Gaussian Process Regression surrogate (requires scikit-learn)
# ---------------------------------------------------------------------------

def _require_sklearn() -> None:
    """Raise a clear ImportError if scikit-learn is not installed."""
    try:
        import sklearn  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required for the GPR surrogate. "
            "Install it with: pip install scikit-learn"
        ) from exc


@dataclass
class GaussianProcessSurrogate:
    """Multi-output GPR surrogate: one GaussianProcessRegressor per target.

    The ``models`` list stores one fitted sklearn GaussianProcessRegressor
    per target (in the same order as ``target_names``).  Inputs are
    standardised externally using ``x_mean`` and ``x_scale``; sklearn's
    ``normalize_y=True`` handles per-target output centering internally.
    """

    feature_names: list[str]
    target_names: list[str]
    x_mean: np.ndarray
    x_scale: np.ndarray
    models: list[Any]  # list[GaussianProcessRegressor], one per target

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _scaled_x(self, features: list[dict[str, float]]) -> np.ndarray:
        x = np.array(
            [[row.get(name, 0.0) for name in self.feature_names] for row in features],
            dtype=float,
        )
        return (x - self.x_mean) / self.x_scale

    def predict_matrix(self, features: list[dict[str, float]]) -> np.ndarray:
        """Return mean predictions as an (n_samples, n_targets) array."""
        mean, _ = self.predict_with_uncertainty(features)
        return mean

    def predict_with_uncertainty(
        self, features: list[dict[str, float]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, std) each shaped (n_samples, n_targets)."""
        x_scaled = self._scaled_x(features)
        means, stds = [], []
        for gpr in self.models:
            mu, sigma = gpr.predict(x_scaled, return_std=True)
            means.append(mu)
            stds.append(sigma)
        return np.column_stack(means), np.column_stack(stds)

    def predict_one(self, features: dict[str, float]) -> dict[str, float]:
        mean, _ = self.predict_with_uncertainty([features])
        return {name: float(v) for name, v in zip(self.target_names, mean[0])}

    def predict_one_with_uncertainty(
        self, features: dict[str, float]
    ) -> tuple[dict[str, float], dict[str, float]]:
        mean, std = self.predict_with_uncertainty([features])
        return (
            {name: float(v) for name, v in zip(self.target_names, mean[0])},
            {name: float(v) for name, v in zip(self.target_names, std[0])},
        )


def train_gpr_surrogate(
    features: list[dict[str, float]],
    targets: list[dict[str, float]],
    n_restarts_optimizer: int = 5,
    alpha: float = 1e-6,
) -> GaussianProcessSurrogate:
    """Train a GPR surrogate with one GaussianProcessRegressor per target.

    Kernel: ConstantKernel * RBF(ARD) + WhiteKernel.
    - ``ConstantKernel * RBF`` models the smooth latent property surface.
    - ``WhiteKernel`` absorbs residual noise / micro-structural stochasticity.
    - ARD (one length-scale per feature) captures that porosity and
      tortuosity have very different sensitivities to each descriptor.
    - ``normalize_y=True`` in each GPR handles per-target output scaling.
    - ``n_restarts_optimizer`` multi-start L-BFGS-B avoids poor local optima.

    Parameters
    ----------
    features:
        List of feature dicts (output of extract_microstructure_descriptors).
    targets:
        List of target dicts keyed by TARGET_COLUMNS entries.
    n_restarts_optimizer:
        Kernel hyperparameter restarts for each per-target GPR.
    alpha:
        Diagonal noise added for numerical stability of the Cholesky solve.

    Returns
    -------
    GaussianProcessSurrogate with fitted models ready for prediction.
    """
    _require_sklearn()
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

    feature_names = sorted({key for row in features for key in row})
    target_names = sorted({key for row in targets for key in row})

    x = np.array(
        [[row.get(name, 0.0) for name in feature_names] for row in features],
        dtype=float,
    )
    y = np.array(
        [[row.get(name, math.nan) for name in target_names] for row in targets],
        dtype=float,
    )
    if np.isnan(y).any():
        raise ValueError("Targets contain missing values")

    x_mean = x.mean(axis=0)
    x_scale = x.std(axis=0)
    x_scale[x_scale == 0] = 1.0
    x_scaled = (x - x_mean) / x_scale

    n_features = len(feature_names)
    models = []
    for target_index, target_name in enumerate(target_names):
        # ARD RBF (one length-scale per feature) + WhiteKernel.
        # ARD allows the GPR to learn that porosity matters much more than
        # thickness for D_eff, etc.  Safe at n >= 50; default to n_features
        # initial length-scales of 1.0 (after standardisation).
        kernel = (
            ConstantKernel(1.0, constant_value_bounds=(1e-3, 1e3))
            * RBF(length_scale=np.ones(n_features), length_scale_bounds=(1e-2, 10.0))
            + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1.0))
        )
        gpr = GaussianProcessRegressor(
            kernel=kernel,
            alpha=alpha,
            n_restarts_optimizer=n_restarts_optimizer,
            normalize_y=True,  # per-target zero-mean, unit-variance scaling
        )
        gpr.fit(x_scaled, y[:, target_index])
        models.append(gpr)
        print(f"  GPR [{target_index + 1:02d}/{len(target_names)}] {target_name}: "
              f"LML = {gpr.log_marginal_likelihood_value_:.3f}")

    return GaussianProcessSurrogate(feature_names, target_names, x_mean, x_scale, models)


def timed_prediction_with_uncertainty(
    model: GaussianProcessSurrogate,
    features: list[dict[str, float]],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run ``predict_with_uncertainty`` and return (mean, std, elapsed_seconds)."""
    start = time.perf_counter()
    mean, std = model.predict_with_uncertainty(features)
    elapsed = time.perf_counter() - start
    return mean, std, elapsed


def score_predictions_with_uncertainty(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: np.ndarray,
    target_names: list[str],
) -> list[dict]:
    """Extended scoring that adds 95% coverage probability and mean predictive std.

    Parameters
    ----------
    y_true:  (n_test, n_targets) ground-truth array.
    y_pred:  (n_test, n_targets) predicted mean array.
    y_std:   (n_test, n_targets) predicted std (sigma) array from GPR.
    target_names: column labels.

    Returns
    -------
    List of dicts with keys: target, mae, rmse, r2, coverage_95, mean_std,
    mean_relative_std.
    """
    rows = []
    for idx, target in enumerate(target_names):
        true = y_true[:, idx]
        pred = y_pred[:, idx]
        std = y_std[:, idx]

        mae = float(np.mean(np.abs(pred - true)))
        rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
        denom = float(np.sum((true - np.mean(true)) ** 2))
        r2 = float(1.0 - np.sum((true - pred) ** 2) / denom) if denom > 0 else 0.0

        # Empirical coverage of the 95% predictive interval [mu - 1.96*sigma, mu + 1.96*sigma]
        in_interval = (true >= pred - 1.96 * std) & (true <= pred + 1.96 * std)
        coverage_95 = float(np.mean(in_interval))

        mean_std = float(np.mean(std))
        mean_relative_std = float(np.mean(std / (np.abs(pred) + 1e-30)))

        rows.append({
            "target": target,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "coverage_95": coverage_95,
            "mean_std": mean_std,
            "mean_relative_std": mean_relative_std,
        })
    return rows


def analytic_loo_gpr_surrogate(
    model: GaussianProcessSurrogate,
    features: list[dict[str, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute analytic leave-one-out (LOO) predictions for a fitted GPR surrogate.

    Uses the closed-form LOO formula from Rasmussen & Williams (2006), §5.4.2
    (Equations 5.12 and 5.13).  No re-fitting is required; all computations are
    derived from the single full-data Cholesky factorisation already stored in
    ``model.models``.

    For each training sample i, the LOO predictive mean and standard deviation
    are (in the normalized output space):

        mu_{-i}    = y_i - alpha_i / [K^{-1}]_{ii}
        sigma_{-i} = 1 / sqrt([K^{-1}]_{ii})

    where ``alpha_`` = K^{-1} y_norm and K = L L^T (Cholesky stored as ``L_``).

    Parameters
    ----------
    model:
        A fitted GaussianProcessSurrogate (returned by train_gpr_surrogate).
    features:
        The same training feature dicts that were passed to train_gpr_surrogate.

    Returns
    -------
    loo_mean : ndarray of shape (n_train, n_targets)
        LOO predicted means in the original (un-normalised) target space.
    loo_std : ndarray of shape (n_train, n_targets)
        LOO predicted standard deviations in the original target space.
    """
    from scipy.linalg import solve_triangular

    x_scaled = model._scaled_x(features)  # (n, p) standardised inputs
    n = x_scaled.shape[0]

    all_means = []
    all_stds = []

    for gpr in model.models:
        L = gpr.L_            # (n, n) lower-triangular Cholesky of K_total
        alpha_vec = gpr.alpha_  # (n,) = K_total^{-1} @ y_norm

        # --- y_norm recovery: y_norm = K_total @ alpha_vec = L L^T alpha_vec ---
        y_norm = L @ (L.T @ alpha_vec)  # (n,)

        # --- diagonal of K_total^{-1} via Cholesky inverse ---
        # K_total^{-1} = L^{-T} L^{-1}; diag = col-wise sum of squares of L^{-1}
        L_inv = solve_triangular(L, np.eye(n), lower=True)  # L^{-1}
        K_inv_diag = np.sum(L_inv ** 2, axis=0)             # (n,)

        # --- LOO predictions in normalised space ---
        loo_mean_norm = y_norm - alpha_vec / K_inv_diag                # (n,)
        loo_std_norm = np.sqrt(np.maximum(1.0 / K_inv_diag, 0.0))     # (n,)

        # --- back-transform to original scale (sklearn normalize_y internals) ---
        y_mean = float(gpr._y_train_mean)
        y_std = float(gpr._y_train_std)

        all_means.append(y_mean + y_std * loo_mean_norm)
        all_stds.append(abs(y_std) * loo_std_norm)

    return np.column_stack(all_means), np.column_stack(all_stds)

