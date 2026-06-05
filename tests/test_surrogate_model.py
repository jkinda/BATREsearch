import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from electrode_microstructures import generate_random_particle_electrode
from surrogate_effective_properties import extract_microstructure_descriptors, train_ridge_surrogate


def test_descriptor_extraction_includes_required_microstructure_features():
    volume = generate_random_particle_electrode(size=(16, 16, 16), seed=8)
    descriptors = extract_microstructure_descriptors(volume, particle_size_label="baseline")

    required = {
        "porosity",
        "active_fraction",
        "cbd_fraction",
        "connectivity_x",
        "connectivity_y",
        "connectivity_z",
        "specific_surface_area",
        "chord_length_x",
        "chord_length_y",
        "chord_length_z",
        "particle_size_code",
    }

    assert required <= set(descriptors)
    assert 0.0 <= descriptors["porosity"] <= 1.0
    assert descriptors["specific_surface_area"] > 0.0


def test_ridge_surrogate_predicts_effective_tensor_targets():
    features = [
        {"porosity": 0.30, "cbd_fraction": 0.10, "connectivity_z": 0.80},
        {"porosity": 0.40, "cbd_fraction": 0.10, "connectivity_z": 0.90},
        {"porosity": 0.35, "cbd_fraction": 0.20, "connectivity_z": 0.85},
        {"porosity": 0.45, "cbd_fraction": 0.20, "connectivity_z": 0.95},
    ]
    targets = [
        {"D_eff_z_m2_s": 1.0e-11, "sigma_eff_z_S_m": 0.2},
        {"D_eff_z_m2_s": 2.0e-11, "sigma_eff_z_S_m": 0.3},
        {"D_eff_z_m2_s": 1.5e-11, "sigma_eff_z_S_m": 1.0},
        {"D_eff_z_m2_s": 2.5e-11, "sigma_eff_z_S_m": 1.2},
    ]

    model = train_ridge_surrogate(features, targets, alpha=1e-8)
    prediction = model.predict_one(features[0])

    assert set(prediction) == {"D_eff_z_m2_s", "sigma_eff_z_S_m"}
    assert np.isfinite(prediction["D_eff_z_m2_s"])
    assert np.isfinite(prediction["sigma_eff_z_S_m"])


if __name__ == "__main__":
    test_descriptor_extraction_includes_required_microstructure_features()
    test_ridge_surrogate_predicts_effective_tensor_targets()
