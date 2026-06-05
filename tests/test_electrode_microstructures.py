import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from electrode_microstructures import (
    PHASE_ACTIVE,
    PHASE_CBD,
    PHASE_PORE,
    generate_calendered_electrode,
    generate_graded_porosity_electrode,
    generate_random_particle_electrode,
    phase_fractions,
    porosity_profile,
)


def test_random_particle_electrode_has_explicit_three_phase_structure():
    volume = generate_random_particle_electrode(size=(24, 24, 24), seed=3)
    phases = set(np.unique(volume))

    assert phases == {PHASE_PORE, PHASE_ACTIVE, PHASE_CBD}

    fractions = phase_fractions(volume)
    assert 0.25 <= fractions["pore"] <= 0.45
    assert 0.40 <= fractions["active"] <= 0.65
    assert 0.05 <= fractions["cbd"] <= 0.20


def test_calendered_electrode_reduces_porosity_and_creates_z_anisotropy():
    base = generate_random_particle_electrode(size=(24, 24, 24), seed=4)
    compressed = generate_calendered_electrode(base, compression_ratio=0.25, seed=4)

    base_fractions = phase_fractions(base)
    compressed_fractions = phase_fractions(compressed)

    assert compressed_fractions["pore"] < base_fractions["pore"]
    assert compressed_fractions["active"] > base_fractions["active"]

    z_profile = porosity_profile(compressed, axis=2)
    assert float(np.std(z_profile)) > 0.01


def test_graded_porosity_electrode_has_through_thickness_gradient():
    volume = generate_graded_porosity_electrode(
        size=(24, 24, 24),
        porosity_inlet=0.45,
        porosity_outlet=0.25,
        seed=5,
    )

    profile = porosity_profile(volume, axis=2)
    assert profile[0] > profile[-1]
    assert profile[0] - profile[-1] > 0.10

    phases = set(np.unique(volume))
    assert phases == {PHASE_PORE, PHASE_ACTIVE, PHASE_CBD}


if __name__ == "__main__":
    test_random_particle_electrode_has_explicit_three_phase_structure()
    test_calendered_electrode_reduces_porosity_and_creates_z_anisotropy()
    test_graded_porosity_electrode_has_through_thickness_gradient()
