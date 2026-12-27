from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


PHASE_PORE = 0
PHASE_ACTIVE = 1
PHASE_CBD = 2


@dataclass(frozen=True)
class ElectrodeSpec:
    name: str
    description: str
    volume: np.ndarray


def phase_fractions(volume: np.ndarray) -> dict[str, float]:
    total = volume.size
    return {
        "pore": float(np.count_nonzero(volume == PHASE_PORE) / total),
        "active": float(np.count_nonzero(volume == PHASE_ACTIVE) / total),
        "cbd": float(np.count_nonzero(volume == PHASE_CBD) / total),
    }


def porosity_profile(volume: np.ndarray, axis: int = 2) -> np.ndarray:
    return np.mean(volume == PHASE_PORE, axis=tuple(i for i in range(volume.ndim) if i != axis))


def _smooth(field: np.ndarray, steps: int = 3, z_bias: float = 0.0) -> np.ndarray:
    for _ in range(steps):
        field = (
            0.42 * field
            + 0.09 * (np.roll(field, 1, axis=0) + np.roll(field, -1, axis=0))
            + 0.09 * (np.roll(field, 1, axis=1) + np.roll(field, -1, axis=1))
            + (0.155 + z_bias) * np.roll(field, 1, axis=2)
            + (0.155 - z_bias) * np.roll(field, -1, axis=2)
        )
    return field


def _phase_from_score(score: np.ndarray, porosity: float, cbd_fraction: float) -> np.ndarray:
    if porosity + cbd_fraction >= 0.95:
        raise ValueError("porosity + cbd_fraction leaves too little active material")

    pore_cut = np.quantile(score, porosity)
    cbd_cut = np.quantile(score, porosity + cbd_fraction)

    volume = np.full(score.shape, PHASE_ACTIVE, dtype=np.uint16)
    volume[score <= pore_cut] = PHASE_PORE
    volume[(score > pore_cut) & (score <= cbd_cut)] = PHASE_CBD
    return volume


def generate_random_particle_electrode(
    size: tuple[int, int, int] = (32, 32, 32),
    porosity: float = 0.34,
    cbd_fraction: float = 0.12,
    particle_count: int = 55,
    radius_range: tuple[float, float] = (2.2, 5.2),
    seed: int = 1,
) -> np.ndarray:
    """Generate a particle-packing surrogate with explicit pore, active, and CBD phases.

    Active particles are represented by overlapping distance fields from random sphere
    centers. The final phase fractions are enforced by thresholding a morphology score,
    which makes the generator robust for small computational domains.
    """
    rng = np.random.default_rng(seed)
    coords = np.indices(size).astype(float)
    score = np.zeros(size, dtype=float)

    for _ in range(particle_count):
        center = np.array([rng.uniform(0, dim - 1) for dim in size])
        radius = rng.uniform(*radius_range)
        distance2 = 0.0
        for axis, dim in enumerate(size):
            delta = np.abs(coords[axis] - center[axis])
            delta = np.minimum(delta, dim - delta)
            distance2 += delta**2
        score += np.exp(-distance2 / (2.0 * radius**2))

    # Carbon-binder is encouraged near active-particle surfaces by adding a
    # secondary roughness field before thresholding.
    roughness = _smooth(rng.normal(size=size), steps=2)
    morphology_score = score + 0.22 * roughness
    return _phase_from_score(morphology_score, porosity=porosity, cbd_fraction=cbd_fraction)


def generate_calendered_electrode(
    base_volume: np.ndarray,
    compression_ratio: float = 0.25,
    seed: int = 1,
) -> np.ndarray:
    """Compress pore space and increase solid contact to mimic calendering.

    The routine keeps the array size fixed. It preferentially converts pores near
    active/CBD material into active material, with stronger conversion near the
    compressed current-collector side to introduce through-thickness anisotropy.
    """
    if not 0.0 <= compression_ratio < 0.65:
        raise ValueError("compression_ratio must be in [0, 0.65)")

    rng = np.random.default_rng(seed)
    volume = np.array(base_volume, copy=True)
    pore_mask = volume == PHASE_PORE
    z = np.linspace(0.0, 1.0, volume.shape[2])[None, None, :]

    solid_neighbors = np.zeros(volume.shape, dtype=float)
    solid = volume != PHASE_PORE
    for axis in range(3):
        solid_neighbors += np.roll(solid, 1, axis=axis)
        solid_neighbors += np.roll(solid, -1, axis=axis)
    solid_neighbors /= 6.0

    conversion_probability = compression_ratio * (0.35 + 0.65 * solid_neighbors) * (0.65 + 0.70 * z)
    converted = pore_mask & (rng.random(volume.shape) < conversion_probability)
    volume[converted] = PHASE_ACTIVE

    # Binder-rich contact zones are generated at a smaller rate.
    pore_mask = volume == PHASE_PORE
    cbd_probability = 0.25 * compression_ratio * (0.50 + solid_neighbors)
    cbd_converted = pore_mask & (rng.random(volume.shape) < cbd_probability)
    volume[cbd_converted] = PHASE_CBD
    return volume.astype(np.uint16)


def generate_graded_porosity_electrode(
    size: tuple[int, int, int] = (32, 32, 32),
    porosity_inlet: float = 0.45,
    porosity_outlet: float = 0.25,
    cbd_fraction: float = 0.12,
    seed: int = 1,
) -> np.ndarray:
    """Generate an electrode with a prescribed z-direction porosity gradient."""
    if not 0.05 <= min(porosity_inlet, porosity_outlet) <= 0.75:
        raise ValueError("porosity values must be realistic fractions")

    rng = np.random.default_rng(seed)
    field = _smooth(rng.normal(size=size), steps=4, z_bias=0.025)
    volume = np.empty(size, dtype=np.uint16)

    for k in range(size[2]):
        t = k / max(1, size[2] - 1)
        local_porosity = (1.0 - t) * porosity_inlet + t * porosity_outlet
        local_cbd = min(cbd_fraction, 0.90 - local_porosity)
        volume[:, :, k] = _phase_from_score(
            field[:, :, k],
            porosity=local_porosity,
            cbd_fraction=local_cbd,
        )

    return volume


def build_realistic_electrode_classes(
    size: tuple[int, int, int] = (20, 20, 20),
    seed: int = 11,
) -> list[ElectrodeSpec]:
    random_packing = generate_random_particle_electrode(size=size, seed=seed)
    calendered = generate_calendered_electrode(random_packing, compression_ratio=0.25, seed=seed + 1)
    graded = generate_graded_porosity_electrode(size=size, seed=seed + 2)

    return [
        ElectrodeSpec(
            name="random_particle_packing",
            description="Random active-particle packing surrogate with explicit CBD and pore phases.",
            volume=random_packing,
        ),
        ElectrodeSpec(
            name="calendered_compressed",
            description="Compressed electrode surrogate with reduced pore fraction and z-direction heterogeneity.",
            volume=calendered,
        ),
        ElectrodeSpec(
            name="graded_porosity",
            description="Through-thickness graded porosity electrode with explicit active, pore, and CBD phases.",
            volume=graded,
        ),
    ]
