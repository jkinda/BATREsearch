from __future__ import annotations

import math


FARADAY = 96485.33212
GAS_CONSTANT = 8.314462618
TEMPERATURE_K = 298.15


def bruggeman_effective_properties(
    porosity: float,
    bulk_diffusivity: float = 2.6e-10,
    bulk_ionic_conductivity: float = 1.0,
    solid_conductivity: float = 1.0,
    thermal_conductivity: float = 1.2,
    exponent: float = 1.5,
) -> dict[str, float]:
    """Return scalar Bruggeman-style through-thickness properties."""
    factor = porosity**exponent
    return {
        "porosity": porosity,
        "D_eff_z_m2_s": bulk_diffusivity * factor,
        "kappa_eff_z_S_m": bulk_ionic_conductivity * factor,
        "sigma_eff_z_S_m": solid_conductivity,
        "lambda_eff_z_W_m_K": thermal_conductivity,
        "tortuosity_z": porosity / factor if factor > 0 else math.inf,
    }


def simulate_rate_response(
    properties: dict[str, float],
    c_rate: float,
    electrode_thickness_m: float = 75e-6,
    areal_capacity_Ah_m2: float = 35.0,
    ocv_V: float = 3.75,
    charge_transfer_resistance_ohm_m2: float = 2.5e-4,
    electrolyte_concentration_mol_m3: float = 1000.0,
) -> dict[str, float]:
    """Reduced through-thickness battery response from homogenized properties.

    This is a transparent SPMe/P2D-style coupling layer, not a full electrochemical
    solver. It converts effective electrode properties into first-order voltage
    losses and heat-generation indicators under a specified C-rate.
    """
    current_density_A_m2 = c_rate * areal_capacity_Ah_m2
    kappa_eff = max(float(properties["kappa_eff_z_S_m"]), 1e-12)
    sigma_eff = max(float(properties["sigma_eff_z_S_m"]), 1e-12)
    D_eff = max(float(properties["D_eff_z_m2_s"]), 1e-20)
    lambda_eff = max(float(properties["lambda_eff_z_W_m_K"]), 1e-12)

    electrolyte_ohmic_loss = current_density_A_m2 * electrode_thickness_m / kappa_eff
    solid_ohmic_loss = current_density_A_m2 * electrode_thickness_m / sigma_eff
    kinetic_loss = current_density_A_m2 * charge_transfer_resistance_ohm_m2

    diffusion_time_s = electrode_thickness_m**2 / D_eff
    discharge_time_s = 3600.0 / max(c_rate, 1e-12)
    concentration_polarization = diffusion_time_s / discharge_time_s
    concentration_loss = (2.0 * GAS_CONSTANT * TEMPERATURE_K / FARADAY) * math.log1p(
        concentration_polarization
    )

    voltage_loss = electrolyte_ohmic_loss + solid_ohmic_loss + kinetic_loss + concentration_loss
    terminal_voltage = max(0.0, ocv_V - voltage_loss)

    heat_generation_W_m2 = current_density_A_m2 * (
        electrolyte_ohmic_loss + solid_ohmic_loss + kinetic_loss
    )
    estimated_delta_T_K = heat_generation_W_m2 * electrode_thickness_m / lambda_eff

    limiting_current_A_m2 = (
        FARADAY * D_eff * electrolyte_concentration_mol_m3 / electrode_thickness_m
    )
    limiting_c_rate = limiting_current_A_m2 / areal_capacity_Ah_m2

    return {
        "c_rate": c_rate,
        "current_density_A_m2": current_density_A_m2,
        "terminal_voltage_V": terminal_voltage,
        "voltage_loss_V": voltage_loss,
        "electrolyte_ohmic_loss_V": electrolyte_ohmic_loss,
        "solid_ohmic_loss_V": solid_ohmic_loss,
        "kinetic_loss_V": kinetic_loss,
        "concentration_loss_V": concentration_loss,
        "concentration_polarization": concentration_polarization,
        "diffusion_time_s": diffusion_time_s,
        "heat_generation_W_m2": heat_generation_W_m2,
        "estimated_delta_T_K": estimated_delta_T_K,
        "limiting_c_rate": limiting_c_rate,
    }


def compare_puma_to_bruggeman(
    puma_properties: dict[str, float],
    c_rates=(0.5, 1.0, 2.0, 4.0),
) -> list[dict[str, float | str]]:
    """Compare PUMA-derived z properties to Bruggeman-corrected properties."""
    bruggeman_properties = bruggeman_effective_properties(
        porosity=float(puma_properties["porosity"]),
        solid_conductivity=max(float(puma_properties["sigma_eff_z_S_m"]), 1e-12),
        thermal_conductivity=float(puma_properties["lambda_eff_z_W_m_K"]),
    )

    rows = []
    for model_name, properties in [
        ("PUMA tensor z", puma_properties),
        ("Bruggeman scalar", bruggeman_properties),
    ]:
        for c_rate in c_rates:
            row = simulate_rate_response(properties, c_rate)
            row["model"] = model_name
            row["porosity"] = properties["porosity"]
            row["D_eff_z_m2_s"] = properties["D_eff_z_m2_s"]
            row["kappa_eff_z_S_m"] = properties["kappa_eff_z_S_m"]
            row["sigma_eff_z_S_m"] = properties["sigma_eff_z_S_m"]
            row["lambda_eff_z_W_m_K"] = properties["lambda_eff_z_W_m_K"]
            row["tortuosity_z"] = properties["tortuosity_z"]
            rows.append(row)
    return rows

