import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from battery_model_coupling import simulate_rate_response


def test_poorer_transport_increases_polarization_and_heat():
    strong = {
        "porosity": 0.34,
        "D_eff_z_m2_s": 5.0e-11,
        "kappa_eff_z_S_m": 0.20,
        "sigma_eff_z_S_m": 2.0,
        "lambda_eff_z_W_m_K": 1.2,
        "tortuosity_z": 2.0,
    }
    weak = {
        "porosity": 0.34,
        "D_eff_z_m2_s": 5.0e-12,
        "kappa_eff_z_S_m": 0.02,
        "sigma_eff_z_S_m": 0.2,
        "lambda_eff_z_W_m_K": 1.0,
        "tortuosity_z": 20.0,
    }

    strong_result = simulate_rate_response(strong, c_rate=2.0)
    weak_result = simulate_rate_response(weak, c_rate=2.0)

    assert weak_result["voltage_loss_V"] > strong_result["voltage_loss_V"]
    assert weak_result["concentration_polarization"] > strong_result["concentration_polarization"]
    assert weak_result["heat_generation_W_m2"] > strong_result["heat_generation_W_m2"]
    assert weak_result["terminal_voltage_V"] < strong_result["terminal_voltage_V"]


if __name__ == "__main__":
    test_poorer_transport_increases_polarization_and_heat()
