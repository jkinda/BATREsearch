# Battery finite-volume homogenization results

Source notebook: `Multiscale_homogenization_composites.ipynb`

Solver backend: `pumapy_finite_volume`

## Phase Fractions

| Phase | Volume fraction |
|---|---:|
| electrolyte-filled pore | 0.340000 |
| active material | 0.540000 |
| carbon-binder domain | 0.120000 |

Notebook porosity: `0.340000`  
PUMA porosity check: `0.340000`

## Directional Results

| Direction | Connected pore fraction | Tortuosity | D_eff [m2/s] | kappa_eff [S/m] | sigma_eff [S/m] | lambda_eff [W/m/K] |
|---|---:|---:|---:|---:|---:|---:|
| x | 0.969118 | 5.823901 | 1.517883e-11 | 5.838011e-02 | 5.220705e-02 | 1.162232e+00 |
| y | 0.973162 | 6.399589 | 1.381339e-11 | 5.312841e-02 | 5.114557e-02 | 1.160000e+00 |
| z | 0.976103 | 4.368593 | 2.023535e-11 | 7.782827e-02 | 6.783263e-02 | 1.199897e+00 |

## Through-Thickness Inputs

Use the `z` direction as the first set of inputs for a 1D porous-electrode or SPMe/P2D model:

| Parameter | Value |
|---|---:|
| porosity | 0.340000 |
| connected pore fraction | 0.976103 |
| tortuosity_z | 4.368593 |
| D_eff_z [m2/s] | 2.023535e-11 |
| kappa_eff_z [S/m] | 7.782827e-02 |
| sigma_eff_z [S/m] | 6.783263e-02 |
| lambda_eff_z [W/m/K] | 1.199897e+00 |

## Anisotropy

| Quantity | max/min ratio |
|---|---:|
| D_eff | 1.464909 |
| kappa_eff | 1.464909 |
| sigma_eff | 1.326266 |
| lambda_eff | 1.034394 |
| tortuosity | 1.464909 |
