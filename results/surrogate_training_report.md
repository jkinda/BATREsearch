# GPR surrogate: LOO cross-validation report

Training cases: 22  |  Features: 13  |  Targets: 15  |  Evaluation: leave-one-out (analytic for GPR, brute-force for Ridge)
GPR speedup vs PUMA: 4.34e+03x

## LOO scores — GPR (primary model)

| Target | LOO MAE | LOO RMSE | LOO R² | 95% coverage | Mean pred. std |
|---|---:|---:|---:|---:|---:|
| D_eff_x_m2_s | 1.172e-11 | 1.533e-11 | 0.355 | 0.95 | 1.529e-11 |
| D_eff_y_m2_s | 9.249e-12 | 1.122e-11 | 0.748 | 0.95 | 1.237e-11 |
| D_eff_z_m2_s | 1.103e-11 | 1.406e-11 | 0.685 | 0.95 | 1.555e-11 |
| kappa_eff_x_S_m | 3.727e-02 | 4.854e-02 | 0.563 | 0.95 | 5.356e-02 |
| kappa_eff_y_S_m | 3.557e-02 | 4.314e-02 | 0.748 | 0.95 | 4.756e-02 |
| kappa_eff_z_S_m | 4.244e-02 | 5.409e-02 | 0.685 | 0.95 | 5.982e-02 |
| lambda_eff_x_W_m_K | 6.889e-02 | 8.236e-02 | 0.619 | 0.95 | 7.739e-02 |
| lambda_eff_y_W_m_K | 6.719e-02 | 7.955e-02 | 0.569 | 1.00 | 7.493e-02 |
| lambda_eff_z_W_m_K | 5.836e-02 | 7.202e-02 | 0.612 | 0.95 | 7.682e-02 |
| sigma_eff_x_S_m | 5.648e-01 | 7.669e-01 | 0.328 | 0.95 | 7.238e-01 |
| sigma_eff_y_S_m | 7.589e-01 | 1.111e+00 | 0.565 | 0.95 | 8.043e-01 |
| sigma_eff_z_S_m | 1.479e+00 | 3.162e+00 | 0.155 | 0.95 | 1.714e+00 |
| tortuosity_x | 1.890e+05 | 3.224e+05 | 0.354 | 0.95 | 3.428e+05 |
| tortuosity_y | 6.012e+04 | 1.193e+05 | 0.687 | 0.95 | 1.245e+05 |
| tortuosity_z | 3.727e+05 | 9.626e+05 | 0.220 | 0.95 | 4.849e+05 |

## LOO scores — Ridge (baseline)

| Target | LOO MAE | LOO RMSE | LOO R² |
|---|---:|---:|---:|
| D_eff_x_m2_s | 1.693e-11 | 2.324e-11 | -0.481 |
| D_eff_y_m2_s | 9.745e-12 | 1.335e-11 | 0.643 |
| D_eff_z_m2_s | 1.600e-11 | 1.908e-11 | 0.420 |
| kappa_eff_x_S_m | 6.511e-02 | 8.938e-02 | -0.481 |
| kappa_eff_y_S_m | 3.748e-02 | 5.134e-02 | 0.643 |
| kappa_eff_z_S_m | 6.155e-02 | 7.340e-02 | 0.420 |
| lambda_eff_x_W_m_K | 9.702e-02 | 1.150e-01 | 0.258 |
| lambda_eff_y_W_m_K | 7.106e-02 | 9.200e-02 | 0.424 |
| lambda_eff_z_W_m_K | 1.111e-01 | 2.490e-01 | -3.639 |
| sigma_eff_x_S_m | 1.054e+00 | 1.332e+00 | -1.028 |
| sigma_eff_y_S_m | 1.121e+00 | 1.337e+00 | 0.370 |
| sigma_eff_z_S_m | 2.862e+00 | 4.148e+00 | -0.454 |
| tortuosity_x | 4.015e+05 | 5.105e+05 | -0.620 |
| tortuosity_y | 1.809e+05 | 3.037e+05 | -1.029 |
| tortuosity_z | 1.248e+06 | 1.755e+06 | -1.592 |