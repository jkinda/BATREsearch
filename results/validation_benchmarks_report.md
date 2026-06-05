# Validation and benchmarking report

## Bruggeman and Literature Envelope Checks

| Case | Porosity | tau_z | tau_Bruggeman | tau/tau_Bruggeman | tau in 2.5-30 range | sigma_z [S/m] | sigma in 1e-2-1e2 S/m envelope |
|---|---:|---:|---:|---:|---:|---:|---:|
| random_particle_packing | 0.340 | 3.289 | 1.715 | 1.918 | True | 0.985 | True |
| calendered_compressed | 0.294 | 4.394 | 1.844 | 2.383 | True | 1.086 | True |
| graded_porosity | 0.350 | 4.173 | 1.690 | 2.469 | True | 0.063 | True |
| nrel_nmc_1_uncal_with_cbd_w001_center_crop_32 | 0.521 | 1.654 | 1.386 | 1.193 | False | 0.937 | True |

## Calendering Trend Check

| Trend | Result |
|---|---:|
| Lower porosity after calendering | True |
| Higher tortuosity after calendering | True |
| Higher electronic conductivity after calendering | True |

Random packing: porosity=0.340, tau_z=3.289, sigma_z=0.985 S/m.

Calendered: porosity=0.294, tau_z=4.394, sigma_z=1.086 S/m.

## Published Geometry Benchmark

Source: NREL/NLR Battery Microstructure Library, NMC 1-UNCAL ternary segmented volume with CBD morphology omega=0.01.

Full volume shape: (252, 252, 252); center crop shape: (32, 32, 32).

Crop phase fractions: pore=0.521, active=0.353, CBD=0.126.

PUMA center-crop benchmark: tau_z=1.654, D_eff_z=8.190e-11 m2/s, kappa_eff_z=3.150e-01 S/m, sigma_eff_z=9.367e-01 S/m.
