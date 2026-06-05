# Uncertainty and RVE analysis

## Multi-seed 95% confidence intervals

| Class | n ok / n | D_eff,z mean | D_eff,z 95% CI | tau_z mean | tau_z 95% CI | sigma_z mean | sigma_z 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| random_particle_packing | 5/5 | 3.768e-11 | 1.753e-11 | 3.694 | 3.137 | 0.554 | 0.273 |
| calendered_compressed | 5/5 | 2.378e-11 | 1.248e-11 | 5.108 | 4.064 | 0.706 | 0.308 |
| graded_porosity | 5/5 | 2.396e-11 | 2.831e-12 | 3.866 | 0.532 | 0.062 | 0.003 |

## RVE threshold

RVE threshold is the smallest tested cubic edge length whose D_eff,z coefficient of variation is <= 0.25.

| Class | RVE threshold [voxels] |
|---|---:|
| graded_porosity | 18 |
| random_particle_packing | not reached |