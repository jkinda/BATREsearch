# Revision R1: scripts, protocols and result data

Material behind the revised manuscript EST-D-26-12063 (Journal of Energy Storage).
It replaces the transport-limit analysis of the first submission. The reduced cell model and its
1.71x voltage-loss figure are withdrawn.

## Contents

| Folder or file | Content |
|---|---|
| `protocol_dfn_FROZEN.md`, `protocol_dfn_ADDENDUM.md` | Simulation protocol and decision rule, written before the main comparison was run, with SHA-256 files |
| `protocol_kinetics_R1-4.md` | Design of the checks added later (post hoc), each written before it was run |
| `scripts/` | All calculations, tables and figures of the revision |
| `results/` | Computed data. `c2_tomo.jsonl` has one line per sub-volume and holds the diffusivity tensors |
| `figures/` | Figures of the revised manuscript |
| `00_submitted_frozen/` | The unchanged code and data of the first submission that the scripts import |

## Data not included

The tomograms are not redistributed here. Download the NMC532 volumes from the NREL/NLR Battery
Microstructure Library (https://www.nrel.gov/transportation/battery-microstructure-library-data) and place them at
the top of the repository: the full stacks and the library's CBD reconstructions in a folder whose name starts
with `Toda`, the other files in `data/nrel_battery_microstructures/`. File names are listed in `scripts/datasets.py`.

    data/Toda NMC532 398 x 398 x 398 mm3/
    data/nrel_battery_microstructures/

Only the scripts marked "tomograms" below need them. The others start from the files in `results/`.

## Order of the calculations

Run from `revision_R1/` after `pip install -r requirements_R1.txt`.

| Script | Purpose | Needs tomograms |
|---|---|---|
| `check_voxel_size.py`, `check_axis.py`, `c0_axis.py`, `c0b_labels.py` | Voxel size, through-plane axis, phase labels | yes |
| `c1_solver.py` | Solver against exact cases and PuMA | yes |
| `c2_tomo.py`, `c2c_porecbd.py` | Diffusivity tensors of all sub-volumes; comparison with published values | yes |
| `c5_beta.py` | Sub-volume statistics; exponents scored on sub-volumes left out of the fit | no |
| `c4_dfn.py primary` | First run of the main test (20 mesh points) | no |
| `c4b_fine.py main`, `second`, `sweep` | Reported discharge results (40 mesh points): main test, secondary cases, exploratory rates | no |
| `c5b_dfn_beta.py` | Capacity error of each exponent | no |
| `c6_synth.py` | Synthetic structures at two domain sizes | no |
| `c7_gpr.py` | Surrogate tested on independent structures | no |
| `c8_exclusion_bias.py` | Effect of leaving out blocked sub-volumes | no |
| `c9_reviewer_checks.py i0`, `ds`, `size` | Cathode kinetics, particle diffusivity, sub-volume size | no |
| `c10_literature_beta.py` | Published exponent of 1.722 | no |
| `check_4c.py` | Recalculation of the withdrawn 4C transport-limit values | no |
| `make_figures_r1.py`, `make_tables_r1.py` | Figures and tables from `results/` | figures only |

## Checking the protocol

    sha256sum -c protocol_dfn_FROZEN.sha256 protocol_dfn_ADDENDUM.sha256
    sha256sum -c results/c10_protocol_before_run.sha256

- The hashes and dates were recorded on the authors' computer. They were not deposited with a third party.
- `results/c4_c5_scripts_before_run.sha256` matches `dfn.py` and `c5_beta.py`. `c4_dfn.py` differs in one setting: the
  number of parallel workers was lowered from 4 to 2 just before the run. Changing `Pool(2)` back to `Pool(4)` restores the hash.
- `results/c9_protocol_before_run.sha256` refers to `protocol_kinetics_R1-4.md` without its last section, which was added later.
- The main test was repeated on 40 mesh points because the 20-point mesh failed the 0.5 % limit at 4C. The 4C capacities
  still miss that limit on 40 points and are approximate.

## Status of the results

One test was fixed beforehand: electrode 1-CAL, 75.6 um, 2C, 5 % criterion. The capacity deficit is 0.55 %
(95 % CI -0.46 to 1.56), which is not material. All other discharge results are secondary, exploratory or post hoc.

Code: MIT licence (see `LICENSE` at the top of the repository). The tomograms remain under the terms of their library.
