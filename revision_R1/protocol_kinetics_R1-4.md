# Added test for Reviewer 1, comment 4 (written before running, after all earlier results were known)
Question: does a different cathode kinetics or solid diffusion change the capacity deficit caused by the Bruggeman closure?
- Cell, sub-volumes, mesh (40 points), rtol 1e-8 and deficit definition as in the main test: 1-CAL, 75.6 um, 8 paired sub-volumes.
- One factor at a time: cathode exchange-current density x0.2 and x5; cathode particle diffusivity x0.2 and x5. Rates 2C and 4C.
- The factor 5 is a chosen test range, not a measured difference between NMC532 and NMC811.
- All four cases are reported whatever the result. Status: secondary, post hoc. The main test does not change.

## Added test for Reviewer 1, comment 2 (written before running)
Question: does the 2C conclusion depend on the sub-volume size? Same cell and settings, 1-CAL, 2C, with transport factors from the 27 sub-volumes of 33.4 um and the 8 of 38.2 um instead of 50.1 um. Reported whatever the result. Status: secondary, post hoc.

## Added test for Reviewer 1, comment 1 (2026-12-27, written before running, after reading Trembacki et al. 2020 in full)
Question: how well does a published exponent work here? beta = 1.722 (out-of-plane fit of Trembacki et al. 2020, their Table 5) is applied to the 24 sub-volumes of 50.1 um (RMSE and mean bias of ln K, overestimate per electrode) and to 1-CAL at 75.6 um in the DFN at 2C, 2.5C and 3C, same settings and error definition as Table 5. Reported whatever the result. Status: post hoc.
