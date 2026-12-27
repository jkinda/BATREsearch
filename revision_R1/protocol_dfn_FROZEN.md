# DFN protocol, frozen 2026-12-26 17:35 GST before any PUMA-vs-Bruggeman run

## 2. DFN protocol, fixed before any comparison is run

- **Seen so far:** only default Chen2020 (beta = 1.5), `results/smoke_dfn.txt`: 4.94, 4.73 and 0.79 Ah at 1C, 2C, 4C. At 4C the default cell already runs out of electrolyte in the cathode.
- **Model:** PyBaMM 26.6, DFN, isothermal, Chen2020, discharge to 2.5 V at 1C, 2C, 4C.
- **Isolation:** porosity is set to the electrode's value and is identical in both arms; only the positive-electrode electrolyte beta changes. beta_eff = ln(eps/tau)/ln(eps) at that same porosity. A test asserts eps^beta = eps/tau inside the model.
- **Primary comparison:** electrode 1-CAL, PUMA tau versus Bruggeman 1.5, **delivered capacity at 2C**. 2C is primary because the default cell already collapses at 4C. 1C and 4C are always reported beside it.
- **Decision rule:** the effect is "material" if the capacity deficit at 2C is at least 5 % and the 95 % interval over sub-volumes excludes zero. Otherwise we report that the correction does not matter at 2C for this cell, and there is no headline number.
- **Limiting-electrode check:** report minimum electrolyte concentration in each electrode; repeat with the negative-electrode transport made non-limiting.
- **Secondary (labelled as such):** 1-UNCAL and 2-UNCAL; 129 um cathode thickness (real 1-CAL coating); t+ and D_e from a second electrolyte set; synthetic classes; half-cell with the published NMC532 parameters, compared with the published 1C behaviour.
- Mesh and time-step refinement must change capacity by less than 0.5 %.

