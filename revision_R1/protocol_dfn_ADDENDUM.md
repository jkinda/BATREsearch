# Addendum to protocol_dfn_FROZEN.md, 2026-12-26 17:49 GST

Written while C2 was running. Seen so far: one 32^3 sub-volume line used to check the file format. No DFN comparison run.

1. **Active fraction.** Chen2020 active fraction (0.665) + 1-CAL porosity (~0.36) exceeds 1. The active fraction is therefore set to the electrode's measured value. Thickness stays 75.6 um (primary). The C-rate is defined on the cell's own scaled capacity (5 Ah x AM/0.665), so the current falls too; this is the conservative choice for finding an effect.
2. **Primary tau.** 1-CAL, through-plane, 126^3 sub-volumes (50 um, above the published 42 um RVE), 8 locations. Reconstructions w0.01 and w0.99 of the Toda file set, whose porosity (0.353-0.359) matches the recipe (0.368); D_eff averaged over the two at each location, so n = 8, not 16. The three NREL reconstructions (porosity 0.40) are secondary.
3. **Pairing.** Each location i gives one paired DFN run: porosity eps_i in both arms, transport factor K_i = D_eff/D versus eps_i^1.5. Deficit_i = 1 - Q(K_i)/Q(eps_i^1.5).
4. **Interval.** Mean deficit with 95 % Student-t interval, 7 df. The 8 locations are neighbours in one sample, so this describes this sample, not all electrodes.
5. **Blocked sub-volumes** count as K = 0 and would be reported, not dropped.
6. **Secondary thicknesses:** 129 um (real coating), and the thickness that keeps Chen2020's areal capacity.
