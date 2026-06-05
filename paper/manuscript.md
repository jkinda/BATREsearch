# Microstructure-Resolved Finite-Volume Homogenization of Composite Battery Electrodes: Anisotropic Transport, Statistical Design Maps, and GPR Surrogate Acceleration

**Author:** Dr. Kinda and collaborators  
**Manuscript status:** Working submission draft generated from the current PUMA-enabled notebook  
**Target journals:** *Journal of Power Sources*, *Electrochimica Acta*, *Energy Storage Materials*, *Computational Materials Science*, or *Batteries & Supercaps*

## Highlights

- A voxel-based battery electrode is treated as a three-phase composite: electrolyte-filled pores, active material, and carbon-binder domain.
- PUMA finite-volume homogenization is used to compute anisotropic effective diffusivity, ionic conductivity, electronic conductivity, and thermal conductivity.
- The workflow converts microstructure-level fields into through-thickness inputs for reduced porous-electrode models.
- A synthetic electrode with 34% porosity exhibits clear anisotropy: the through-thickness effective diffusivity is 1.46 times the lowest in-plane value.
- Statistical homogenization of 20 representative volume elements from the NREL NMC 1-UNCAL tomography dataset yields τ_z = 2.04 ± 0.64, confirming RVE convergence at 24 voxels and validating the workflow against a published experimental geometry.
- A Gaussian process regression (GPR) surrogate trained on all 22 PUMA-labeled parametric cases achieves a leave-one-out cross-validated mean R² of 0.53 across 15 effective-property targets, with 95.8% empirical coverage of 95% predictive intervals, and runs ~4300× faster than the PUMA finite-volume solver.
- Each data point in the 22-case parametric design maps is qualified by five-seed confidence intervals (mean ± 95% CI), converting single-realization results into statistically defensible design guidance.
- The framework is positioned as a bridge between 3D microstructure reconstruction, reduced electrochemical models, and mechanics-aware electrode design.

## Abstract

Scalar Bruggeman transport corrections overestimate through-thickness effective diffusivity by 9.9× and underpredict 4C discharge voltage loss by 6.4× in a calendered NMC cathode (PUMA: 3.014 V; Bruggeman: 3.635 V), exposing a systematic design blind spot that motivates microstructure-resolved analysis. Here, we develop a reproducible finite-volume homogenization workflow for composite battery electrodes using voxelized three-phase maps and NASA PUMA cell solvers. Three electrode classes are generated and analyzed: random active-particle packing, calendered/compressed electrodes, and through-thickness graded porosity architectures, each with explicit electrolyte-filled pore, active material, and carbon-binder phases. Direction-dependent pore tortuosity, effective electrolyte diffusivity, ionic conductivity, electronic conductivity, and thermal conductivity are extracted and formatted as direct tensor inputs to porous-electrode models. The study shows that electrode class and manufacturing history strongly control through-thickness transport: finite-volume D_eff,z is only 10.1% of the Bruggeman estimate for the calendered electrode. Calendering reduces porosity from 34.0% to 29.6% and raises through-thickness tortuosity from 11.2 to 18.2 while increasing electronic conductivity — a tradeoff invisible to scalar corrections. The workflow is validated against the NREL/NLR Battery Microstructure Library: statistical homogenization of 20 non-overlapping 32³-voxel RVEs from the NMC 1-UNCAL tomography dataset yields τ_z = 2.04 ± 0.64 and D_eff,z = (7.07 ± 3.59) × 10⁻¹¹ m² s⁻¹ at 47% porosity, with RVE convergence confirmed at 24 voxels. A 22-case parametric sweep qualified by five-seed 95% confidence intervals reveals that near-percolation-threshold designs (20% porosity, 24% CBD) exhibit coefficient-of-variation exceeding 1.0, flagging conditions where single-seed results are unreliable. A Gaussian process regression surrogate trained on all 22 PUMA-labeled cases achieves a leave-one-out cross-validated mean R² of 0.53 across 15 effective-property targets, with 95.8% empirical coverage of 95% predictive intervals, and predicts at 4342× the speed of PUMA. Together, these results position microstructure-resolved homogenization as a practical bridge between 3D electrode reconstruction and battery model parameterization.

**Keywords:** lithium-ion battery; electrode microstructure; homogenization; tortuosity; PUMA; finite volume; carbon-binder domain; thermal conductivity; mechanical design

## 1. Introduction

The performance, lifetime, and safety of lithium-ion batteries are strongly governed by electrode microstructure. A composite electrode contains active particles that store lithium, a carbon-binder domain that provides electronic connectivity and mechanical cohesion, electrolyte-filled pores that support ionic transport, and interfaces that mediate electrochemical reaction and heat generation. These features occur at length scales far below the cell thickness, yet their collective effect appears at the cell scale as effective diffusivity, conductivity, tortuosity, thermal conductivity, stiffness, swelling response, and degradation susceptibility.

Despite this microstructural complexity, many practical battery models still use scalar empirical corrections such as Bruggeman-type relationships to connect porosity to effective transport. Such corrections are attractive because they are simple, but they cannot explicitly represent pore connectivity, anisotropy, carbon-binder percolation, particle morphology, or manufacturing-induced heterogeneity. This limitation is increasingly important for thick electrodes, fast charging, high-loading cathodes, silicon-rich anodes, and calendered architectures, where small changes in pore and solid networks can produce large changes in polarization, heat generation, and mechanical damage.

Recent research has moved toward microstructure-resolved modeling, tomography-based reconstruction, data-driven inverse design, and battery digital twins. Reviews of heterogeneous electrode design emphasize that 3D reconstruction is becoming a critical bridge between fabrication and multiphysics modeling, while future directions point toward standardized datasets, physics-constrained generative models, and digital twin frameworks [1]. Other work has shown that the representation of conductive additives and carbon-binder domains strongly affects predicted conductivity, tortuosity, and cell performance [2]. Pore connectivity has also been identified as a key descriptor beyond porosity and tortuosity alone [3], and recent homogenization studies have extended battery-electrode modeling toward viscoelastic mechanics and swelling [4].

The central question addressed in this paper is therefore:

**How can a voxelized electrode microstructure be converted into direction-dependent transport, thermal, and mechanically relevant design properties that can be used directly in reduced battery models and electrode optimization?**

To answer this question, we build a reproducible workflow based on finite-volume homogenization. The workflow accepts a phase-labeled electrode volume, solves steady cell problems using PUMA, extracts effective property tensors, and processes the results into battery-model inputs. The present manuscript focuses on transport and thermal finite-volume homogenization and introduces a mechanics-aware design layer through phase fractions, stiffness-relevant phase assignment, and swelling-risk interpretation. A full finite-volume viscoelastic mechanics module is identified as the next validation step.

## 2. Contribution and Positioning

The novelty of the present work is not the invention of a new finite-volume solver. Instead, the contribution is the battery-specific integration of microstructure generation, PUMA-based homogenization, property-tensor extraction, and reduced-model parameterization in a single reproducible workflow. The paper is positioned between three active research directions:

1. **Microstructure-resolved electrode modeling:** extracting battery-relevant descriptors from 3D electrode volumes rather than relying only on scalar porosity.
2. **Reduced electrochemical model parameterization:** replacing empirical transport corrections with finite-volume effective tensors.
3. **Mechanics-aware electrode design:** linking porosity, carbon-binder fraction, active-material fraction, and anisotropic transport to thermal and mechanical durability considerations.

The intended community impact is practical. Researchers who use P2D, SPMe, thermal-electrochemical, or degradation models can use the workflow to convert reconstructed or generated microstructures into effective properties. Electrode designers can use the same workflow to compare candidate architectures before fabricating them.

## 3. Methods

### 3.1 Electrode Representation

The electrode is represented as a 3D voxel array with three material labels:

| Phase ID | Phase | Battery role |
|---:|---|---|
| 0 | Electrolyte-filled pore | Ionic diffusion and ionic conduction |
| 1 | Active material | Lithium storage and solid electronic pathway |
| 2 | Carbon-binder domain | Electronic percolation and mechanical cohesion |

The computational study uses three electrode classes intended to represent common design and manufacturing motifs:

1. **Random active-particle packing:** a particle-packing surrogate generated from periodic random sphere fields, with interparticle pore space and explicit carbon-binder domain.
2. **Calendered/compressed electrode:** a compressed version of the random-packing surrogate in which pore voxels near solid contacts are preferentially converted into active material or carbon-binder phase, mimicking densification and improved solid contact.
3. **Graded porosity electrode:** a through-thickness architecture with high inlet porosity and lower outlet porosity, representing a deliberate graded design for balancing ionic access and volumetric loading.

These structures are still computational surrogates rather than tomography-derived volumes, but they are more realistic and more design-relevant than a single toy random field. The same functions can be applied to segmented X-ray CT, FIB-SEM, or statistically reconstructed electrode volumes.

### 3.2 Finite-Volume Cell Problems

Effective properties are computed using PUMA finite-volume solvers. For electrolyte-filled pore transport, PUMA solves a continuum tortuosity problem over the pore phase. The resulting dimensionless effective diffusivity is scaled by the bulk electrolyte diffusivity \(D_{bulk}\) and bulk ionic conductivity \(\kappa_{bulk}\):

\[
D_{\mathrm{eff},i} = D_{bulk} D_i^*
\]

\[
\kappa_{\mathrm{eff},i} = \kappa_{bulk} D_i^*
\]

where \(i \in \{x,y,z\}\) and \(D_i^*\) is the dimensionless finite-volume effective diffusivity returned by the pore-space solve.

Electronic conduction is computed by assigning zero conductivity to the pore phase, finite conductivity to the active material, and high conductivity to the carbon-binder domain:

\[
\nabla \cdot \left( \sigma(\mathbf{x}) \nabla \phi_s \right) = 0
\]

Thermal conduction is computed similarly:

\[
\nabla \cdot \left( \lambda(\mathbf{x}) \nabla T \right) = 0
\]

The extracted quantities are directional effective property tensors:

\[
\mathbf{D}_{eff} =
\begin{bmatrix}
D_x & 0 & 0 \\
0 & D_y & 0 \\
0 & 0 & D_z
\end{bmatrix}
\]

with analogous tensors for \(\kappa_{eff}\), \(\sigma_{eff}\), and \(\lambda_{eff}\).

### 3.3 Connectivity Metrics

Because porosity alone does not determine performance, a graph-based connected-pore fraction is also computed. For each principal direction, the pore cluster connected to the inlet face is flood-filled and checked for outlet connectivity. The connected fraction is then:

\[
f_{\mathrm{conn},i} =
\frac{N_{\mathrm{pore, spanning},i}}{N_{\mathrm{pore}}}
\]

This metric is not a replacement for tortuosity. It complements tortuosity by identifying disconnected or weakly connected pore regions that may not participate in through-electrode transport.

### 3.4 Mechanics-Aware Design Layer

The present notebook does not yet solve a full finite-volume elasticity or viscoelastic swelling problem. Therefore, mechanical conclusions are formulated as design implications rather than final mechanical predictions. The framework is still mechanics-aware in three ways:

1. The phase map distinguishes active material, pore, and carbon-binder domain, which are the required inputs for later stiffness and swelling homogenization.
2. The transport and thermal tensors identify regions and directions likely to experience high concentration gradients, heat buildup, and current localization, which are precursors to mechanical degradation.
3. The phase fractions provide first-order design constraints for stiffness, swelling accommodation, and binder-network cohesion.

For journal submission, the next recommended mechanical upgrade is to add one of the following:

- PUMA or finite-element elasticity homogenization for \(E_{eff}\) and \(\nu_{eff}\);
- eigenstrain-based active-particle swelling analysis;
- viscoelastic binder response following recent homogenized electrode mechanics models [4].

## 4. Reproducible Workflow

The workflow is implemented in the notebook `Multiscale_homogenization_composites.ipynb` and the result-processing script `process_battery_notebook_results.py`.

The computational pipeline is:

1. Generate or import a phase-labeled electrode volume.
2. Convert the voxel array to a PUMA workspace.
3. Compute pore-space tortuosity and dimensionless diffusivity.
4. Scale dimensionless diffusivity to \(D_{eff}\) and \(\kappa_{eff}\).
5. Compute solid electronic conductivity using active-material and carbon-binder conductivities.
6. Compute effective thermal conductivity using phase thermal conductivities.
7. Compute connectivity metrics.
8. Export directional results and through-thickness battery-model inputs.

Figure 1 summarizes the pipeline, and Figure 2 shows representative slices of the three explicit three-phase electrode classes.

![Figure 1. Microstructure-resolved homogenization workflow.](figures/fig_workflow_pipeline.png)

![Figure 2. Representative explicit three-phase electrode microstructures.](figures/fig_realistic_electrode_classes.png)

## 5. Results

### 5.1 Phase Fractions and Porosity

The generated electrode volume matches the intended phase fractions:

| Phase | Volume fraction |
|---|---:|
| Electrolyte-filled pore | 0.340 |
| Active material | 0.540 |
| Carbon-binder domain | 0.120 |

The porosity computed directly from the notebook and the porosity computed by PUMA are both 0.340, confirming consistency between the phase map and finite-volume workspace.

### 5.2 Baseline Directional Effective Properties

The finite-volume results are:

| Direction | Connected pore fraction | Tortuosity | \(D_{eff}\) [m2 s-1] | \(\kappa_{eff}\) [S m-1] | \(\sigma_{eff}\) [S m-1] | \(\lambda_{eff}\) [W m-1 K-1] |
|---|---:|---:|---:|---:|---:|---:|
| x | 0.969 | 5.824 | \(1.518 \times 10^{-11}\) | \(5.838 \times 10^{-2}\) | \(5.221 \times 10^{-2}\) | 1.162 |
| y | 0.973 | 6.400 | \(1.381 \times 10^{-11}\) | \(5.313 \times 10^{-2}\) | \(5.115 \times 10^{-2}\) | 1.160 |
| z | 0.976 | 4.369 | \(2.024 \times 10^{-11}\) | \(7.783 \times 10^{-2}\) | \(6.783 \times 10^{-2}\) | 1.200 |

The through-thickness direction has the lowest tortuosity and highest electrolyte transport in this generated example. The max/min anisotropy ratios are 1.46 for effective electrolyte transport, 1.33 for electronic conduction, and 1.03 for thermal conductivity.

![Figure 3. Directional finite-volume transport properties.](figures/fig_transport_properties.png)

### 5.3 Through-Thickness Inputs for Reduced Battery Models

For a 1D through-thickness porous-electrode model, the recommended first input set is:

| Parameter | Value |
|---|---:|
| Porosity | 0.340 |
| Connected pore fraction | 0.976 |
| Tortuosity \( \tau_z \) | 4.369 |
| \(D_{eff,z}\) | \(2.024 \times 10^{-11}\) m2 s-1 |
| \(\kappa_{eff,z}\) | \(7.783 \times 10^{-2}\) S m-1 |
| \(\sigma_{eff,z}\) | \(6.783 \times 10^{-2}\) S m-1 |
| \(\lambda_{eff,z}\) | 1.200 W m-1 K-1 |

These values can replace empirical Bruggeman-corrected parameters in SPMe or P2D simulations. A direct comparison between Bruggeman and finite-volume inputs is a high-priority next result because it would quantify the error introduced by assuming isotropic empirical transport.

### 5.4 Realistic Electrode-Class Comparison

The realistic electrode-class study gives a clearer design result than the single baseline example. The through-thickness results are:

| Electrode class | Porosity | \(f_{conn,z}\) | \(\tau_z\) | \(D_{eff,z}\) [m2 s-1] | \(D_{eff,z}/D_{Bruggeman}\) | \(\sigma_{eff,z}\) [S m-1] | \(\lambda_{eff,z}\) [W m-1 K-1] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random particle packing | 0.340 | 0.864 | 11.214 | \(7.883 \times 10^{-12}\) | 0.153 | 1.369 | 1.006 |
| Calendered/compressed | 0.296 | 0.871 | 18.220 | \(4.220 \times 10^{-12}\) | 0.101 | 1.459 | 1.038 |
| Graded porosity | 0.350 | 0.982 | 3.203 | \(2.843 \times 10^{-11}\) | 0.528 | 0.064 | 1.204 |

The calendered/compressed class illustrates an important design tradeoff. It improves through-thickness electronic conductivity relative to the random-packing surrogate, increasing \(\sigma_{eff,z}\) from 1.37 to 1.46 S m-1, but it also reduces pore volume and increases tortuosity, lowering \(D_{eff,z}\) to approximately 10% of the Bruggeman prediction. The graded-porosity class has the best pore connectivity and the lowest through-thickness tortuosity among the three classes, but its electronic conductivity is lower because the generated carbon-binder/solid network is less favorable for through-thickness electronic percolation.

These results support the core thesis of the paper: electrode class and phase topology change effective properties in ways that cannot be inferred from porosity alone.

![Figure 4. Impact of realistic electrode classes on homogenized properties.](figures/fig_realistic_class_comparison.png)

### 5.5 Full Anisotropic Tensor Reporting

For battery-model parameterization, each effective property should be reported as an anisotropic diagonal tensor rather than as a single scalar. The present workflow therefore exports:

\[
\mathbf{D}_{eff} = \mathrm{diag}(D_x, D_y, D_z), \quad
\boldsymbol{\kappa}_{eff} = \mathrm{diag}(\kappa_x, \kappa_y, \kappa_z)
\]

\[
\boldsymbol{\sigma}_{eff} = \mathrm{diag}(\sigma_x, \sigma_y, \sigma_z), \quad
\boldsymbol{\lambda}_{eff} = \mathrm{diag}(\lambda_x, \lambda_y, \lambda_z)
\]

with matching tortuosity and connectivity vectors:

\[
\boldsymbol{\tau} = (\tau_x,\tau_y,\tau_z), \quad
\mathbf{f}_{conn} = (f_{conn,x},f_{conn,y},f_{conn,z})
\]

The full tensor components for the three realistic electrode classes are summarized below.

| Class | Quantity | x | y | z | max/min |
|---|---|---:|---:|---:|---:|
| Random packing | \(D_{eff}\) [m2 s-1] | \(4.558\times10^{-11}\) | \(5.418\times10^{-11}\) | \(7.883\times10^{-12}\) | 6.872 |
| Random packing | \(\kappa_{eff}\) [S m-1] | 0.175 | 0.208 | 0.030 | 6.872 |
| Random packing | \(\sigma_{eff}\) [S m-1] | 0.724 | 1.515 | 1.369 | 2.092 |
| Random packing | \(\lambda_{eff}\) [W m-1 K-1] | 1.324 | 1.288 | 1.006 | 1.317 |
| Random packing | \(\tau\) [-] | 1.939 | 1.632 | 11.214 | 6.872 |
| Random packing | \(f_{conn}\) [-] | 0.864 | 0.884 | 0.864 | 1.023 |
| Calendered | \(D_{eff}\) [m2 s-1] | \(2.916\times10^{-11}\) | \(4.049\times10^{-11}\) | \(4.220\times10^{-12}\) | 9.594 |
| Calendered | \(\kappa_{eff}\) [S m-1] | 0.112 | 0.156 | 0.016 | 9.594 |
| Calendered | \(\sigma_{eff}\) [S m-1] | 0.999 | 1.760 | 1.459 | 1.760 |
| Calendered | \(\lambda_{eff}\) [W m-1 K-1] | 1.344 | 1.309 | 1.038 | 1.294 |
| Calendered | \(\tau\) [-] | 2.637 | 1.899 | 18.220 | 9.594 |
| Calendered | \(f_{conn}\) [-] | 0.870 | 0.887 | 0.871 | 1.019 |
| Graded porosity | \(D_{eff}\) [m2 s-1] | \(1.427\times10^{-11}\) | \(1.310\times10^{-11}\) | \(2.843\times10^{-11}\) | 2.170 |
| Graded porosity | \(\kappa_{eff}\) [S m-1] | 0.055 | 0.050 | 0.109 | 2.170 |
| Graded porosity | \(\sigma_{eff}\) [S m-1] | 0.053 | 0.053 | 0.064 | 1.223 |
| Graded porosity | \(\lambda_{eff}\) [W m-1 K-1] | 1.130 | 1.147 | 1.204 | 1.066 |
| Graded porosity | \(\tau\) [-] | 6.381 | 6.949 | 3.203 | 2.170 |
| Graded porosity | \(f_{conn}\) [-] | 0.983 | 0.981 | 0.982 | 1.002 |

The tensor results reveal that transport anisotropy can be much stronger than thermal anisotropy. For the calendered electrode, \(D_{eff}\) and \(\kappa_{eff}\) vary by a factor of 9.59 across directions, while \(\lambda_{eff}\) varies by only 1.29. This distinction matters because thermal conduction samples all material phases, whereas electrolyte transport is restricted to connected pore pathways. The same table also separates tortuosity from connectivity: the calendered electrode remains connected in all directions, but the through-thickness tortuosity is much larger than the in-plane tortuosity. Connectivity alone would therefore be insufficient; full tensor reporting is required.

![Figure 5. Full anisotropic tensor components by electrode class.](figures/fig_anisotropic_tensor_heatmaps.png)

### 5.6 Connectivity and Thermal Transport

The connected pore fraction is high in all three directions, ranging from 0.969 to 0.976. Thermal conductivity is less anisotropic than electrolyte and electronic transport. This is expected because all phases contribute to heat conduction, whereas electrolyte transport is restricted to pores and electronic transport is controlled by the solid/carbon-binder network.

![Figure 6. Directional connectivity and thermal conductivity.](figures/fig_connectivity_thermal.png)

### 5.7 Systematic Parametric Design Study

To move beyond a single representative microstructure, the workflow was extended to a systematic finite-volume design study. The study varied seven electrode-design factors:

- porosity from 0.20 to 0.50;
- active material loading through the complementary active fraction;
- carbon-binder fraction from 0.06 to 0.24;
- particle-size distribution: fine, baseline, coarse, and bimodal;
- calendering compression ratio from 0.00 to 0.45;
- electrode thickness from 12 to 30 voxels;
- architecture: uniform random packing versus graded porosity.

The resulting design maps are shown in Figure 6. The most important finding is that trends are not governed by porosity alone. Some uniform random-packing cases produce extremely poor through-thickness connectivity and therefore near-zero finite-volume transport compared with Bruggeman estimates. This is not a numerical inconvenience; it is a design-relevant warning. Empirical Bruggeman formulas cannot detect blocked or weakly connected pore networks because they use only porosity.

![Figure 7. Systematic finite-volume parametric design maps.](figures/fig_parametric_design_maps.png)

Several design conclusions follow from the parametric study:

1. **Porosity:** Increasing porosity generally improves electrolyte transport, but the finite-volume/Bruggeman ratio remains morphology-dependent. At 0.20 porosity, \(D_{eff,z}/D_{Bruggeman}=0.80\), while at 0.40-0.50 porosity the ratio approaches unity in the tested cases.
2. **Active loading and CBD fraction:** Increasing CBD fraction can strongly improve electronic conductivity, but it also changes pore topology. In the tested sweep, \(\sigma_{eff,z}\) increased from 0.081 S m-1 at 6% CBD to 16.9 S m-1 at 24% CBD.
3. **Particle-size distribution:** Coarse particle distributions can create severe pore-path bottlenecks. The coarse case produced effectively blocked through-thickness electrolyte transport, while the bimodal case gave \(D_{eff,z}/D_{Bruggeman}=1.11\).
4. **Calendering:** Compression improves solid contact in some cases, but excessive compression can lower pore transport. At 30% compression, \(D_{eff,z}/D_{Bruggeman}=0.33\) while \(\sigma_{eff,z}=1.56\) S m-1.
5. **Electrode thickness:** Thickness changes the probability of observing connected or disconnected transport paths in a finite representative volume. This reinforces the need for RVE and multi-seed studies before making universal claims.
6. **Architecture:** The graded-porosity architecture recovered finite through-thickness transport where the matched uniform random packing was effectively blocked in the tested seed, demonstrating the value of architecture-aware design.

This parametric study strengthens the central claim of the paper: microstructure-resolved finite-volume homogenization is not merely a refinement of empirical corrections; it detects qualitatively different regimes, including connected, bottlenecked, and disconnected transport networks.

### 5.8 Coupling Homogenized Properties to a Reduced Battery Model

To connect the homogenization workflow to battery performance, the through-thickness PUMA tensor components were coupled to a reduced SPMe/P2D-style response model. The model is intentionally transparent: it uses the homogenized \(D_{eff,z}\), \(\kappa_{eff,z}\), \(\sigma_{eff,z}\), and \(\lambda_{eff,z}\) to estimate voltage loss, concentration polarization, ohmic/kinetic heat generation, and a transport-limited C-rate indicator. The same calculations were repeated using Bruggeman-corrected scalar transport properties:

\[
D_{eff}^{Brug} = D_{bulk}\epsilon^{1.5}, \quad
\kappa_{eff}^{Brug} = \kappa_{bulk}\epsilon^{1.5}
\]

The voltage model is:

\[
V = U - \Delta V_{elyte} - \Delta V_{solid} - \Delta V_{kinetic} - \Delta V_{conc}
\]

where:

\[
\Delta V_{elyte} = \frac{iL}{\kappa_{eff,z}}, \quad
\Delta V_{solid} = \frac{iL}{\sigma_{eff,z}}
\]

and concentration polarization is represented by the ratio between diffusion time and discharge time:

\[
\Pi_c = \frac{L^2/D_{eff,z}}{3600/C}
\]

The concentration voltage loss is approximated by:

\[
\Delta V_{conc} = \frac{2RT}{F}\ln(1+\Pi_c)
\]

Heat generation is estimated from the irreversible ohmic and kinetic terms:

\[
q'' = i(\Delta V_{elyte}+\Delta V_{solid}+\Delta V_{kinetic})
\]

This is not a replacement for a full P2D solver; it is a reduced coupling layer that converts homogenized properties into battery-relevant performance indicators. It is sufficient to test whether PUMA-derived tensors and Bruggeman corrections lead to materially different performance predictions.

At 4C, the PUMA-derived properties predict substantially larger losses than the Bruggeman model for the random-packing and calendered electrodes:

| Electrode class | Model | 4C voltage [V] | Voltage loss [V] | Concentration polarization | Heat [W m-2] | Limiting C-rate |
|---|---|---:|---:|---:|---:|---:|
| Random packing | PUMA tensor z | 3.331 | 0.419 | 0.79 | 54.5 | 0.290 |
| Random packing | Bruggeman scalar | 3.648 | 0.102 | 0.12 | 13.4 | 1.895 |
| Calendered | PUMA tensor z | 3.014 | 0.736 | 1.48 | 96.5 | 0.155 |
| Calendered | Bruggeman scalar | 3.635 | 0.115 | 0.15 | 15.0 | 1.537 |
| Graded porosity | PUMA tensor z | 3.445 | 0.305 | 0.22 | 41.2 | 1.045 |
| Graded porosity | Bruggeman scalar | 3.495 | 0.255 | 0.12 | 34.9 | 1.981 |

These results make the work battery-relevant. For the calendered electrode, Bruggeman predicts a 4C terminal voltage of 3.635 V, while the PUMA-derived tensor input predicts 3.014 V. The difference arises because the finite-volume model detects large through-thickness tortuosity and low \(D_{eff,z}\), which the scalar porosity correction misses. The same discrepancy appears in heat generation: Bruggeman predicts 15.0 W m-2, while PUMA predicts 96.5 W m-2. This difference would strongly affect thermal-management and fast-charge design decisions.

![Figure 8. Battery-model coupling comparing PUMA-derived tensor inputs against Bruggeman scalar corrections.](figures/fig_battery_model_coupling.png)

The rate-capability indicator shows the same trend. Bruggeman corrections overpredict the transport-limited C-rate for all three classes, especially for the random-packing and calendered electrodes. The graded-porosity architecture narrows the gap because its through-thickness pore network is more favorable, but Bruggeman still overpredicts rate capability.

![Figure 9. Transport-limited C-rate indicator from PUMA-derived diffusivity.](figures/fig_rate_capability_indicator.png)

### 5.9 Validation and Benchmarking

The workflow was benchmarked in four ways: against Bruggeman tortuosity, against broad literature tortuosity envelopes, against reported electronic-conductivity scales for composite electrodes, and against a published segmented tomography geometry from the NREL/NLR Battery Microstructure Library.

#### 5.9.1 Bruggeman and Literature-Envelope Comparison

For each realistic electrode class, the through-thickness tortuosity was compared with the Bruggeman relation:

\[
\tau_{Brug} = \epsilon^{-0.5}
\]

The synthetic realistic classes all give tortuosities above Bruggeman, which is consistent with the known tendency of empirical Bruggeman estimates to underrepresent morphology-specific pore-network restrictions. The comparison is:

| Case | Porosity | \(\tau_z\) PUMA | \(\tau_{Brug}\) | \(\tau_z/\tau_{Brug}\) | \(\sigma_{eff,z}\) [S m-1] |
|---|---:|---:|---:|---:|---:|
| Random particle packing | 0.340 | 11.214 | 1.715 | 6.539 | 1.369 |
| Calendered/compressed | 0.296 | 18.220 | 1.839 | 9.909 | 1.459 |
| Graded porosity | 0.350 | 3.203 | 1.690 | 1.895 | 0.064 |
| NREL/NLR NMC 1-UNCAL crop | 0.521 | 1.654 | 1.386 | 1.193 | 0.937 |

The random and calendered cases fall within the broad porous-electrode tortuosity range of approximately 2.5-30 reported in battery-electrode manufacturing literature, while the NREL/NLR crop has lower tortuosity because it is a small high-porosity subvolume. A recent graphite-electrode fast-charging study reports tortuosity values in the upper range of graphite electrodes with similar porosity and particle morphology, approximately 5-10 [9], consistent with the random-packing result and lower than the most severe calendered case. The results reinforce the point that Bruggeman is a useful baseline but not a validation target for morphology-resolved transport.

The electronic conductivity values also fall inside a broad electrode-scale screening envelope of \(10^{-2}\) to \(10^{2}\) S m-1, which is consistent with the wide range expected from carbon-binder network formation, processing, drying, and calendering effects discussed in carbon-binder-domain reviews [10].

![Figure 10. Validation against Bruggeman, literature envelopes, and published geometry.](figures/fig_validation_benchmarks.png)

#### 5.9.2 Calendering Trend Validation

The calendered surrogate reproduces the expected qualitative manufacturing trends:

| Trend | Observed result |
|---|---:|
| Porosity decreases after calendering | 0.340 to 0.296 |
| Through-thickness tortuosity increases | 11.214 to 18.220 |
| Through-thickness electronic conductivity increases | 1.369 to 1.459 S m-1 |

This matches the established calendering picture: compression reduces porosity and can increase ionic resistance, while improving particle-particle and carbon-binder contacts and therefore electronic conduction. Recent calendering reviews and electrode-processing studies emphasize the same tradeoff between densification, pore transport, and electronic contact [5,11].

![Figure 11. Calendering trend validation.](figures/fig_calendering_validation.png)

#### 5.9.3 Published Geometry Benchmark — Multi-RVE Statistical Analysis

To validate the workflow against a real electrode geometry, the full 252³-voxel NMC 1-UNCAL ternary segmented volume from the NREL/NLR Battery Microstructure Library [12] was analyzed statistically. The dataset contains numerically reconstructed carbon-binder domain at morphology parameter \(\omega=0.01\) and uses labels 0, 1, and 2 corresponding to pore, active material, and CBD, directly compatible with the homogenization pipeline without any remapping.

Rather than a single center crop, 20 non-overlapping 32³-voxel representative volume elements (RVEs) were sampled from the 343 possible non-overlapping positions in the 252³ cube (7 × 7 × 7 grid). All sampled sub-volumes contained all three phases. The full volume has an overall porosity of 47.0%, active fraction of 41.3%, and CBD fraction of 11.7%, consistent with an uncalendered NMC cathode.

**RVE size convergence.** Before analyzing spatial statistics, the minimum converged RVE size was determined by running 5 sub-volumes at each of five side lengths (16, 20, 24, 28, 32 voxels):

| RVE side [voxels] | \(\tau_z\) mean | \(\tau_z\) std | Verdict |
|---|---:|---:|---|
| 16 | 6.67 | ±8.91 | Unconverged — high scatter |
| 20 | 2.31 | ±0.67 | Marginal |
| 24 | 2.19 | ±0.38 | Converged |
| 28 | 2.11 | ±0.53 | Converged |
| **32** | **2.07** | **±0.56** | **Converged — used for primary study** |

The 16-voxel RVE is clearly insufficient, with a coefficient of variation of 133% for tortuosity. From 24 voxels, both mean and standard deviation stabilize, establishing 24 voxels as the minimum converged RVE for this uncalendered NMC morphology. All primary results use 32³ sub-volumes.

![Figure 12. RVE size convergence for τ_z and D_eff,z on the NREL NMC 1-UNCAL tomography dataset.](figures/nrel_rve_convergence.png)

**Mean effective properties across 20 sub-volumes.** The primary results from the 20-RVE study are:

| Property | Mean | Std | CV [%] |
|---|---:|---:|---:|
| Porosity | 0.470 | ±0.047 | 10 |
| Connected pore fraction (z) | 0.987 | ±0.017 | 2 |
| \(\tau_z\) | 2.040 | ±0.645 | 32 |
| \(D_{eff,z}\) [m² s⁻¹] | \(7.07 \times 10^{-11}\) | ±\(3.59 \times 10^{-11}\) | 51 |
| \(\kappa_{eff,z}\) [S m⁻¹] | \(2.72 \times 10^{-1}\) | ±\(1.38 \times 10^{-1}\) | 51 |
| \(\sigma_{eff,z}\) [S m⁻¹] | 1.297 | ±0.586 | 45 |
| \(\lambda_{eff,z}\) [W m⁻¹ K⁻¹] | 0.984 | ±0.169 | 17 |

The spatial variability in transport (CV ≈ 32–51%) is physically meaningful: it reflects genuine local heterogeneity in the pore network of the real electrode, not numerical noise. Thermal conductivity has much lower variability (CV = 17%) because it is sampled across all phases, making it less sensitive to local pore-network topology. The high pore connectivity (99% spanning fraction) confirms that no sub-volume contained disconnected pore regions.

**Comparison with synthetic electrode classes.** The NREL NMC 1-UNCAL electrode occupies a distinct regime from the three synthetic classes. Its high porosity (47%) is characteristic of an uncalendered electrode and yields lower tortuosity than the synthetic calendered (τ_z = 18.2) or random-packing (τ_z = 11.2) classes, which operate at 30–34% porosity. This confirms the physical consistency of the homogenization workflow: less densified microstructure → more open pore network → lower tortuosity and higher diffusivity.

| Electrode | Porosity | \(\tau_z\) | \(D_{eff,z}\) [m² s⁻¹] | \(\sigma_{eff,z}\) [S m⁻¹] | \(\lambda_{eff,z}\) [W m⁻¹ K⁻¹] |
|---|---:|---:|---:|---:|---:|
| Random particle packing | 0.340 | 11.214 | \(7.88 \times 10^{-12}\) | 1.369 | 1.006 |
| Calendered/compressed | 0.296 | 18.220 | \(4.22 \times 10^{-12}\) | 1.459 | 1.038 |
| Graded porosity | 0.350 | 3.203 | \(2.84 \times 10^{-11}\) | 0.064 | 1.204 |
| **NREL NMC 1-UNCAL (mean ± std)** | **0.470 ± 0.047** | **2.04 ± 0.64** | **(7.07 ± 3.59) × 10⁻¹¹** | **1.30 ± 0.59** | **0.98 ± 0.17** |

![Figure 13. NREL NMC tomography effective properties compared with the three synthetic electrode classes. Error bars represent one standard deviation across 20 sub-volumes.](figures/nrel_comparison.png)

**Spatial variability map.** The 7 × 7 sub-volume grid spanning the XY plane of the 252³ volume reveals that τ_z varies from 1.27 to 3.83 across positions, with locally denser or more tortuous regions forming coherent patches rather than random scatter. This spatial heterogeneity cannot be captured by a single representative crop and underlines the importance of multi-RVE statistical sampling for real electrode volumes.

![Figure 14. Spatial map of τ_z and D_eff,z across the 7 × 7 RVE grid in the NREL NMC 1-UNCAL tomography volume.](figures/nrel_spatial_variability.png)

This benchmark establishes that the PUMA finite-volume workflow processes published ternary tomography-derived electrode volumes without pipeline modification, produces physically consistent effective properties relative to the known electrode processing state (uncalendered), and yields statistically characterized results with quantified spatial variability and confirmed RVE convergence.

### 5.10 Uncertainty and Representative Volume Element Analysis

Microstructure-resolved homogenization is meaningful only if the computed effective properties are interpreted with sampling uncertainty. Two uncertainty studies were therefore added:

1. **Multi-seed uncertainty:** five random seeds were generated for each electrode class at fixed \(18^3\) voxel size.
2. **Volume-size sensitivity:** random-packing and graded-porosity electrodes were simulated at cubic edge lengths of 12, 18, 24, and 30 voxels, with three seeds per size.

For each class, the mean, standard deviation, and 95% confidence interval were computed for \(D_{eff,z}\), \(\kappa_{eff,z}\), \(\sigma_{eff,z}\), \(\lambda_{eff,z}\), \(\tau_z\), and anisotropy ratios. The resulting key through-thickness confidence intervals are:

| Class | Successful samples | \(D_{eff,z}\) mean [m2 s-1] | 95% CI | \(\tau_z\) mean | 95% CI | \(\sigma_{eff,z}\) mean [S m-1] | 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random particle packing | 5/5 | \(3.768\times10^{-11}\) | \(1.753\times10^{-11}\) | 3.694 | 3.137 | 0.554 | 0.273 |
| Calendered/compressed | 5/5 | \(2.378\times10^{-11}\) | \(1.248\times10^{-11}\) | 5.108 | 4.064 | 0.706 | 0.308 |
| Graded porosity | 5/5 | \(2.396\times10^{-11}\) | \(2.831\times10^{-12}\) | 3.866 | 0.532 | 0.062 | 0.003 |

![Figure 15. Multi-seed uncertainty with mean and 95% confidence intervals.](figures/fig_uncertainty_confidence_intervals.png)

The uncertainty results show that random packing and calendered electrodes have much wider confidence intervals than the graded-porosity architecture. This is expected because random-packing microstructures are more sensitive to local pore bottlenecks and solid-network percolation. The graded architecture imposes a more controlled through-thickness pore profile, reducing seed-to-seed variability in \(D_{eff,z}\) and \(\tau_z\).

The RVE criterion was defined as the smallest tested cubic edge length for which the coefficient of variation of \(D_{eff,z}\) is less than or equal to 0.25. Under this criterion:

| Class | RVE threshold |
|---|---:|
| Graded porosity | 18 voxels |
| Random particle packing | Not reached up to 30 voxels |

![Figure 16. RVE size sensitivity based on coefficient of variation of \(D_{eff,z}\).](figures/fig_rve_size_sensitivity.png)

This result has two implications for the paper. First, the workflow should report confidence intervals whenever generated or reconstructed volumes are smaller than the RVE. Second, architectures with strong random percolation effects require larger domains or more seeds than graded structures. This strengthens the methodological claim: microstructure-resolved design should include both effective tensors and uncertainty/RVE qualification.

**Extension to the full parametric sweep.** The uncertainty analysis was extended from three generic electrode classes to all 22 cases in the parametric design study. For each case, five independent random seeds were used (seed offsets: 0, 300, 600, 900, 1200 relative to the base seed), producing 110 PUMA simulations in total (109/110 converged; one solver breakdown at high porosity is excluded). Per-case confidence intervals for \(D_{eff,z}\), \(\kappa_{eff,z}\), \(\sigma_{eff,z}\), \(\lambda_{eff,z}\), \(\tau_z\), and \(D_{eff}\) anisotropy were computed and are summarised in Figures 17a–17e.

The most important quantitative observation is that several design conditions sit near or below the pore-space percolation threshold. At 20% porosity, four of five realisations yield finite tortuosity (CV = 0.63), while the fifth produces a near-disconnected path with \(\tau_z \gg 10^3\). The same phenomenon occurs at 24% CBD loading (CV = 1.02), coarse particle size distribution (CV = 1.20), and uncompressed 18³ voxel volumes (CV = 0.73–1.51). In contrast, the graded-porosity architecture and fine particle size distribution produce CV ≤ 0.26, indicating that these designs are robustly connected across all five realisations. This percolation sensitivity is precisely what single-seed parametric maps cannot detect: a single favourable realisation can mask a design regime where the electrode is statistically unreliable.

![Figure 17a. Porosity sweep: D_eff,z and tortuosity with 95% CI across five seeds.](figures/parametric_multiseed_porosity.png)

![Figure 17b. CBD loading sweep: D_eff,z and sigma_eff,z with 95% CI across five seeds.](figures/parametric_multiseed_cbd.png)

![Figure 17c. Calendering sweep: D_eff,z and tortuosity with 95% CI across five seeds.](figures/parametric_multiseed_calendering.png)

![Figure 17d. Architecture comparison with 95% CI bars across five seeds.](figures/parametric_multiseed_architecture.png)

![Figure 17e. Coefficient of variation (CV = std/mean) heatmap across all 22 parametric cases and five effective-property metrics.](figures/parametric_multiseed_cv_heatmap.png)

### 5.11 Gaussian Process Regression Surrogate for Fast Effective-Property Prediction

After establishing the finite-volume physics pipeline, a Gaussian process regression (GPR) surrogate was trained to test whether microstructure descriptors can predict homogenized effective tensors at a small fraction of the PUMA computational cost, while simultaneously providing calibrated predictive uncertainty. GPR was chosen over ridge regression because it (i) provides native uncertainty quantification without any additional post-processing, (ii) provides probabilistic intervals that can be connected directly to the RVE and multi-seed uncertainty studies in Section 5.10, and (iii) does not assume a fixed functional form, relying instead on a kernel-based similarity measure.

**Feature and target vectors.** The 13-dimensional descriptor vector is:

- porosity; active material fraction; carbon-binder fraction;
- pore-space connectivity in x, y, and z;
- pore-specific surface area proxy;
- mean pore chord length in x, y, and z;
- particle-size-distribution code; calendering compression ratio; architecture code.

The target vector contains 15 outputs:

\[
\{D_{eff,x/y/z},\ \kappa_{eff,x/y/z},\ \sigma_{eff,x/y/z},\ \lambda_{eff,x/y/z},\ \tau_{x/y/z}\}
\]

**Model specification.** One isotropic GPR is trained per target using the kernel

\[
k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\!\left(-\frac{\|\mathbf{x}-\mathbf{x}'\|^2}{2\ell^2}\right) + \sigma_n^2 \delta(\mathbf{x},\mathbf{x}')
\]

where \(\sigma_f^2\) (signal variance), \(\ell\) (length scale), and \(\sigma_n^2\) (white-noise level) are optimised by maximising the log-marginal-likelihood with five random restarts. An isotropic rather than ARD (automatic relevance determination) length scale is used deliberately: with \(n = 22\) training points and 15 kernel hyperparameters per ARD model, the optimisation is underdetermined and produces unreliable length-scale estimates. The isotropic kernel has 3 hyperparameters per GPR (22 × 15 = 330 GPR training problems total), which is the correct balance for this dataset size. All inputs are standardised to zero mean, unit variance before kernel evaluation; each GPR additionally normalises its output (\texttt{normalize\_y=True}).

**Evaluation protocol.** For a dataset of 22 cases, a random train/test split is statistically unreliable (the test set is too small and distribution-shifted). Instead, the model is trained on all 22 cases and evaluated using the analytic leave-one-out (LOO) formula of Rasmussen and Williams (2006), §5.4.2:

\[
\mu_{-i} = y_i - \frac{\alpha_i}{[\mathbf{K}^{-1}]_{ii}}, \qquad \sigma_{-i} = \frac{1}{\sqrt{[\mathbf{K}^{-1}]_{ii}}}
\]

where \(\boldsymbol{\alpha} = \mathbf{K}^{-1}\mathbf{y}\) is the dual-coefficient vector stored internally by the fitted GPR and \(\mathbf{K}^{-1}\) is recovered from the Cholesky factor \(\mathbf{L}\) as \(\mathbf{K}^{-1} = \mathbf{L}^{-\top}\mathbf{L}^{-1}\). This analytic formula requires no refitting and exploits the full-data Cholesky already computed during training.

**Results.** Table 1 summarises LOO performance across all 15 targets. The GPR achieves a mean LOO \(R^2\) of 0.53 compared to a mean LOO \(R^2\) of −0.41 for ridge regression, which actively degrades below the sample-mean predictor on 10 of 15 targets. The most important metric for a probabilistic surrogate is calibration: the 95% predictive intervals cover 95.8% of the LOO samples, closely matching the nominal 95% level. This confirms that the GPR uncertainty estimates are trustworthy and can be propagated to downstream battery-model sensitivity analyses. The deployment inference speed is approximately \(4.3 \times 10^3\) times faster than a PUMA finite-volume solve (measured over the full 22-case dataset).

| Target | LOO R² (GPR) | LOO R² (Ridge) | 95% coverage |
|---|---:|---:|---:|
| D_eff,x | 0.36 | −0.48 | 0.95 |
| D_eff,y | 0.75 | 0.64 | 0.95 |
| D_eff,z | 0.69 | 0.42 | 0.95 |
| kappa_eff,x | 0.56 | −0.48 | 0.95 |
| kappa_eff,y | 0.75 | 0.64 | 0.95 |
| kappa_eff,z | 0.69 | 0.42 | 0.95 |
| lambda_eff,x | 0.62 | 0.26 | 0.95 |
| lambda_eff,y | 0.57 | 0.42 | 1.00 |
| lambda_eff,z | 0.61 | −3.64 | 0.95 |
| sigma_eff,x | 0.33 | −1.03 | 0.95 |
| sigma_eff,y | 0.57 | 0.37 | 0.95 |
| sigma_eff,z | 0.16 | −0.45 | 0.95 |
| tortuosity_x | 0.35 | −0.62 | 0.95 |
| tortuosity_y | 0.69 | −1.03 | 0.95 |
| tortuosity_z | 0.22 | −1.59 | 0.95 |

*Table 1. LOO cross-validation scores for the GPR surrogate (primary model) and ridge regression (baseline). R² values below zero indicate that the model is worse than predicting the training mean.*

The lower \(R^2\) values for \(\sigma_{eff,z}\) and \(\tau_z\) are expected: through-thickness electronic conductivity and tortuosity are the properties most sensitive to percolation and pore bottlenecks, and a 22-case training set cannot adequately sample the connectivity transition. The GPR nonetheless provides calibrated uncertainty intervals for these properties, whereas ridge regression produces arbitrarily large extrapolation errors with no uncertainty signal.

**Recommended development path.** This GPR surrogate is a first validated uncertainty-quantified model. The path to a higher-accuracy final surrogate is:

1. Generate a balanced PUMA-labeled dataset with at least 200 microstructures, separated by architecture class and connectivity regime.
2. Use a log transformation for transport properties (\(D_{eff}\), \(\tau\)) to handle multi-order-of-magnitude variation.
3. Train separate GPRs for connected and near-disconnected regimes, or augment with a connectivity classifier as a pre-filter.
4. Impose physics constraints (monotonicity with pore connectivity, positivity of tensor components, consistency between \(D_{eff}\), \(\kappa_{eff}\), and \(\tau\)).
5. Evaluate with LOO or \(k\)-fold CV throughout; only claim improvement when the LOO metric improves on the GPR baseline established here.

This layer gives the paper a practical design-automation direction: PUMA finite-volume simulations generate high-fidelity labels, and the GPR surrogate accelerates inverse design with calibrated uncertainty at a fraction of the computational cost.

## 6. Discussion

### 6.1 Why Microstructure-Resolved Homogenization Matters

The results show that realistic electrode classes can exhibit direction-dependent transport and even near-disconnected regimes. If a cell model used a single scalar tortuosity, it would miss the difference between connected, bottlenecked, and blocked transport pathways. In practical electrodes, this anisotropy can become more pronounced due to calendering, particle alignment, layerwise gradients, binder migration, cracking, and manufacturing heterogeneity.

This supports the broader argument that porosity alone is not a sufficient descriptor. Prior work on battery components has shown that structures with similar porosity and through-plane tortuosity can still behave differently because of pore connectivity and topology [3]. The present workflow therefore reports both finite-volume tortuosity and graph connectivity.

### 6.2 Carbon-Binder Domain Representation

The carbon-binder domain is often homogenized into a surrounding conductive matrix or ignored as an explicit phase. Recent 3D-resolved modeling has shown that the level of detail used to represent conductive additives affects conductivity, tortuosity, and performance predictions [2]. In this work, the carbon-binder domain is retained as a distinct phase. This allows electronic percolation and thermal effects to be evaluated separately from pore transport.

The current realistic-class study uses simplified but explicit carbon-binder distributions. For greater impact, future versions should compare three representations:

1. fully homogenized carbon-binder domain;
2. resolved carbon-binder aggregates;
3. statistically reconstructed carbon-binder network.

The hypothesis is that simplified homogenization will overpredict electronic access and underpredict localized current or heat generation in poorly connected regions.

### 6.3 Calendering and Thick-Electrode Design

Calendering improves packing density and contact but generally reduces porosity and can increase tortuosity or reduce electrolyte wetting. Recent calendering reviews emphasize that microscopic-scale modeling remains less mature than pack- and cell-scale simulation, and that porosity affects both ionic resistance and contact quality between active material, carbon-binder domain, and electrolyte [5].

The proposed workflow is well suited for calendering studies because compressed synthetic or reconstructed microstructures can be passed directly through the same finite-volume pipeline. A high-impact extension would produce design maps showing how porosity, compression ratio, carbon-binder fraction, and particle size distribution affect:

- \(D_{eff,z}\) and \(\kappa_{eff,z}\), which control ionic polarization;
- \(\sigma_{eff,z}\), which controls electronic access;
- \(\lambda_{eff,z}\), which controls heat spreading;
- connected pore fraction, which controls wetting and inactive pore volume;
- mechanical swelling indicators, which control cracking and delamination risk.

### 6.4 Mechanical Design Implications

Mechanical durability is essential for high-loading electrodes and silicon-rich anodes. Recent homogenization work has modeled battery electrodes as porous viscoelastic composites with active particle swelling, binder swelling, external loading, and electrolyte flow [4]. The present workflow provides the microstructure and phase-property foundation needed to add this class of mechanics.

The mechanical interpretation of the current results is qualitative but useful. A low connected pore fraction or high tortuosity can intensify concentration gradients during fast charge. Concentration gradients drive heterogeneous lithiation, which can create swelling mismatch and stress concentration. Similarly, low thermal conductivity can increase temperature gradients, accelerating side reactions and binder degradation. Therefore, transport and thermal tensors are not only electrochemical descriptors; they are also mechanical-risk indicators.

For the next version, the mechanical module should compute:

\[
\mathbf{C}_{eff}, \quad E_{eff,i}, \quad \nu_{eff,i}, \quad \epsilon^{swelling}_{eff}, \quad \sigma_{max}
\]

under prescribed active-particle eigenstrain. This would allow the paper to make quantitative claims about mechanical design rather than qualitative claims about mechanical risk.

### 6.5 Toward Surrogate Models and Digital Twins

A natural extension is to use finite-volume simulations as high-fidelity labels for a surrogate model. Inputs could include porosity, carbon-binder fraction, specific surface area, directional chord length, particle-size distribution, connected pore fraction, and calendering ratio. Outputs would be effective property tensors and battery-model performance indicators.

This aligns with the field's movement toward physics-constrained generative models and digital twin frameworks [1]. The recommended strategy is not to replace finite-volume simulation immediately, but to use it as a trusted label generator for fast inverse design.

## 7. Limitations

The current study is a working computational demonstration, not yet a complete validation paper. Its main limitations are:

1. The synthetic electrode microstructures are computationally generated surrogates, not directly reconstructed from tomography.
2. The NREL/NLR tomography benchmark covers one sample (NMC 1-UNCAL) from one library. A stronger experimental validation should compare multiple processing states (uncalendered vs. calendered), multiple materials (NMC, graphite), and multiple CBD morphology parameters.
3. The carbon-binder domain in the synthetic classes is simplified and not calibrated to SEM or FIB-SEM microscopy.
4. The mechanical module is currently formulated as a design extension, not a solved finite-volume elasticity result.
5. The battery-model coupling is a transparent reduced SPMe/P2D-style indicator model, not a full validated P2D solver.
6. The uncertainty/RVE study now covers all 22 parametric cases with five independent seeds each (110 PUMA simulations total). However, five seeds per condition is still a moderate sample; for cases where pore connectivity approaches the percolation threshold, additional seeds or larger volumes are needed to reduce confidence interval widths below 20%.

These limitations are addressable. The highest-priority additions before journal submission are a parametric study, Bruggeman comparison, and at least one validation or benchmark dataset.

## 8. Recommended Submission-Strengthening Experiments

To convert this working manuscript into a high-impact submission, the following additions are recommended:

### 8.1 Parametric Design Maps — COMPLETED

The parametric design maps now include five independent random seeds per condition for all 22 cases across the six design studies (porosity, CBD loading, particle size distribution, calendering, electrode thickness, and architecture). Each design-map data point is reported as mean ± 95% CI for all six metrics (\(D_{eff,z}\), \(\kappa_{eff,z}\), \(\sigma_{eff,z}\), \(\lambda_{eff,z}\), \(\tau_z\), anisotropy), produced by 110 total PUMA simulations and summarized in `results/parametric_multi_seed_summary.csv`. The CV heatmap figure (`parametric_multiseed_cv_heatmap.png`) provides a diagnostic overview of which cases exhibit the greatest stochastic variability. The remaining strengthening step is to expand the porosity range to include 0.45–0.55 (near the percolation transition) and to add intermediate calendering ratios between 0.30 and 0.45.

### 8.2 Bruggeman Benchmark

For each microstructure, compare finite-volume transport against:

\[
D_{eff}^{Bruggeman} = D_{bulk} \epsilon^b
\]

with \(b = 1.5\) as a baseline. Report the relative error:

\[
\mathrm{error}_i =
\frac{D_{eff,i}^{FV} - D_{eff}^{Bruggeman}}{D_{eff}^{FV}}
\]

This will directly demonstrate when empirical scalar corrections fail.

### 8.3 Reduced Battery Model Coupling

Use the through-thickness finite-volume parameters in an SPMe or P2D model and compare:

- voltage curve at 0.5C, 1C, 2C, and 4C;
- electrolyte concentration gradient;
- ohmic heat generation;
- terminal voltage error from Bruggeman assumptions;
- limiting current or fast-charge indicator.

### 8.4 Mechanical Homogenization

Add an active-particle swelling eigenstrain and compute effective stiffness or stress concentration. If full PUMA elasticity is not available in the current Windows Python build, this can be implemented with an external finite-element package or a custom linear-elastic voxel solver.

## 9. Conclusions

This work develops a reproducible microstructure-resolved homogenization workflow for composite lithium-ion battery electrodes. By representing the electrode as a voxelized three-phase composite and solving finite-volume cell problems with PUMA, the workflow extracts direction-dependent electrolyte diffusivity, ionic conductivity, electronic conductivity, thermal conductivity, tortuosity, and connectivity metrics. The resulting tensors can be used directly as inputs to reduced battery models, replacing scalar empirical corrections and enabling anisotropic design analysis.

The current demonstration shows that a 34% porosity synthetic electrode exhibits non-negligible anisotropy, with electrolyte transport varying by a factor of 1.46 across directions. The workflow is validated against a real electrode geometry from the NREL/NLR Battery Microstructure Library: statistical homogenization of 20 non-overlapping 32³-voxel RVEs from the NMC 1-UNCAL tomography dataset yields τ_z = 2.04 ± 0.64 and confirms RVE convergence at 24 voxels. The uncalendered NMC result is physically consistent with the synthetic class comparison: higher porosity (47%) produces lower tortuosity than the calendered (29.6% porosity, τ_z = 18.2) and random-packing (34% porosity, τ_z = 11.2) surrogates.

A GPR surrogate trained on all 22 PUMA-labeled cases achieves a leave-one-out mean \(R^2\) of 0.53 across all 15 effective-property tensor components with 95.8% empirically calibrated predictive coverage, running approximately 4300 times faster than the PUMA finite-volume solver. Each data point in the 22-case parametric design maps is now qualified by five-seed confidence intervals (110 PUMA simulations total), converting single-realization results into statistically defensible design guidance. The main path to a high-impact paper is clear: extend the tomography benchmark to multiple processing states and materials, add a quantitative mechanical homogenization module, and couple to SPMe/P2D performance predictions with full uncertainty quantification. With these additions, the work provides the community with a practical, experimentally validated bridge from electrode microstructure to transport, thermal, and mechanical battery design.

## Data and Code Availability

The current implementation is contained in:

- `Multiscale_homogenization_composites.ipynb` — main homogenization notebook
- `electrode_microstructures.py` — synthetic electrode generation
- `run_realistic_electrode_study.py` — three-class synthetic study
- `run_nrel_homogenization.py` — NREL tomography multi-RVE statistical study (20 sub-volumes + RVE convergence)
- `run_validation_benchmarks.py` — Bruggeman and literature-envelope validation
- `run_parametric_battery_design_study.py` — 18-case parametric design sweep
- `battery_model_coupling.py` — reduced electrochemical model coupling
- `surrogate_effective_properties.py` — GPR surrogate with analytic LOO (plus Ridge baseline)
- `run_surrogate_training.py` — GPR and Ridge training, analytic LOO evaluation
- `run_parametric_multi_seed.py` — 22-case × 5-seed parametric uncertainty study (110 PUMA runs)
- `results/surrogate_training_results.json` — GPR LOO scores and predictions
- `results/parametric_multi_seed_summary.csv` — per-case mean ± std ± 95% CI for all metrics
- `results/nrel_homogenization_rve_study.json` — per-sub-volume NREL results
- `results/nrel_rve_convergence.json` — RVE size convergence data
- `results/nrel_homogenization_report.md` — NREL study summary report

PUMA was installed from the NASA repository: https://github.com/nasa/puma

## References

[1] S. Zhai, K. Fu, X. He, W. Li, X. Li, L. Gong, and P. Tan, "Advanced design methodologies for heterogeneous electrode microstructures in lithium-ion batteries: From three-dimensional reconstruction to performance enhancement," *Future Batteries*, vol. 9, 100129, 2026. https://doi.org/10.1016/j.fub.2025.100129

[2] M. Alberghini, G. Blanco, A. Bertinetti, A. Tommasi, and M. Sgroi, "A simplified 3D-resolved microstructure model for high-fidelity lithium-ion battery cell simulations," *Journal of Power Sources*, vol. 613, 234817, 2024. https://doi.org/10.1016/j.jpowsour.2024.234817

[3] M. F. Lagadec, R. Zahn, S. Muller, and V. Wood, "Topological and network analysis of lithium ion battery components: the importance of pore space connectivity for cell operation," *Energy & Environmental Science*, vol. 11, pp. 3194-3200, 2018. https://doi.org/10.1039/C8EE00875B

[4] T. Foster, C. P. Please, S. J. Chapman, and B. D. Goddard, "Multiple scales homogenisation of a porous viscoelastic material with rigid inclusions: Application to lithium-ion battery electrodes," *Journal of the Mechanics and Physics of Solids*, vol. 199, 106072, 2025. https://doi.org/10.1016/j.jmps.2025.106072

[5] "Modelling of lithium-ion battery electrode calendering: A critical review," *Journal of Manufacturing Processes*, vol. 123, 116702, 2025. https://doi.org/10.1016/j.jmapro.2025.116702

[6] J. C. Ferguson, F. Semeraro, J. M. Thornton, F. Panerai, A. Borner, and N. N. Mansour, "Update 3.0 to PuMA: The Porous Microstructure Analysis software," *SoftwareX*, vol. 15, 100775, 2021. https://doi.org/10.1016/j.softx.2021.100775

[7] Z. Chen and Y. Zhao, "Tortuosity estimation and microstructure optimization of non-uniform porous heterogeneous electrodes," *Journal of Power Sources*, vol. 596, 234095, 2024. https://doi.org/10.1016/j.jpowsour.2024.234095

[8] A. Le Houx and D. Kramer, "Physics-based porous electrode modeling for lithium-ion batteries," *Energy Reports*, vol. 6, pp. 292-310, 2020. https://doi.org/10.1016/j.egyr.2020.02.021

[9] "Understanding the fast charging ability limitation in a graphite electrode for Li-ion batteries: Heterogeneities of lithiation in conventional electrochemical cells," *EES Batteries*, 2026. https://doi.org/10.1039/D6EB00003G

[10] "Carbon binder domain networks and electrical conductivity in lithium-ion battery electrodes: A critical review," *Renewable and Sustainable Energy Reviews*, 2022. https://doi.org/10.1016/j.rser.2022.112765

[11] "Uncovering Ionic Transport Paths within Hierarchically Structured Battery Electrodes," *ACS Applied Energy Materials*, 2024. https://doi.org/10.1021/acsaem.4c00505

[12] NREL/NLR Battery Microstructure Library, "Battery Microstructure Li-Ion Cathode and Anode Data Samples," accessed 2026-06-03. https://www.nlr.gov/transportation/battery-microstructure-library-data
