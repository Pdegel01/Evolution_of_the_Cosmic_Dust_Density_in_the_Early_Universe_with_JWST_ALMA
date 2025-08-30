# Evolution of the Cosmic Dust Density in the Early Universe with JWST & ALMA

This repository contains the analysis pipeline developed during my M2 internship at CEA Paris-Saclay, aiming to measure and interpret the evolution of the cosmic dust mass density (ρ_dust) from z ∼ 0.3 to z ∼ 7.5.  
The method extends the stacking analysis of Magnelli et al. (2020) to JWST-selected galaxies in the ASPECS HUDF and GOODS-S ALMA maps. After catalog cleaning and stellar mass completeness estimation, the program sums the millimeter flux of galaxies in (z, M*) bins, converts it to dust mass, and divides by the corresponding comoving volume. The resulting ρ_dust evolution is then compared to literature measurements and theoretical models.

---

## General structure

The project is organized into two main directories:

**DATA/** - Contains all the necessary elements and outputs from the analysis:

- **Inputs/** - Source catalogs, observational maps, PSF, etc.  
- **Analytical models/** - Analytical models of cosmic dust density evolution from the literature.  
- **Outputs/** - Stacking results, tables.  

**Program/** - Contains the main code, organized into three files:

- *Input.py* - Defines all paths to input files and selects the function to execute.  
- *Processing.py* - Defines the parameters on which the selected function depends.  
- **functions/** - Contains all the individual functions executable via `Input.py`.

---

## Functions description

### *Data_Merging_and_Cleaning.py*  
Merges photometric, Bayesian stellar mass, and spectroscopic redshift catalogs into a single dataset.  
Performs cross-matching by galaxy ID, applies a priority scheme for spectroscopic redshifts, selects the best redshift (`z_best`), and applies science cuts to keep only robust detections.  
Computes survey areas with HEALPix, produces diagnostic plots (magnitude histograms, sky maps), and outputs a final reduced FITS catalog for stacking.

---

### *Catalog_Visualization.py*  
Generates diagnostic plots and statistical summaries for the input catalogs (ASPECS & GOODS):  

- Redshift distributions (photometric vs. spectroscopic).  
- Stellar mass vs. redshift plots (scatter & hexbin).  
- Comoving volume calculations per redshift bin.  
- Schechter and double Schechter SMF implementation.  
- Mass function plots per redshift bin with completeness limits and model curves from Weaver+23 and Weibel+24.

---

### *Mass_Luminosity_Relation.py*  
Builds the stellar mass-luminosity relation in multiple redshift bins using Kron fluxes (F444W & F160W).  
Converts observed fluxes to rest-frame luminosities with Planck18 cosmology.  
Produces hexbin density plots with optional KDE contours for well-detected F160W sources.  
Fits a linear relation in log-log space per redshift bin, computes residual scatter (σ), and derives mass completeness limits from flux cuts.  
Overlays regression lines, scatter envelopes, and completeness zones on each subplot.  
Outputs a multi-panel figure and returns slope/intercept/σ for each bin.

---

### *Masses_Inference.py*  
Estimates stellar masses from fluxes via the redshift-dependent mass-luminosity relation.  
Adds results to the catalog and plots:  
1. Estimated vs. SED mass.  
2. Residuals with marginals.

---

### *PB_Filtering_and_Protocluster.py*  
Filters ASPECS and GOODS catalogs using Primary Beam (PB) thresholds and polygon exclusion for the protocluster region.  
Adds missing sources, interpolates PB values at galaxy positions, and outputs filtered catalogs.  
Includes functions to export GOODS coordinates as `.reg`/`.csv` and to plot a sky map with highlighted sources and exclusion zones.

---

### *Stacking.py*  
Performs cumulative stacking on ASPECS & GOODS mm maps across (z, M*) bins.  
Extracts cutouts, performs PSF-normalized aperture photometry, converts flux → M_dust (CMB-corrected) → ρ_dust via comoving volume, then stacks density stamps.  
Estimates background with random apertures, computes uncertainties & SNR, replaces the outer ring by residual background for display, and outputs grid figures per survey + CSVs merged into `Data_Stacking_final.csv`.

---

### *Cumulative_rho.py*  
Computes and plots the cumulative comoving dust density ρ_dust(M*>M, z) from the stacking CSVs.  
Applies mass-completeness cuts, then integrates fdust(M)×SMF above logM_min using literature SMF parameters to generate parameterized curves (A,B) from the data.

- **Local fit**: MCMC (A,B) per z-bin using Mortlock+15/Weibel+24 SMFs.  
- **Global fit**: MCMC evolution of logA(z) and B(z).  

Figures show detections/limits, completeness shading, literature curves, and local/global fits.

---

### *Dust_Evolution.py*  
Measures and plots the evolution of the comoving dust density ρ_dust (ASPECS/GOODS) as a function of lookback time from stacking results, with model and literature comparisons(Popping+17, Gioannini+17, Aoyama+18, Li+19 ± ejecta, Parente+23, Yates+24).

**plot_rho_dust_vs_redshift(results_stacking_path, output_path):**  
- Loads stacking CSV , applies mass completeness cuts per z-bin, selects a representative point (inverse-variance weighting, inter-survey scatter in error).  
- Converts z → lookback time (Planck18), sets horizontal/vertical error bars.  
- plot analytical curves with three t_depl/δ_GDR assumptions.  
- Adds literature points and local estimates.  
- Formats and saves the figure.

**Simulations_comparisons(results_stacking_path, simu1..simu6, output_path):**  
- Same point extraction as above.  
- Plots predictions from simulations .  
- Adds literature data and local fit.  
- Formats and saves.

Outputs: 2 figures (observed evolution + error envelope; comparison with simulations).  
Key assumptions: Planck18 cosmology, completeness cuts, parametric t_depl and δ_GDR.

---

### *Parameters_extrapolation.py*  
Interpolates Schechter function parameters (single/double) to match z-bins for final figure curves.

1. **Weaver+23 - QG **: Interpolates Table C.3 in log10(1+z).  
2. **Weaver+23 - SFG + QG **: Interpolates Table C.1 in log10(1+z).  
3. **Mortlock+15 + Weibel+23 - SFG**: Combines low/high-z, interpolates, fixes logM* = 10 for z>6.5.  
4. **Mortlock+15 - Single (SFG)**: Interpolates in log10(1+z).  
5. **Weibel+23 - Single (SFG)**: Interpolates averages, fixes logM* = 10 for z>6.5.
