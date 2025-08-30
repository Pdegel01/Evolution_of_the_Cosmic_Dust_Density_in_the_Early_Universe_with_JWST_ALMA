 
        #╔════════════════════════════════════════════════════════════════════════════╗#
        #║                   IMPORTING PROJECT MODULES & LIBRARIES                    ║#
        #╚════════════════════════════════════════════════════════════════════════════╝#

import warnings                                                     # Handle Python warnings

# ▶ Astropy
from astropy.io import fits                                         # Read/write FITS files
from astropy.table import Table                                     # Table handling (catalogs)
from astropy.cosmology import FlatLambdaCDM                         # Planck 2018 cosmology model           

# ▶ Overwrite Planck18 with correct parameters (Planck 2018)
Planck18 = FlatLambdaCDM(
    H0=67.36,
    Om0=0.3153,
    Tcmb0=2.7255,
    name="Planck18"
)
import astropy.units as u                                           # Unit conversions
from astropy.constants import c                                     # Speed of light (in SI units)

# ▶ Matplotlib
import matplotlib.pyplot as plt                                     # Main plotting interface
from matplotlib import gridspec                                     # Grid layout for residuals plot
from matplotlib.colors import LogNorm                               # Log color normalization
from matplotlib.colorbar import Colorbar                            # Colorbar customization

# ▶ Scientific
import numpy as np                                                  # Numerical computing (arrays, math ops…)
from scipy.interpolate import interp1d                              # Interpolation

# ▶ Global config
warnings.simplefilter('ignore')                                     # Ignore warnings during execution

 

        #───────────────────────────────#
        #        MASS ESTIMATION        #
        #───────────────────────────────#

def Mstar_estimation_from_mass_luminosity_relations(Initial_Catalog, relations_by_zbin,
                                output_path_Final_Catalog="/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Outputs/Catalog_MERGED_FINAL_corrected.fits",
                                output_path_Verification="/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Masses_Inference_plots/Mass_estimation_verification.png",
                                output_path_Residuals="/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Masses_Inference_plots/Mass_estimation_residuals.png"):
  
    """
    Estimates the stellar masses from F444W_KRON and redshift,
    using a mass-luminosity relation derived from the observed flux and redshift.
    Fills the columns 'bayes.stellar.m_star_fit' (estimated mass), 'bayes.stellar.m_star_fit_err' (absolute error) 
    and 'bayes.stellar.m_star_best' (best mass).

    Parameters
    ──────────
    Initial_Catalog : astropy.table
        Catalog of galaxies.
    relations_by_zbin : list of dict({'z_min', 'z_max', 'slope', 'intercept', 'sigma'})
        List of dictionaries containing the mass-luminosity relations for each redshift bin (Comes from the function plot_mass_luminosity)
    flux_column : str, optional
        Column name for the flux values (default is 'F444W_KRON').
    z_column : str, optional
        Column name for the redshift values (default is 'z_best' for photometric redshift & spectroscopic redshift).

    Returns
    ───────
    The Catalog corrected with 3 new columns 'bayes.stellar.m_star_fit', 'bayes.stellar.m_star_fit_err' and 'bayes.stellar.m_star_best' (FITS file).
    A plot of the verification of the mass estimation (PNG file).
    A plot of the residuals of the mass estimation (PNG file).
    """

    with fits.open(Initial_Catalog) as hdul:
        Catalog = Table(hdul[1].data)

    flux_column = 'F444W_KRON'
    z_column = 'z_best'

    
    # ▶ Overwrite columns with NaNs (reset previous estimates if any)
    # These two columns will store the estimated stellar masses and their uncertainties
    Catalog['bayes.stellar.m_star_fit'] = np.full(len(Catalog), np.nan)
    Catalog['bayes.stellar.m_star_fit_err'] = np.full(len(Catalog), np.nan)

    # ▶ Create 'best' mass column only if not already present
    # This column stores the most reliable stellar mass estimate: SED-based if available, otherwise flux-based
    if 'bayes.stellar.m_star_best' not in Catalog.colnames:
        Catalog['bayes.stellar.m_star_best'] = np.full(len(Catalog), np.nan)

    # ▶ Interpolate slope, intercept, and scatter (sigma) as functions of redshift
    interp_slope, interp_intercept, interp_sigma = generate_interpolators(relations_by_zbin)

    # ▶ Debug: print the mass-luminosity relation used in each redshift bin
    for r in relations_by_zbin:
        print(r)
        print(f"Bin {r['z_min']} - {r['z_max']} : slope = {r['slope']:.2f}, intercept = {r['intercept']:.2f}")

    # ▶ Apply selection: valid flux, valid redshift within range
    valid_mask = (
        ~np.isnan(Catalog[flux_column]) &
        ~np.isnan(Catalog[z_column]) &
        (Catalog[z_column] <= 9.5) &
        (Catalog[z_column] >= 0.3)
    )

    # ▶ Extract relevant data
    z_vals = Catalog[z_column][valid_mask]
    flux_vals = Catalog[flux_column][valid_mask]  # In mJy

    # ▶ Clip z values to stay within interpolation bounds
    z_centers = np.array([(r['z_min'] + r['z_max']) / 2 for r in relations_by_zbin])
    z_vals_clipped = np.clip(z_vals, z_centers.min(), z_centers.max())

    # ▶ Compute luminosity [L_sun] from flux and luminosity distance
    DL_m = Planck18.luminosity_distance(z_vals).to(u.m).value
    luminosity = ((((4 * np.pi * DL_m**2 * flux_vals * 1e-35) / (1 + z_vals)) * (c / 4.44e-6))) / 3.8285e26

    # ▶ Interpolate mass-luminosity parameters
    slope_vals = interp_slope(z_vals_clipped)
    intercept_vals = interp_intercept(z_vals_clipped)
    sigma_vals = interp_sigma(z_vals_clipped)

    # ▶ Estimate stellar mass
    logL = np.log10(luminosity.to_value())  
    logM = (logL - intercept_vals) / slope_vals
    Mstar = 10 ** logM

    # ▶ Estimate uncertainty on stellar mass
    sigma_logM = np.sqrt(sigma_vals**2)
    Mstar_err = np.log(10) * Mstar * sigma_logM

    # ▶ Store results in table
    Catalog['bayes.stellar.m_star_fit'][valid_mask] = Mstar
    Catalog['bayes.stellar.m_star_fit_err'][valid_mask] = Mstar_err

    # ▶ Fill 'm_star_best' with SED mass if available, otherwise use fitted value
    valid_sed = np.isfinite(Catalog['bayes.stellar.m_star'])
    Catalog['bayes.stellar.m_star_best'][valid_sed] = Catalog['bayes.stellar.m_star'][valid_sed]

    valid_fit = np.isfinite(Catalog['bayes.stellar.m_star_fit']) & ~np.isfinite(Catalog['bayes.stellar.m_star_best'])
    Catalog['bayes.stellar.m_star_best'][valid_fit] = Catalog['bayes.stellar.m_star_fit'][valid_fit]

    # ▶ Summary
    print(f"Number of galaxies with SED mass      : {np.sum(np.isfinite(Catalog['bayes.stellar.m_star']))}")
    print(f"Number of galaxies without SED mass   : {np.sum(np.isnan(Catalog['bayes.stellar.m_star']))}")
    print(f"Total with m_star_best filled         : {np.sum(np.isfinite(Catalog['bayes.stellar.m_star_best']))}")

    # ▶ Save final catalog
    Catalog.write(output_path_Final_Catalog, overwrite=True)
    print(f"\nFile saved: {output_path_Final_Catalog}")

    # ▶ Compute the mean absolute error and mean relative error on log(M*)
    valid_mask = np.isfinite(Catalog['bayes.stellar.m_star_fit']) & np.isfinite(Catalog['bayes.stellar.m_star_fit_err'])

    if np.sum(valid_mask) > 0:
        mean_err_abs = np.mean(Catalog['bayes.stellar.m_star_fit_err'][valid_mask])  # In solar masses
        mean_err_logM = np.mean(np.log10(1 + Catalog['bayes.stellar.m_star_fit_err'][valid_mask] / Catalog['bayes.stellar.m_star_fit'][valid_mask]))  # In dex approx.

        print(f"\n Mean absolute error on M* estimation : {mean_err_abs:.2e} M_solaire")
        print(f" Mean relative error on log(M*) estimation : {mean_err_logM:.3f} dex")

    # ▶ Prepare mass arrays for plotting
    logM_fit_all = np.log10(Catalog['bayes.stellar.m_star_fit'])
    logM_true_all = np.log10(Catalog['bayes.stellar.m_star'])

    valid_all = np.isfinite(logM_fit_all) & np.isfinite(logM_true_all)
    logM_fit_all = logM_fit_all[valid_all]
    logM_true_all = logM_true_all[valid_all]

    # ▶ Compute bias and scatter
    delta_logM   = logM_fit_all - logM_true_all
    mean_delta   = np.mean(delta_logM)
    sigma_delta  = np.std(delta_logM)
    print(f"\n⟨Δlog₁₀ M*⟩  = {mean_delta:.3f} dex")
    print(f"σ(Δlog₁₀ M*) = {sigma_delta:.3f} dex")

    # ▶ Plot: Estimated vs True log(M*)
    plt.figure(figsize=(8, 6))
    fig = plt.gcf()
    ax = plt.gca()
    ax.set_facecolor('white')
    for spine in ax.spines.values():
        spine.set_color('black')
    fig.patch.set_facecolor('white')
    ax.tick_params(colors='black')
    ax.xaxis.label.set_color('black')
    ax.yaxis.label.set_color('black')

    # ▶ Hexbin plot
    hb = plt.hexbin(
        logM_true_all,
        logM_fit_all,
        gridsize=40,
        cmap='coolwarm',
        mincnt=1,
        norm=LogNorm()
    )

    plt.plot([1, 14], [1, 14], '--', color='black')
    plt.xlabel(r'$\log_{10}({M_*}_{\mathrm{real}} / M_{\odot})$', fontsize=18)
    plt.ylabel(r'$\log_{10}({M_*}_{\mathrm{estimated}} / M_{\odot})$', fontsize=18)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.xlim(6, 12)
    plt.ylim(6, 12)

    cb = plt.colorbar(hb)
    cb.outline.set_edgecolor('black')
    cb.ax.yaxis.set_tick_params(color='black')
    cb.ax.tick_params(colors='black', labelsize=18)
    cb.set_label(r'$N_{\mathrm{gal.}}$', fontsize=18, color='black')

    plt.savefig(output_path_Verification, dpi=300, bbox_inches='tight')

    plot_residuals_analysis(
        logM_true_all,
        logM_fit_all,
        output_path=output_path_Residuals
    )

    return Catalog


# ▶ Generate interpolators for the mass-luminosity relations
def generate_interpolators(relations_by_zbin):

    """
    Generate interpolators for the mass-luminosity relations.

    Parameters
    ──────────
    relations_by_zbin : list of dict({'z_min', 'z_max', 'slope', 'intercept', 'sigma'})
        List of dictionaries containing the mass-luminosity relations for each redshift bin.

    Returns
    ───────
    interp_slope : callable
        Interpolator for the slope of the mass-luminosity relation.
    interp_intercept : callable
        Interpolator for the intercept of the mass-luminosity relation.
    interp_sigma : callable
        Interpolator for the standard deviation of the mass-luminosity relation.
    """

    
    z_centers = np.array([(r['z_min'] + r['z_max']) / 2 for r in relations_by_zbin])
    slopes = np.array([r['slope'] for r in relations_by_zbin])
    intercepts = np.array([r['intercept'] for r in relations_by_zbin])
    sigmas = np.array([r['sigma'] for r in relations_by_zbin])

    # ▶ Interpolation
    interp_slope = interp1d(z_centers, slopes, kind='linear', fill_value='extrapolate')
    interp_intercept = interp1d(z_centers, intercepts, kind='linear', fill_value='extrapolate')
    interp_sigma = interp1d(z_centers, sigmas, kind='linear', fill_value='extrapolate')

    return interp_slope, interp_intercept, interp_sigma


# ▶ Plot residuals (fit - true)
def plot_residuals_analysis(logM_true_all, logM_fit_all, output_path):
   
    """
    Plot the residuals of the mass estimation.

    Parameters
    ──────────
    logM_true_all : array-like
        True log(M*) values.
    logM_fit_all : array-like
        Fitted log(M*) values.

    Returns
    ───────
    Residuals plot (PNG file).
    """
        
    delta_logM = logM_fit_all - logM_true_all

    fig = plt.figure(figsize=(12, 10))
    fig.patch.set_facecolor('white')

    gs = gridspec.GridSpec(2, 2, width_ratios=[3, 1], height_ratios=[1, 3],
                            wspace=0.05, hspace=0.05)

    ax_main = plt.subplot(gs[1, 0])
    ax_xhist = plt.subplot(gs[0, 0], sharex=ax_main)
    ax_yhist = plt.subplot(gs[1, 1], sharey=ax_main)

    sc = ax_main.hexbin(logM_true_all, delta_logM, gridsize=40, cmap="coolwarm", 
                        norm=LogNorm(vmin=1), mincnt=1)

    ax_main.axhline(0, color="black", linestyle="--", lw=2.5)

    for ax in [ax_main, ax_xhist, ax_yhist]:
        ax.set_facecolor('white')
        ax.tick_params(colors='black')
        for spine in ax.spines.values():
            spine.set_color('black')

    ax_main.xaxis.label.set_color('black')
    ax_main.yaxis.label.set_color('black')

    ax_main.set_xlabel(r"$\log_{10}(M_*^{\mathrm{real}} / M_\odot)$", fontsize=23)
    ax_main.set_ylabel(r"$\Delta \log_{10}(M_*)$", fontsize=23)

    ax_main.tick_params(axis='both', labelsize=23)
    ax_xhist.tick_params(axis='x', labelsize=23)
    ax_yhist.tick_params(axis='y', labelsize=23)

    ax_xhist.hist(logM_true_all, bins=40, color='gray')
    ax_xhist.axis("off")

    ax_yhist.hist(delta_logM, bins=40, orientation='horizontal', color='gray')
    ax_yhist.axhline(0, color="black", linestyle="--", lw=2.5)
    ax_yhist.axis("off")

    cbar = fig.colorbar(sc, ax=ax_main, orientation="vertical", fraction=0.1, pad=0.05)
    cbar.outline.set_edgecolor('black')
    cbar.ax.tick_params(colors='black', labelsize=23)
    cbar.set_label(r'$N_{\mathrm{gal.}}$', fontsize=27, color='black')
    cbar.ax.yaxis.label.set_position((0.5, 1.05)) 

    plt.savefig(output_path, dpi=300, bbox_inches='tight')


