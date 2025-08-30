   
        #╔════════════════════════════════════════════════════════════════════════════╗#
        #║                   IMPORTING PROJECT MODULES & LIBRARIES                    ║#
        #╚════════════════════════════════════════════════════════════════════════════╝#

import warnings                                                     # Handle Python warnings

# ▶ Astropy
from astropy.io import fits                                         # Read/write FITS files
from astropy.table import Table                                     # Table loading (FITS catalogs)
from astropy.cosmology import FlatLambdaCDM                         # Planck 2018 cosmology model

# Overwrite Planck18 with correct parameters (Planck 2018) (The Planck18 model is not available in astropy)
Planck18 = FlatLambdaCDM(
    H0=67.36,
    Om0=0.3153,
    Tcmb0=2.7255,
    name="Planck18"
)         # Planck 2018 cosmology model

# ▶ Matplotlib
import matplotlib.pyplot as plt                                     # Main plotting interface
from matplotlib.colors import LogNorm                               # Color normalization (log scale)
from matplotlib.ticker import LogFormatter, LogLocator              # Log colorbar formatting
from matplotlib.lines import Line2D                                 # Custom line artists

# ▶ Scientific
import numpy as np                                                  # Fast numerical computing (arrays, masks…)

# ▶ Global config
warnings.simplefilter('ignore')                                     # Ignore warnings during plotting

        #──────────────────────────────────# 
        #       Redshift Distribution      #
        #──────────────────────────────────#

def plot_redshift_distribution(file_aspecs, file_goods,
                               output_path_redshift_distribution="/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Catalog_plots/Redshift_Distribution.png"):
   
    """
    Plot the redshift distribution (photometric & spectroscopic) of the ASPECS and GOODS catalogues. 

    Parameters
    ──────────
    file_aspecs : path-like
        ASPECS catalogue (FITS file).
    file_goods : path-like
        GOODS catalogue (FITS file).

    Returns
    ───────
    Histogram of redshifts (photometric & spectroscopic) (PNG file).
    """

    aspecs_table = Table.read(file_aspecs)
    goods_table = Table.read(file_goods)

    # ▶ Total z_best (black)
    z_aspecs = np.asarray(aspecs_table['z_best'])
    z_goods = np.asarray(goods_table['z_best'])
    z_total = np.concatenate([z_aspecs, z_goods])
    z_total = z_total[~np.isnan(z_total)]

    # ▶ Total z_spec (red)
    mask_spec_aspecs = (aspecs_table['source_z'] == 'spec')
    mask_spec_goods = (goods_table['source_z'] == 'spec')
    z_spec_aspecs = np.asarray(aspecs_table['z_best'][mask_spec_aspecs])
    z_spec_goods = np.asarray(goods_table['z_best'][mask_spec_goods])
    z_spec = np.concatenate([z_spec_aspecs, z_spec_goods])
    z_spec = z_spec[~np.isnan(z_spec)]

    # ▶ Plot
    plt.figure(figsize=(8, 5))
    plt.hist(z_total, bins=1200, color='black', zorder=2, label='z_best (total)')
    plt.hist(z_spec, bins=1200, color='red', alpha=1, zorder=3, label='z_spec')
    plt.xlabel('$z$', fontsize=14)
    plt.ylabel(r'$N_{\mathrm{gal.}}$', fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.xlim(0, 10)
    plt.grid(True, linestyle='--', alpha=0.2, zorder=1)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path_redshift_distribution, dpi=300, bbox_inches='tight')
    plt.close()

        #──────────────────────────────────# 
        #        Mass vs Redshift          #
        #──────────────────────────────────#

    # ▶ Scatter plot
def plot_mass_vs_redshift_scatter_style(redshift, stellar_mass,
                                        output_path_scatter_style = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Catalog_plots/Mass_vs_Redshift.png"):
 
    """
    Plot the stellar mass vs redshift of the selected catalogue. 

    Parameters
    ──────────
    redshift : array-like
        Redshift values.
    stellar_mass : array-like
        Stellar mass values (M_sun).

    Returns
    ───────
    Stellar mass vs redshift plot (PNG file).
    """
    
    # ▶ Plot
    plt.figure(figsize=(8, 5))
    plt.scatter(redshift, np.log10(stellar_mass), s=9, color='none', marker='o', edgecolor='k', zorder=1)
    plt.scatter(redshift, np.log10(stellar_mass), s=9, alpha=0.8, color='red', marker='o', edgecolor='none', zorder=2)
    plt.xlabel('$z$', fontsize=17)
    plt.ylabel(r'$\log_{10}(M_* / M_{\odot}) [M_{\odot}]$', fontsize=17)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.xlim(0, 10)
    plt.ylim(6, 12)
    plt.grid(True, linestyle='--', alpha=0.2, zorder=1)
    plt.savefig(output_path_scatter_style, dpi=300, bbox_inches='tight')
    plt.close()

    # ▶ Hexbin plot
def plot_mass_vs_redshift_hexbin_style(redshift, stellar_mass,
                                        output_path_hexbin_style = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Catalog_plots/Mass_vs_Redshift_hexbin_style.png"):
   
    """
    Plot the stellar mass vs redshift of the selected catalogue. 

    Parameters
    ──────────
    redshift : array-like
        Redshift values.
    stellar_mass : array-like
        Stellar mass values (M_sun).

    Returns
    ───────
    Stellar mass vs redshift plot (PNG file).
    """
    
    plt.figure(figsize=(8, 5))

    # ▶ Data cleaning
    mask = np.isfinite(redshift) & np.isfinite(stellar_mass) & (stellar_mass > 0)
    redshift = redshift[mask]
    stellar_mass = stellar_mass[mask]

    # Hexbin
    hb = plt.hexbin(redshift, np.log10(stellar_mass), gridsize=52, cmap='Reds',
                    norm=LogNorm(vmin=1, vmax=100), linewidths=0, alpha=0.9, mincnt=1)

    # ▶ Colorbar
    cb = plt.colorbar(hb, format=LogFormatter(10, labelOnlyBase=False))
    cb.set_label(r'$N_{\mathrm{gal.}}$', fontsize=16)

    # ▶ Labels
    plt.xlabel('$z$', fontsize=17)
    plt.ylabel(r'$\log_{10}(M_* / M_{\odot})$ $[M_{\odot}]$', fontsize=17)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.xlim(0, 10)
    plt.ylim(6, 12)
    plt.grid(True, linestyle='--', alpha=0.2, zorder=1)
    plt.savefig(output_path_hexbin_style, dpi=300, bbox_inches='tight')
    plt.close()


        #─────────────────────────────────────#
        #           Comoving volume           #
        #─────────────────────────────────────#

def compute_comoving_volume(z_min, z_max, survey_area_sr):

    """
    Calculate the comoving volume in Mpc³ for a redshift bin.

    Parameters
    ──────────
    z_min : float
        Minimum redshift of the bin.
    z_max : float
        Maximum redshift of the bin.
    survey_area_sr : float
        Survey area in steradians.
    
    Returns
    ───────
    Comoving volume in Mpc³.
    """

    # ▶ Calculate the comoving volume
    vol = Planck18.comoving_volume(z_max) - Planck18.comoving_volume(z_min)

    # ▶ Extracts the numerical value without units
    vol_value = vol.value 
    return vol_value * survey_area_sr / (4 * np.pi) # Mpc³


        #────────────────────────────────────────────#
        #         Schechter function for SMF         #
        #────────────────────────────────────────────#

# [From Schechter (1976)]
def schechter_function(logM, M_star_log, log_phi_star, alpha):
    """
    Schechter function for the stellar mass function (SMF) in log space (dex⁻¹).

    Parameters
    ──────────
    logM : float or array-like
        Logarithm of stellar mass (in dex).
    logM_star : float
        log10(M*) — characteristic mass.
    log_phi_star : float
        log10(φ*) — normalization of the SMF.
    alpha : float
        Low-mass end slope.

    Returns
    ───────
    float or array-like
        Value of the stellar mass function SMF(M).
    """
    M = 10 ** logM
    M_star = 10 ** M_star_log
    phi_star = 10 ** log_phi_star
    return phi_star * (M / M_star) ** (alpha + 1) * np.exp(-M / M_star) * np.log(10)


        #────────────────────────────────────────────#
        #      Double Schechter function for SMF     #
        #────────────────────────────────────────────#

# [Extension of Schechter (1976) with two components]
def double_schechter(logM, M_star_log,
                     log_phi1, alpha1,
                     log_phi2, alpha2):
    """
    Double Schechter function for the stellar mass function (SMF) in log space (dex⁻¹).

    Parameters
    ──────────
    logM : float or array-like
        Logarithm of stellar mass (in dex).
    M_star_log : float
        log10(M*) — characteristic mass.
    log_phi1 : float
        log10(φ₁) — normalization of the first component.
    alpha1 : float
        Low-mass slope of the first component.
    log_phi2 : float
        log10(φ₂) — normalization of the second component.
    alpha2 : float
        Low-mass slope of the second component.

    Returns
    ───────
    float or array-like
        Value of the stellar mass function SMF(M), as the sum of two Schechter components.
    """
    M = 10**logM
    M_star = 10**M_star_log
    ln10 = np.log(10)

    term1 = 10**log_phi1 * (M/M_star)**(alpha1+1)
    term2 = 10**log_phi2 * (M/M_star)**(alpha2+1)

    return ln10 * (term1 + term2) * np.exp(-M/M_star)


        #────────────────────────────────────────────#
        #         Mass functions for Aspecs & GOODS  #
        #────────────────────────────────────────────#

def Masses_functions(catalog_aspecs, catalog_goods,
                   output_path_mass_function = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Catalog_plots/Masses_functions.png"):

    """
    Calculate the stellar mass function (SMF) for a given redshift bin using Parameters from Weaver+23 & Weibel+24.

    Parameters
    ──────────
    catalog_aspecs : str
        Path to the ASpecs catalog (FITS file).
    catalog_goods : str
        Path to the GOODS catalog (FITS file).
    
    Returns
    ───────
    Tuple of arrays:
        - z_combined : Array of redshifts.
        - logM_combined : Array of stellar masses in dex.
    """

    # ▶ Schechter function Parameters using Quiescent Galaxy (QG) and Star Forming Galaxy (SFG)
    # from Weaver+23 up to z = 3 & Weibel+24 up to z = 9.5
    params_global1QG_SFG = {(0.3, 0.6): [10.915, -3.152, -1.409, -3.005, -0.513],
                    (0.6, 1.0): [10.991, -3.126, -1.354, -3.133, -0.62],
                    (1.0, 1.6): [11.0, -3.143, -1.33, -3.469, -0.51],
                    (1.6, 2.3): [10.826, -3.551, -1.472, -3.351, -0.22],
                    (2.3, 3.2): [10.97, -3.62, -1.46, -3.569, 0.07]}
    params_global2QG_SFG = {(3.2, 4.2): [11.025, -4.496, -1.818],
                    (4.2, 5.5): [10.364, -4.132, -1.85],
                    (5.5, 7.5): [10.005, -4.312, -1.94],
                    (7.5, 9.5): [10.0, -4.896, -2.078]}

    # ▶ Schechter function Parameters using Quiescent Galaxy (QG)
    # Only from Weaver+23
    params_global1QG = {(0.3, 0.6): [10.893, -5.319, -1.888, -3.036, -0.569],
                    (0.6, 1.0): [10.885, -5.845, -2.01, -3.021, -0.465],
                    (1.0, 1.6): [10.63, -5.921, -2.01, -3.155, 0.11]}
    params_global2QG = {(1.6, 2.3): [10.484, -3.657, 0.59],
                    (2.3, 3.2): [10.33, -4.247, 1.3]}

    # ▶ Completeness limits
    completeness_limits = {
        (0.3, 0.6): 7.51,
        (0.6, 1.0): 7.76,
        (1.0, 1.6): 7.88,
        (1.6, 2.3): 8.04,
        (2.3, 3.2): 8.16,
        (3.2, 4.2): 8.27,
        (4.2, 5.5): 8.44,
        (5.5, 7.5): 8.53,
        (7.5, 9.5): 8.64
    }

    def load_catalog_from_fits(path):
        # ▶ Load FITS catalog and extract redshift and stellar mass
        tab = Table.read(path)
        z = np.array(tab['z_best'])
        mstar = np.array(tab['bayes.stellar.m_star_best'])
        m_mask = mstar > 0
        return z[m_mask], np.log10(mstar[m_mask])

    # ▶ Load ASPECS and GOODS catalogs
    z_aspecs, logM_aspecs = load_catalog_from_fits(catalog_aspecs)
    z_goods, logM_goods = load_catalog_from_fits(catalog_goods)

    # ▶ Combine redshifts and stellar masses from both catalogs
    z_combined = np.concatenate([z_aspecs, z_goods])
    logM_combined = np.concatenate([logM_aspecs, logM_goods])

    # ▶ Compute survey areas in square degrees and steradians
    total_area_arcsec2_goods = 156405 - 43313.2
    survey_area_deg2_goods = total_area_arcsec2_goods / (3600.0**2)
    total_area_arcsec2_aspecs = 8350
    survey_area_deg2_aspecs = total_area_arcsec2_aspecs / (3600.0**2)
    survey_area_sr_total = (survey_area_deg2_aspecs + survey_area_deg2_goods) * (np.pi / 180.0)**2

    # ▶ Define redshift and stellar mass bins
    redshift_bins = [
        (0.3, 0.6),
        (0.6, 1.0),
        (1.0, 1.6),
        (1.6, 2.3),
        (2.3, 3.2),
        (3.2, 4.2),
        (4.2, 5.5),
        (5.5, 7.5),
        (7.5, 9.5)
    ]
    mass_bins = np.arange(6.7, 12.5, 0.5)

    # ▶ Set up figure and subplots
    fig, axs = plt.subplots(3, 3, figsize=(13.5, 10.5), sharex=False, sharey=False)
    fig.patch.set_facecolor('white')
    axs = axs.flatten()
    plt.subplots_adjust(hspace=0.0, wspace=0.0, left=0.05, right=0.98, top=0.98, bottom=0.05)

    for idx, (zmin, zmax) in enumerate(redshift_bins):
        ax = axs[idx]
        
        # ▶ Select sources within current redshift bin
        mask = (z_combined >= zmin) & (z_combined < zmax)
        if np.sum(mask) == 0:
            continue

        # ▶ Compute histogram of stellar mass and volume
        values = logM_combined[mask]
        counts, edges = np.histogram(values, bins=mass_bins)
        bin_centers = 0.5 * (edges[1:] + edges[:-1])
        dlogM = edges[1] - edges[0]
        volume = compute_comoving_volume(zmin, zmax, survey_area_sr_total)

        # ▶ Estimate SMF (phi) and its error
        phi = counts / (dlogM * volume)
        phi_err = np.sqrt(counts) / (dlogM * volume)

        # ▶ Keep only non-zero bins
        valid = phi > 0
        bin_centers = bin_centers[valid]
        phi = phi[valid]
        phi_err = phi_err[valid]

        # ▶ Plot SMF data points with error bars
        err = ax.errorbar(
            bin_centers, phi, yerr=phi_err,
            fmt='o', color='#30CFC2', ecolor='gray',
            elinewidth=1.3, capsize=3,
            markeredgecolor='white', markeredgewidth=2.5,
            markersize=15, lw=2
        )

        # ▶ Manually set cap line thickness
        for cap in err[1]:
            cap.set_linewidth(0.5)

        # ▶ Create x-axis for model curves
        x_vals = np.linspace(7.2, 12.0, 300)

        # ▶ Plot QG + SFG model
        if (zmin, zmax) in params_global1QG_SFG:
            M_star, log_phi1, a1, log_phi2, a2 = params_global1QG_SFG[(zmin, zmax)]
            phi_model = double_schechter(x_vals, M_star, log_phi1, a1, log_phi2, a2)

        elif (zmin, zmax) in params_global2QG_SFG:
            M_star, log_phi, a = params_global2QG_SFG[(zmin, zmax)]
            phi_model = schechter_function(x_vals, M_star, log_phi, a)

        else:
            phi_model = None

        # ▶ Plot QG + SFG curve
        if phi_model is not None:
            ax.plot(x_vals, phi_model, color='black', linestyle='--', linewidth=2.5)

        # ▶ Plot QG-only model
        if (zmin, zmax) in params_global1QG:
            M_star, log_phi1, a1, log_phi2, a2 = params_global1QG[(zmin, zmax)]
            phi_model = double_schechter(x_vals, M_star, log_phi1, a1, log_phi2, a2)

        elif (zmin, zmax) in params_global2QG:
            M_star, log_phi, a = params_global2QG[(zmin, zmax)]
            phi_model = schechter_function(x_vals, M_star, log_phi, a)

        else:
            phi_model = None

        # ▶ Plot QG-only curve
        if phi_model is not None:
            ax.plot(x_vals, phi_model, color='red', linestyle='--', linewidth=2.5)

        # ▶ Plot completeness limit as shaded area
        mass_limit_low = completeness_limits.get((zmin, zmax))
        ax.axvspan(7.3, mass_limit_low, color='gray', alpha=0.15, zorder=0)

        # ▶ Set axis scales and limits
        ax.set_yscale('log')
        ax.set_xlim(7.3, 12.2)
        ax.set_ylim(1e-6, 1e-1)

        # ▶ Set axis labels conditionally
        if idx % 3 == 0 and idx not in [0, 6]:
            ax.set_ylabel(r'$\Phi_{\mathrm{SMF}}\ (M_*)\ [\mathrm{Mpc^{-3}\ dex^{-1}}]$', fontsize=32, family='serif')
        if idx >= 6 and idx not in [6, 8]:
            ax.set_xlabel(r'$\log_{10}\, (M_* / M_{\odot})\ [M_{\odot}]$', fontsize=32, family='serif')

        # ▶ Set tick parameters
        ax.tick_params(axis='both', which='major', labelsize=21)
        if idx in [6, 7, 8]:
            ax.set_xticks([8, 9, 10, 11, 12])
        if idx not in [0, 3, 6]:
            ax.set_yticklabels([])

        from matplotlib.ticker import FuncFormatter
        from matplotlib.ticker import LogFormatterMathtext

        # ▶ Custom formatter to hide '10⁻¹' and keep scientific notation (10^x) on subplots 4 and 7
        # ▶ Custom formatter to hide '10⁻¹' and keep scientific notation (10^x) on subplots 4 and 7
        if idx in [3, 6]:
            class CustomLogFormatter(LogFormatterMathtext):
                def __call__(self, x, pos=None):
                    if np.isclose(x, 1e-1):
                        return ''  # Hide the label for 10^-1
                    return super().__call__(x, pos)

            ax.yaxis.set_major_formatter(CustomLogFormatter(base=10, labelOnlyBase=False))

        # ▶ Add minor ticks for log-scale
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10)*0.1, numticks=100))
        ax.tick_params(axis='y', which='minor', length=2, width=1, color='gray')

        # ▶ Define legend entries
        legend_elements = [
            Line2D([0], [0], marker='o', color='#30CFC2', markerfacecolor='#30CFC2',
                   markeredgecolor='white', markeredgewidth=2.5, markersize=15, linestyle='',
                   label=r'ASPECS + GOODS-S'),
            Line2D([0], [0], color='black', lw=2.5, linestyle='--', label=r'SFG + QG'),
            Line2D([0], [0], color='red', lw=2.5, linestyle='--', label=r'QG'),
        ]

        # ▶ Add legend on the last subplot only
        if idx == len(redshift_bins) - 1:
            fig.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(0.7, -0.06),
                       fontsize=22, frameon=False, fancybox=False,
                       framealpha=0.8, edgecolor='gray', labelcolor='black')

        # ▶ Add redshift bin label inside each subplot
        ax.text(0.95, 0.05, f'{zmin} < z < {zmax}',
                transform=ax.transAxes, ha='right', va='bottom', fontsize=19,
                bbox=dict(facecolor='white', alpha=0.8, pad=4))

        # ▶ Set background and axis colors
        ax.set_facecolor('white')
        ax.tick_params(colors='black')
        ax.xaxis.label.set_color('black')
        ax.yaxis.label.set_color('black')
        for spine in ax.spines.values():
            spine.set_edgecolor('black')

    # ▶ Save figure to file
    plt.savefig(output_path_mass_function, dpi=300, bbox_inches='tight')
    plt.close()