
        #╔════════════════════════════════════════════════════════════════════════════╗#
        #║                   IMPORTING PROJECT MODULES & LIBRARIES                    ║#
        #╚════════════════════════════════════════════════════════════════════════════╝#

import warnings                                                     # Handle Python warnings

# ▶ Astropy
from astropy.cosmology import FlatLambdaCDM                         # Planck 2018 cosmology model           

# Overwrite Planck18 with correct parameters (Planck 2018)
Planck18 = FlatLambdaCDM(
    H0=67.36,
    Om0=0.3153,
    Tcmb0=2.7255,
    name="Planck18"
)
import astropy.units as u                                           # Unit conversions and handling

# ▶ Matplotlib
import matplotlib.pyplot as plt                                     # Main plotting interface
from matplotlib.colors import LogNorm                               # Log color normalization
from matplotlib.ticker import LogFormatter, MultipleLocator         # Tick formatting and minor ticks
from matplotlib.cm import ScalarMappable                            # Colorbar handler
from matplotlib.gridspec import GridSpec                            # Grid layout for subplots
from matplotlib.colors import LinearSegmentedColormap               # Custom colormap creation

# ▶ Scientific
import numpy as np                                                  # Numerical computing (arrays, math ops…)
from scipy.stats import linregress                                  # Linear regression

# ▶ Seaborn
import seaborn as sns                                               # KDE contours for 2D distributions

# ▶ Global config
warnings.simplefilter('ignore')                                     # Ignore all warnings

 

        #───────────────────────────────────────────────#
        #         Stellar Mass Luminosity Plot          #
        #───────────────────────────────────────────────#

def plot_mass_luminosity(stellar_mass, F444W_KRON, F160W_KRON, redshift,
                         output_path_mass_luminosity = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Mass_Luminosity_Relation_plot/Mass_Luminosity_KRON.png"):

    """
    Plot the stellar mass vs luminosity of the selected catalogue for each redshift bin.

    Parameters
    ──────────
    stellar_mass : array-like
        Stellar mass values (M_sun).
    F444W_KRON : array-like
        F444W Kron flux values (nJy).
    F160W_KRON : array-like
        F160W Kron flux values (nJy).
    redshift : array-like
        Redshift values.

    Returns
    ───────
    Stellar mass vs luminosity plot for each redshift bin (PNG file).
    """

    # ▶ Set matplotlib parameters
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams.update({'axes.labelsize': 15})

    c = 2.998e8  # speed of light in m/s

    # ▶ Filter out invalid values (masses ≤ 0 or NaN, flux NaN)
    valid_global = (
        np.isfinite(stellar_mass) & (stellar_mass > 0) &
        np.isfinite(F444W_KRON) &
        np.isfinite(F160W_KRON) &
        np.isfinite(redshift)
    )
    stellar_mass = stellar_mass[valid_global]
    F444W_KRON = F444W_KRON[valid_global]
    F160W_KRON = F160W_KRON[valid_global]
    redshift = redshift[valid_global]

    # ▶ Calculate luminosity
    DL_m = Planck18.luminosity_distance(redshift).to(u.m).value  # Luminosity distance
    luminosity444 = ((((4 * np.pi * DL_m**2 * F444W_KRON * 1e-35) / (1 + redshift)) * (c / 4.44e-6))) / 3.8285e26
    luminosity160 = ((((4 * np.pi * DL_m**2 * F160W_KRON * 1e-35) / (1 + redshift)) * (c / 1.6e-6))) / 3.8285e26

    # ▶ Redshift bins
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

    # ▶ Plot
    n_bins = len(redshift_bins)
    ncols = 3
    nrows = 3
    fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
    gs = GridSpec(nrows, ncols, figure=fig, wspace=0, hspace=0)

    fig.patch.set_facecolor('white')

    axes = []
    relations_by_zbin = []

    log_mass_global = np.log10(stellar_mass)
    min_log_mass = min(log_mass_global)
    max_log_mass = max(log_mass_global)

    print("\n Verification for each redshift bin :")

    # ▶ Loop over redshift bins
    for i in range(n_bins):
        row = i // ncols
        col = i % ncols
        ax = fig.add_subplot(gs[row, col])
        ax.tick_params(axis='both', colors='black')
        ax.xaxis.label.set_color('black') 
        ax.yaxis.label.set_color('black') 
        axes.append(ax)

        z_min, z_max = redshift_bins[i]

        bin_mask = (redshift > z_min) & (redshift <= z_max)

        # ▶ Check if there are any galaxies in the bin
        if np.any(bin_mask):
            # ▶ Total mask : galaxies in the bin with well defined values everywhere
            valid_total = (
                bin_mask &
                np.isfinite(stellar_mass) &
                np.isfinite(luminosity444)
            )

            # ▶ Main data (valid in F444W)
            log_mass_bin = np.log10(stellar_mass[valid_total])
            log_lum_bin = np.log10(luminosity444[valid_total])

            # ▶ Selection F160W only for contours
            valid_for_H = (
                bin_mask &
                np.isfinite(stellar_mass) &
                (stellar_mass > 0) &
                np.isfinite(F160W_KRON) &
                (F160W_KRON > 0) &
                np.isfinite(luminosity160) &
                (luminosity160 > 0)
            )

            # ▶ Contours selection
            if np.any(valid_for_H):
                log_mass_H = np.log10(stellar_mass[valid_for_H])
                log_lum160_bin = np.log10(luminosity160[valid_for_H])
                mag_F160W_bin = -2.5 * np.log10(F160W_KRON[valid_for_H]) + 31.4
                mask_H27 = mag_F160W_bin <= 27
            else:
                log_mass_H = np.array([])
                log_lum160_bin = np.array([])
                mask_H27 = np.array([], dtype=bool)


            # ▶ Iscontours KDE plot for galaxies well detected in F160W
            if np.sum(mask_H27) > 10:
                # ▶ Black line below (border)
                sns.kdeplot(
                    x=log_mass_H[mask_H27],
                    y=log_lum160_bin[mask_H27],
                    levels=[0.16, 0.5, 0.84],
                    color='black',
                    linewidths=3,  
                    linestyles='-',
                    ax=ax,
                    zorder=9     
                )

                # ▶ White line above
                sns.kdeplot(
                    x=log_mass_H[mask_H27],
                    y=log_lum160_bin[mask_H27],
                    levels=[0.16, 0.5, 0.84],
                    color='white',
                    linewidths=1.9,
                    linestyles='-',
                    ax=ax,
                    zorder=10
                )

            # ▶ Custom colors for the hexbin plot
            custom_colors = [
                (0.0, '#000040'),   # blue dark
                (0.5, '#0050A0'),   # blue medium
                (1.0, '#FF0000'),   # red bright
            ]

            # ▶ Custom colormap for the hexbin plot
            custom_cmap = LinearSegmentedColormap.from_list("blue_green_yellow_red", custom_colors, N=256)
            hb = ax.hexbin(log_mass_bin, log_lum_bin, gridsize=15, cmap=custom_cmap, 
                        norm=LogNorm(vmin=1, vmax=100), linewidths=0, alpha=0.9, mincnt=1, zorder=5)

            # ▶ Linear regression
            slope_inv, intercept_inv, *_ = linregress(log_lum_bin, log_mass_bin)
            slope, intercept, r_value, p_value, std_err = linregress(log_mass_bin, log_lum_bin)
            line = slope * log_mass_bin + intercept
            residuals = log_lum_bin - line
            sigma_fit = np.std(residuals)
            x_range = np.linspace(min_log_mass, max_log_mass, 100)
            ax.plot(x_range, slope * x_range + intercept, color='black', lw=2, zorder=1)
            ax.plot(x_range, slope * x_range + intercept + sigma_fit, 'k', linestyle=(0, (8, 11)), lw=1, zorder=1)
            ax.plot(x_range, slope * x_range + intercept - sigma_fit, 'k', linestyle=(0, (8, 11)), lw=1, zorder=1)
            ax.plot([min_log_mass, max_log_mass], [min_log_mass, max_log_mass],
                    color='gray', linestyle=(0, (0.5, 3)), lw=2, zorder=1)

            DL_min = Planck18.luminosity_distance(z_min).to(u.m).value
            DL_max = Planck18.luminosity_distance(z_max).to(u.m).value
            
            # ▶ Limit of the flux cut
            lum_limit_min = ((((4 * np.pi * DL_min**2 * 30 * 1e-35) / (1 + z_min)) * (c / 4.44e-6))) / 3.8285e26
            lum_limit_max = ((((4 * np.pi * DL_max**2 * 30 * 1e-35) / (1 + z_max)) * (c / 4.44e-6))) / 3.8285e26
            ax.axhspan(np.log10(lum_limit_min), np.log10(lum_limit_max), alpha=0.2, color='gray')

            # ▶ Completeness limit
            completeness_limit = (np.log10(lum_limit_max) - (intercept - sigma_fit)) / slope
            ax.axvline(x=completeness_limit, color='black', linewidth=2, zorder=1)
            print(f"[Bin {z_min} < z < {z_max}] Completeness limit of mass (log10(M*)) : {completeness_limit:.2f}")

            if i == 4:
                ax.set_xticks([6, 7, 8, 9, 10, 11])
            else:
                ax.set_xticks([6, 7, 8, 9, 10, 11, 12])

            # ▶ Ticks & labels
            y_ticks = [6, 7, 8, 9, 10, 11, 12]
            ax.set_yticks(y_ticks)
            ax.xaxis.set_minor_locator(MultipleLocator(0.1))
            ax.yaxis.set_minor_locator(MultipleLocator(0.1))
            ax.tick_params(axis='both', which='both', direction='in', top=True, bottom=True, left=True, right=True)

            # ▶ Y label & ticks
            if i not in [0, 3, 6]:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel(r'$\log_{10}(L_{4.44 \mu \mathrm{m} / (1 + z)} / L_{\odot})$ $[L_\odot]$') if i == 3 else None

            # ▶ X ticks & labels
            if i in [6, 7, 8]:               
                ax.tick_params(labelbottom=True)
            else:
                ax.tick_params(labelbottom=False)
            if i == 7:
                ax.set_xlabel(r'$\log_{10}(M_* / M_{\odot})$ $[M_\odot]$', labelpad=10)
            else:
                ax.set_xlabel('')

            # ▶ Text
            ax.text(0.95, 0.05, f'{z_min} < z < {z_max}',
                    transform=ax.transAxes, ha='right', va='bottom', fontsize=20,
                    bbox=dict(facecolor='white', alpha=0.8, pad=5))
            ax.text(0.04, 0.95, f' N = {np.sum(bin_mask)}',
                    transform=ax.transAxes,
                    ha='left', va='center', fontsize=20, color='black')

            # ▶ Limits
            ax.set_xlim(5.5, max_log_mass + 0.01)
            ax.set_ylim(5.5, 12.5)

            # ▶ Add the relation for this bin
            relations_by_zbin.append({
                'z_min': float(z_min),
                'z_max': float(z_max),
                'slope': float(slope),
                'intercept': float(intercept),
                'sigma': float(sigma_fit)
            })

    # ▶ Remove unused axes
    for j in range(n_bins, len(axes)):
        fig.delaxes(axes[j])

    # ▶ Ticks & labels
    for ax in axes:
        ax.tick_params(axis='both', which='major', labelsize=26, pad=10)
        ax.tick_params(axis='both', which='minor', labelsize=26, pad=6)
        xlabel = ax.get_xlabel()
        ylabel = ax.get_ylabel()
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=39, family='serif')
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=39, family='serif')

    plt.tight_layout(pad=0)
    plt.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.95, wspace=0, hspace=0)

    # ▶ Global colorbar
    norm = LogNorm(vmin=1, vmax=100)
    sm = ScalarMappable(norm=norm, cmap=custom_cmap)
    cbar_ax = fig.add_axes([0.96, 0.15, 0.015, 0.7])
    cb = plt.colorbar(sm, cax=cbar_ax, format=LogFormatter(10, labelOnlyBase=False))
    cb.set_label(r'$N_{\mathrm{gal.}}$', fontsize=35, color='black')
    cb.ax.tick_params(labelsize=30, colors='black')
    cb.outline.set_edgecolor('black')
    cb.outline.set_linewidth(1)
    cb.ax.set_facecolor('black')
    plt.savefig(output_path_mass_luminosity, dpi=300, bbox_inches='tight')

    return relations_by_zbin