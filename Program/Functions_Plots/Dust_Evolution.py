
     #╔════════════════════════════════════════════════════════════════════════════╗#
     #║                   IMPORTING PROJECT MODULES & LIBRARIES                    ║#
     #╚════════════════════════════════════════════════════════════════════════════╝#



 # ▶ Built-in Python        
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
from astropy.utils.exceptions import AstropyWarning                 # Astropy-specific warnings

 # ▶ Matplotlib
import matplotlib as mpl                                            # Global Matplotlib settings
import matplotlib.pyplot as plt                                     # Main plotting interface
from matplotlib.lines import Line2D                                 # Custom line artists

 # ▶ Numpy
import numpy as np                                                  # Fast numerical computing (arrays, matrices…)

 # ▶ Pandas
import pandas as pd                                                 # Tabular data manipulation (DataFrame)

 # ▶ Global config
warnings.simplefilter('ignore', AstropyWarning)                     # Ignore often-harmless Astropy warnings
mpl.rcParams['mathtext.fontset'] = 'stix'                           # Use STIX math symbols
mpl.rcParams['font.family'] = 'Times New Roman'                     # Set Times New Roman as default figure font



        #───────────────────────────────────────────────────────────────#
        #         Dust mass density vs redshift (Lookback time)         #
        #───────────────────────────────────────────────────────────────#

def plot_rho_dust_vs_redshift(results_stacking_path,
                              output_path_dust_evolution="/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Dust_Evolution_plots/rho_dust_vs_redshift.png"):

    """
    Plot the evolution of dust mass density as a function of redshift for galaxies 
    with stellar mass > 10^8 M☉. Includes observational data, 
    and reference values from previous local fits.

    Literature data points from: Magnelli+20, Berta+25, and Chiang+25.

    Parameters
    ──────────
    results_stacking_path : str
        Path to the CSV file containing the stacking results.

    Returns
    ───────
    Saves a PNG figure showing dust mass density vs redshift (or look-back time), 
    including observational points and literature comparisons.
    """


    # ▶ Flags indicating if the point in each redshift bin is an upper limit (Weibel+24)
    fdust_params_is_limit_weibel = {
        (0.3, 0.6): False,
        (0.6, 1.0): False,
        (1.0, 1.6): False,
        (1.6, 2.3): False,
        (2.3, 3.2): False,
        (3.2, 4.2): False,
        (4.2, 5.5): False,
        (5.5, 7.5): True,
        (7.5, 9.5): True
    }

    # ▶ Madau & Dickinson (2014) star formation rate density (SFRD) model
    def rho_sfr_madau(z):
        return 0.015 * (1 + z)**2.7 / (1 + ((1 + z)/2.9)**5.6)

    # ▶ Stellar mass completeness limits for each redshift bin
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

    # ▶ Local dust mass density values from Weibel+24 (for M > 10^8 Msun)
    rho_dust_local_fit = {
        (0.3, 0.6): 2.16e5,
        (0.6, 1.0): 2.26e5,
        (1.0, 1.6): 3.23e5,
        (1.6, 2.3): 3.16e5,
        (2.3, 3.2): 3.33e5,
        (3.2, 4.2): 7.14e4,
        (4.2, 5.5): 1.49e4,
        (5.5, 7.5): 3.45e3,
        (7.5, 9.5): None 
    }

    # ▶ Option to exclude NIKA2 results from the plot
    exclude_nika2 = False

    # ▶ Load dust density stacking results from CSV
    df = pd.read_csv(results_stacking_path)
    if exclude_nika2:
        df = df[df['Survey'] != 'NIKA2']

    # ▶ Create figure and axis for lookback time vs rho_dust
    fig, ax_time = plt.subplots(figsize=(10, 7))

    # ▶ Set background and axis colors (white theme)
    fig.patch.set_facecolor('white')
    ax_time.tick_params(colors='black', which='both')
    for spine in ax_time.spines.values():
        spine.set_color('black')
    ax_time.xaxis.label.set_color('black')
    ax_time.yaxis.label.set_color('black')

    # ▶ Generate redshift and corresponding lookback time values
    z_vals_model = np.concatenate([[0], np.logspace(np.log10(0.03), np.log10(10), 300)])
    lookback_vals_model = Planck18.lookback_time(z_vals_model).value

    # ▶ Print redshift and time ranges for debug
    print(f" Redshift range: z = {z_vals_model[0]:.3f} → {z_vals_model[-1]:.1f}")
    print(f" Look-back time range: t = {lookback_vals_model[0]:.2f} → {lookback_vals_model[-1]:.2f} Gyr")

    # ▶ Define depletion time models (t_depl in Myr)
    def t_depl_vec(z, model='const'):
        z = np.asarray(z)
        if model == 'const':
            return np.full_like(z, 570)
        elif model == 'z_dep_lin':
            t = 860 - 145 * np.clip(z, 0, 2)
            t[z > 2] = 570
            return t
        else:
            return np.full_like(z, 570)

    # ▶ Define gas-to-dust ratio models (delta_GDR)
    def delta_gdr_vec(z, model='const'):
        z = np.asarray(z)
        if model == 'const':
            return np.full_like(z, 150)
        elif model == 'z_dep_alt':
            delta = 90 + 30 * np.clip(z, 0, 2)
            delta[z > 2] = 150
            return delta
        else:
            return np.full_like(z, 150)

    # ▶ Loop over models with different assumptions for t_depl and GDR
    for _, t_model, gdr_model, style, color in [
        (None, 'const', 'const', '-', 'black'),
        (None, 'z_dep_lin', 'const', ':', 'black'),
        (None, 'z_dep_lin', 'z_dep_alt', '--', 'black')
    ]:
        # ▶ Compute model rho_dust from SFRD, t_depl, and delta_GDR
        sfrd_vals = rho_sfr_madau(z_vals_model)
        t_vals = t_depl_vec(z_vals_model, model=t_model)
        gdr_vals = delta_gdr_vec(z_vals_model, model=gdr_model)
        rho_model = sfrd_vals * (t_vals * 1e6) / gdr_vals

        # ▶ Debug print of min/max values for each component
        print(f"  ➤ Min/Max SFRD : {sfrd_vals.min():.2e} / {sfrd_vals.max():.2e}")
        print(f"  ➤ Min/Max t_depl : {t_vals.min():.2f} / {t_vals.max():.2f} Myr")
        print(f"  ➤ Min/Max delta_gdr : {gdr_vals.min():.1f} / {gdr_vals.max():.1f}")
        print(f"  ➤ Min/Max rho_model : {rho_model.min():.2e} / {rho_model.max():.2e}")

        # ▶ Plot model curve
        ax_time.plot(lookback_vals_model, rho_model, style, color=color, label='_nolegend_', zorder=1)

        lt_centers_all = []
        rho_means_all = []
        err_means_all = []

        # ▶ Loop over redshift bins for stacking data
        for (zmin, zmax), Mcompl in completeness_limits.items():
            z_mid = (zmin + zmax) / 2

            # ▶ Select stacking points matching redshift bin and above mass completeness
            group_bin = df[
                (df['Stacking_Type'] == 'cumulative') &
                (df['Z_Min'] == zmin) &
                (df['Z_Max'] == zmax) &
                (df['Survey'] != 'NIKA2') &
                (df['Mass_Min'] > Mcompl)
            ]
            if group_bin.empty:
                continue

            # ▶ Special selection rules for some bins
            if (zmin, zmax) == (4.2, 5.5):
                group_selected = group_bin[
                    (group_bin['Survey'] == 'GOODS') & (group_bin['Mass_Min'] == 9)
                ]
            elif (zmin, zmax) == (5.5, 7.5):
                group_selected = group_bin[
                    ((group_bin['Survey'] == 'GOODS') & (group_bin['Mass_Min'] == 9)) |
                    ((group_bin['Survey'] == 'ASPECS') & (group_bin['Mass_Min'] == 9))
                ]
            elif (zmin, zmax) == (7.5, 9.5):
                group_selected = group_bin[
                    (group_bin['Survey'] == 'ASPECS') & (group_bin['Mass_Min'] == 8.5)
                ]
            else:
                min_mass = group_bin['Mass_Min'].min()
                group_selected = group_bin[group_bin['Mass_Min'] == min_mass]

            if group_selected.empty:
                continue

            # ▶ Print selected masses and surveys for debug
            print(f" ➤ z ∈ [{zmin}, {zmax}] → Masses : {group_selected['Mass_Min'].tolist()} | Surveys : {group_selected['Survey'].tolist()}")

            # ▶ Compute weighted average of dust mass density
            w = 1 / group_selected['Dust_Density_Uncertainty']**2
            rho_mean = np.sum(w * group_selected['Dust_Mass_Density']) / np.sum(w)

            # ▶ Statistical uncertainty from inverse-variance weights
            stat_err = np.sqrt(1 / np.sum(w))

            # ▶ Scatter between surveys
            rho_vals = group_selected['Dust_Mass_Density'].values
            scatter_err = np.std(rho_vals)

            # ▶ Final error via quadrature
            err_mean = np.sqrt(stat_err**2 + scatter_err**2)

            # ▶ Compute lookback time and its uncertainty range
            lt_center = Planck18.lookback_time(z_mid).value
            lt_min = Planck18.lookback_time(zmin).value
            lt_max = Planck18.lookback_time(zmax).value
            lt_err = np.array([[lt_center - lt_min], [lt_max - lt_center]])

            # ▶ Skip plotting for z > 7.5
            if (zmin, zmax) == (7.5, 9.5):
                continue

            # ▶ Plot transparent error bar
            ax_time.errorbar(
                lt_center, rho_mean,
                xerr=lt_err, yerr=err_mean,
                fmt='none',
                ecolor='black', elinewidth=1, capsize=0, capthick=1,
                alpha=0.3, zorder=4
            )

            # ▶ Plot main red data point
            ax_time.scatter(
                lt_center, rho_mean,
                marker='o', s=120,
                facecolor='red', edgecolor='white', linewidth=2,
                label='_nolegend_', zorder=6
            )

            # ▶ Store results for possible later use
            lt_centers_all.append(lt_center)
            rho_means_all.append(rho_mean)
            err_means_all.append(err_mean)

        # ▶ Plot local fit points from Weibel+24
        z_fit_pts = []
        rho_fit_pts = []
        for (zmin, zmax), is_limit in fdust_params_is_limit_weibel.items():
            if is_limit or (zmin, zmax) not in rho_dust_local_fit:
                continue
            rho_val = rho_dust_local_fit[(zmin, zmax)]
            if rho_val is None:
                continue
            z_mid = (zmin + zmax) / 2
            lb = Planck18.lookback_time(z_mid).value
            z_fit_pts.append(lb)
            rho_fit_pts.append(rho_val)

        # ▶ Plot Weibel fit points as large hexagons
        ax_time.scatter(
            z_fit_pts, rho_fit_pts,
            marker='H', s=180,
            color='lightcoral', edgecolor='white', linewidth=1.5,
            label=r'Weibel Fit (local)', zorder=5,
        )

    # ▶ Convert lists to NumPy arrays for vectorized operations
    lt_centers_all = np.array(lt_centers_all)
    rho_means_all = np.array(rho_means_all)
    err_means_all = np.array(err_means_all)

    # ▶ Compute upper and lower envelopes of the error region
    rho_upper = rho_means_all + err_means_all
    rho_lower = rho_means_all - err_means_all

    # ▶ Sort points by lookback time
    sort_idx = np.argsort(lt_centers_all)
    lt_sorted = lt_centers_all[sort_idx]
    rho_lower_sorted = rho_lower[sort_idx]
    rho_upper_sorted = rho_upper[sort_idx]

    # ▶ Plot hatched uncertainty region between upper and lower bounds
    ax_time.fill_between(
        lt_sorted,
        rho_lower_sorted,
        rho_upper_sorted,
        color='none',
        hatch='////////',
        edgecolor='red',
        alpha = 0.4,
        linewidth=0.0,
        zorder=1
    )

    # ▶ MANUAL LITERATURE DATA POINTS: MAGNELLI+20, BERTA+25, CHIANG+25

    # --- MAGNELLI+20 --- #
    z_bins_mag = [(0.3, 0.6), (0.6, 1.0), (1.0, 1.6), (1.6, 2.3), (2.3, 3.2), (3.2, 4.2)]
    lb_mag = [Planck18.lookback_time((zmin + zmax) / 2).value for (zmin, zmax) in z_bins_mag]
    rho_mag = [105079.13, 303883.55, 469956.30, 350852.50, 308002.23, 66572.74]
    err_ymin_mag = [73870.33, 91906.02, 138835.92, 113871.32, 108532.62, None]
    err_ymax_mag = [74870.33, 91906.02, 138835.92, 113871.32, 108532.62, None]
    err_xmin_mag, err_xmax_mag = [], []
    for zmin, zmax in z_bins_mag:
        zmid = (zmin + zmax) / 2
        lt = Planck18.lookback_time
        err_xmin_mag.append(lt(zmid).value - lt(zmin).value)
        err_xmax_mag.append(lt(zmax).value - lt(zmid).value)
    scale_mag = 0.043 / 0.047

    # --- BERTA+25 --- #
    z_bins_berta = [(1.6, 2.4), (2.4, 4.2), (4.2, 7.2)]
    lb_berta = [Planck18.lookback_time((zmin + zmax) / 2).value for (zmin, zmax) in z_bins_berta]
    h = 0.674
    rho_berta = [145186.17/h, 64463.74/h, 18229.29/h]
    err_ymin_berta = [96552.17/h, 38893.05/h, 13035.83/h]
    err_ymax_berta = [283211.58/h, 108937.63/h, 35956.43/h]
    err_ymin_b = [r - ymin for r, ymin in zip(rho_berta, err_ymin_berta)]
    err_ymax_b = [ymax - r for r, ymax in zip(rho_berta, err_ymax_berta)]
    err_xmin_b, err_xmax_b = [], []
    for zmin, zmax in z_bins_berta:
        zmid = (zmin + zmax) / 2
        lt = Planck18.lookback_time
        err_xmin_b.append(lt(zmid).value - lt(zmin).value)
        err_xmax_b.append(lt(zmax).value - lt(zmid).value)

    # --- CHIANG+25 --- #
    lb_chiang = [
        1.3438, 2.7243, 3.8952, 5.0457, 6.1322, 7.0768, 7.9351, 8.6661,
        9.3421, 9.9279, 10.4486, 10.9035, 11.2964, 11.6330, 11.9329, 12.1848
    ]
    rho_chiang = [
        166100.35, 158624.60, 213978.70, 257258.98, 288649.32, 380513.92,
        371852.36, 380513.92, 339133.39, 389377.22, 331413.77, 275657.96,
        169969.32, 107243.39, 67666.01, 55000.99
    ]
    err_yp_chiang = [
        29050.54, 15303.82, 15303.61, 12124.24, 13603.62, 27214.09,
        35875.65, 36711.30, 32718.98, 37566.41, 15619.05, 12991.36,
        8010.41, 7669.97, 10024.96, 14241.16
    ]
    err_ym_chiang = [
        27944.10, 17250.28, 18827.81, 17170.93, 19266.10, 25397.67,
        32718.98, 33481.10, 29840.06, 34260.98, 22120.44, 12406.65,
        7649.88, 7158.04, 10072.89, 14228.19
    ]
    scale_chiang = 0.077 / 0.047

    # ▶ PLOT MANUAL LITERATURE POINTS ON AXIS        

    # ▶ MAGNELLI+20
    for lb, rho, dxm, dxp, dym, dyp in zip(
        lb_mag[:-1], rho_mag[:-1],
        err_xmin_mag[:-1], err_xmax_mag[:-1],
        err_ymin_mag[:-1], err_ymax_mag[:-1]
    ):
        ax_time.errorbar(
            lb,
            rho * scale_mag,
            xerr=[[dxm], [dxp]],
            yerr=[[dym * scale_mag], [dyp * scale_mag]],
            fmt='*', markersize=14,
            color='blue', alpha=0.3,
            linewidth=1.5, capsize=2,
            label='_nolegend_', zorder=2
        )

    # ▶ Last point Magnelli (inferior limit)
    ax_time.annotate(
        '',
        xy=(lb_mag[-1], rho_mag[-1] * scale_mag * 1.3),
        xytext=(lb_mag[-1], rho_mag[-1] * scale_mag),
        arrowprops=dict(arrowstyle='-|>', color='blue', alpha=0.3, lw=2),
        zorder=6
    )
    ax_time.scatter(
        lb_mag[-1], rho_mag[-1] * scale_mag,
        marker='*', s=250,
        color='blue', alpha=0.3,
        linewidth=1.5,
        label='_nolegend_', zorder=6
    )

    # ▶ BERTA+25
    for lb, rho, dxm, dxp, dym, dyp in zip(
        lb_berta, rho_berta,
        err_xmin_b, err_xmax_b,
        err_ymin_b, err_ymax_b
    ):
        ax_time.errorbar(
            lb, rho,
            xerr=[[dxm], [dxp]],
            yerr=[[dym], [dyp]],
            fmt='D', markersize=6,
            color='blue', alpha=0.3,
            linewidth=1.2, capsize=3,
            label='_nolegend_', zorder=2
        )

    # ▶ CHIANG+25
    for lb, rho, dym, dyp in zip(lb_chiang, rho_chiang, err_ym_chiang, err_yp_chiang):
        rho_corr = rho * scale_chiang
        err_ym_corr = dym * scale_chiang
        err_yp_corr = dyp * scale_chiang

        ax_time.errorbar(
            lb, rho_corr,
            yerr=[[err_ym_corr], [err_yp_corr]],
            fmt='s', markersize=6,
            color='blue', alpha=0.3,
            linewidth=1.2, capsize=3,
            label='_nolegend_', zorder=2
        )

    # ▶ Y Axis
    ax_time.set_yscale('log')
    ax_time.set_ylabel(r'$\rho_{\mathrm{dust}}\; \; \; [\mathrm{M_\odot}/\mathrm{Mpc}^3]$', fontsize=23, family='serif')
    ax_time.set_ylim(10**(3.5), 1e6)

    # ▶ X Axis (main) : Look-back time (linear scale)
    ax_time.set_xlim(4, Planck18.lookback_time(10).value)
    ax_time.set_xlabel(r'$\mathrm{Look\text{-}back\ time\ [Gyr]}$', fontsize=22, family='serif')

    # ▶ X Axis (secondary) : redshift (log scale)
    ax_z = ax_time.twiny()
    ax_z.tick_params(colors='black', which='both')

    ax_z.spines['bottom'].set_color('black')
    ax_z.spines['top'].set_color('black')
    ax_z.xaxis.label.set_color('black')
    ax_z.set_xlim(ax_time.get_xlim())

    # ▶ Z Axis (top) : redshift (log scale)
    z_ticks = [0.4, 0.5, 1, 2, 3, 5, 10]
    lbt_ticks = Planck18.lookback_time(z_ticks).value  # Look-back time conversion

    ax_z.set_xticks(lbt_ticks)
    ax_z.set_xticklabels([f"{z:g}" for z in z_ticks])

    ax_z.set_xlabel(r'$\mathrm{Redshift}$ $z$', fontsize=22, family='serif')

    # ▶ Legend
    ax_time.grid(True, which='both', ls='-', alpha=0.1)
    ax_time.tick_params(axis='both', which='both', length=3, width=2, colors='black', labelsize=16)
    ax_z.tick_params(axis='x', which='both', length=3, width=1.5, colors='black', labelsize=16)
    legend = [
        Line2D([0], [0], color='black', lw=2, linestyle='-', label=r'$\rho_{\mathrm{SFR}}\cdot t_{\mathrm{depl}}(570\mathrm{Myr})$/δ$_{\mathrm{GDR}}(=150)$'),
        Line2D([0], [0], color='black', lw=2, linestyle=':', label=r'$\rho_{\mathrm{SFR}}\cdot t_{\mathrm{depl}}(z)$/δ$_{\mathrm{GDR}}(=150)$'),
        Line2D([0], [0], color='black', lw=2, linestyle='--', label=r'$\rho_{\mathrm{SFR}}\cdot t_{\mathrm{depl}}(z)$/δ$_{\mathrm{GDR}}(z)$'),
        Line2D([0], [0], marker='o', color='red', markersize=8, linestyle='None', label=r'Observations : $M_* > M_{\mathrm{limit}}$'),
        Line2D([0], [0], marker='H', color='lightcoral', markersize=8, linestyle='None', label=r'Fit Local : $M_* > 10^8 \mathrm{M_\odot}$'),
        Line2D([0], [0], marker='*', color='blue', markersize=14, linestyle='None', label=r'Magnelli$^{\boldsymbol{+20}}$', alpha=0.2),
        Line2D([0], [0], marker='D', color='blue', markersize=8, linestyle='None', label=r'Berta$^{\boldsymbol{+25}}$', alpha=0.2),
        Line2D([0], [0], marker='s', color='blue', markersize=8, linestyle='None', label=r'Chiang$^{\boldsymbol{+25}}$', alpha=0.2)
    ]
    ax_time.legend(
        handles=legend,
        loc='center left',
        bbox_to_anchor=(0.14, 0.3),
        fontsize=17,
        borderaxespad=0.,
        frameon=False
    )
    plt.savefig(output_path_dust_evolution, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n Figure saved at: {output_path_dust_evolution}")


def Simulations_comparisons(results_stacking_path, simu1, simu2, simu3, simu3b, simu4, simu5, simu6,
                            output_path_simu = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Dust_Evolution_plots/simulations_comparisons.jpg"):
   
    """
    Plot the evolution of dust mass density as a function of redshift for galaxies 
    with stellar mass > 10^8 M☉. Includes observational data, 
    and reference values from previous local fits. 

    Literature data points from: Magnelli+20, Berta+25, and Chiang+25.

    Model implementation : 

    Popping+17,
    Gioannini+17,
    Aoyama+18,
    Li+19 no ejecta,
    Li+19,
    Parente+23,
    Yates+24,
    
    Parameters
    ──────────
    results_stacking_path : str
        Path to the CSV file containing the stacking results.

    Returns
    ───────
    Saves a PNG figure showing dust mass density vs redshift (or look-back time), 
    including observational points, literature comparisons and model/simulations.
    """
    
    # ▶ Flags indicating if the point in each redshift bin is an upper limit (Weibel+24)
    fdust_params_is_limit_weibel = {
        (0.3, 0.6): False,
        (0.6, 1.0): False,
        (1.0, 1.6): False,
        (1.6, 2.3): False,
        (2.3, 3.2): False,
        (3.2, 4.2): False,
        (4.2, 5.5): False,
        (5.5, 7.5): True,
        (7.5, 9.5): True
    }

    # ▶ Stellar mass completeness limits for each redshift bin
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

    # ▶ Local dust mass density values from Weibel+24 (for M > 10^8 Msun)
    rho_dust_local_fit = {
        (0.3, 0.6): 2.16e5,
        (0.6, 1.0): 2.26e5,
        (1.0, 1.6): 3.23e5,
        (1.6, 2.3): 3.16e5,
        (2.3, 3.2): 3.33e5,
        (3.2, 4.2): 7.14e4,
        (4.2, 5.5): 1.49e4,
        (5.5, 7.5): 3.45e3,
        (7.5, 9.5): None 
    }

    exclude_nika2 = False  # ← change à False si un jour tu veux inclure NIKA2

    # ▶ Load dust density stacking results from CSV
    df = pd.read_csv(results_stacking_path)
    if exclude_nika2:
        df = df[df['Survey'] != 'NIKA2']

    # ▶ Create figure and axis for lookback time vs rho_dust
    fig, ax_time = plt.subplots(figsize=(10, 7))

    # ▶ Set background and axis colors (white theme)
    fig.patch.set_facecolor('white')        # background of the figure

    # ▶ Ticks and borders in white
    ax_time.tick_params(colors='black', which='both')
    ax_time.spines['bottom'].set_color('black')
    ax_time.spines['top'].set_color('black')
    ax_time.spines['left'].set_color('black')
    ax_time.spines['right'].set_color('black')

    # ▶ Axis labels color
    ax_time.xaxis.label.set_color('black')
    ax_time.yaxis.label.set_color('black')

    # ▶ z -> lookback time conversion
    z_vals_model = np.concatenate([[0], np.logspace(np.log10(0.03), np.log10(10), 300)])
    lookback_vals_model = Planck18.lookback_time(z_vals_model).value

    lt_centers_all = []
    rho_means_all = []
    err_means_all = []

    # ▶ Loop over redshift bins for stacking data
    for (zmin, zmax), Mcompl in completeness_limits.items():
        z_mid = (zmin + zmax) / 2

        # ▶ Select stacking points matching redshift bin and above mass completeness
        group_bin = df[
            (df['Stacking_Type'] == 'cumulative') &
            (df['Z_Min'] == zmin) &
            (df['Z_Max'] == zmax) &
            (df['Survey'] != 'NIKA2') &
            (df['Mass_Min'] > Mcompl)
        ]

        if group_bin.empty:
            continue

        # ▶ Special selection rules for some bins
        if (zmin, zmax) == (4.2, 5.5):
            group_selected = group_bin[
                ((group_bin['Survey'] == 'GOODS')  & (group_bin['Mass_Min'] == 9))
            ]
        elif (zmin, zmax) == (5.5, 7.5):
            group_selected = group_bin[
                ((group_bin['Survey'] == 'GOODS')  & (group_bin['Mass_Min'] == 9)) |
                ((group_bin['Survey'] == 'ASPECS') & (group_bin['Mass_Min'] == 9))
            ]
        elif (zmin, zmax) == (7.5, 9.5):
            group_selected = group_bin[
                (group_bin['Survey'] == 'ASPECS') & (group_bin['Mass_Min'] == 8.5)
            ]
        else:
            min_mass = group_bin['Mass_Min'].min()
            group_selected = group_bin[group_bin['Mass_Min'] == min_mass]

        if group_selected.empty:
            continue

        # ▶ Print selected masses and surveys for debug
        print(f" ➤ z ∈ [{zmin}, {zmax}] → Masses : {group_selected['Mass_Min'].tolist()} | Surveys : {group_selected['Survey'].tolist()}")

        # ▶ Compute weighted average of dust mass density
        w = 1 / group_selected['Dust_Density_Uncertainty']**2
        rho_mean = np.sum(w * group_selected['Dust_Mass_Density']) / np.sum(w)

        # ▶ Statistical uncertainty from inverse-variance weights
        stat_err = np.sqrt(1 / np.sum(w))

        # ▶ Scatter between surveys
        rho_vals = group_selected['Dust_Mass_Density'].values
        scatter_err = np.std(rho_vals)

        # ▶ Final error via quadrature
        err_mean = np.sqrt(stat_err**2 + scatter_err**2)

        # ▶ Compute lookback time and its uncertainty range
        lt_center = Planck18.lookback_time(z_mid).value
        lt_min = Planck18.lookback_time(zmin).value
        lt_max = Planck18.lookback_time(zmax).value
        lt_err = np.array([[lt_center - lt_min], [lt_max - lt_center]])

        # ▶ Skip plotting for z > 7.5
        if (zmin, zmax) == (7.5, 9.5):
            continue

        # ▶ Plot transparent error bar
        ax_time.errorbar(
            lt_center, rho_mean,
            xerr=lt_err, yerr=err_mean,
            fmt='none',
            ecolor='black', elinewidth=1, capsize=0, capthick=1,
            alpha=0.3, zorder=4
        )

        # ▶ Plot main red data point
        ax_time.scatter(
            lt_center, rho_mean,
            marker='o', s=120,
            facecolor='red', edgecolor='white', linewidth=2,
            label='_nolegend_', zorder=6
        )

        # ▶ Store results for possible later use
        lt_centers_all.append(lt_center)
        rho_means_all.append(rho_mean)
        err_means_all.append(err_mean)
            
        # ▶ Plot local fit points from Weibel+24
        z_fit_pts = []
        rho_fit_pts = []
        for (zmin, zmax), is_limit in fdust_params_is_limit_weibel.items():
            if is_limit or (zmin, zmax) not in rho_dust_local_fit:
                continue
            rho_val = rho_dust_local_fit[(zmin, zmax)]
            if rho_val is None:
                continue
            z_mid = (zmin + zmax) / 2
            lb = Planck18.lookback_time(z_mid).value
            z_fit_pts.append(lb)
            rho_fit_pts.append(rho_val)

        # ▶ Plot Weibel fit points as large hexagons
        ax_time.scatter(
            z_fit_pts, rho_fit_pts,
            marker='H', s=180,
            color='lightcoral', edgecolor='white', linewidth=1.5,
            label=r'Weibel Fit (local)', zorder=5,
        )

    # ▶ Convert lists to NumPy arrays for vectorized operations
    lt_centers_all = np.array(lt_centers_all)
    rho_means_all = np.array(rho_means_all)
    err_means_all = np.array(err_means_all)

    # ▶ Compute upper and lower envelopes of the error region
    rho_upper = rho_means_all + err_means_all
    rho_lower = rho_means_all - err_means_all

    # ▶ Sort points by lookback time
    sort_idx = np.argsort(lt_centers_all)
    lt_sorted = lt_centers_all[sort_idx]
    rho_lower_sorted = rho_lower[sort_idx]
    rho_upper_sorted = rho_upper[sort_idx]

    # ▶ Plot hatched uncertainty region between upper and lower bounds
    ax_time.fill_between(
        lt_sorted,
        rho_lower_sorted,
        rho_upper_sorted,
        color='none',
        hatch='////////',
        edgecolor='red',
        alpha = 0.4,
        linewidth=0.0,
        zorder=1
    )

    # ▶ MANUAL LITERATURE DATA POINTS: MAGNELLI+20, BERTA+25, CHIANG+25

    # --- MAGNELLI+20 --- #
    z_bins_mag = [(0.3, 0.6), (0.6, 1.0), (1.0, 1.6), (1.6, 2.3), (2.3, 3.2), (3.2, 4.2)]
    lb_mag = [Planck18.lookback_time((zmin + zmax) / 2).value for (zmin, zmax) in z_bins_mag]
    rho_mag = [105079.13, 303883.55, 469956.30, 350852.50, 308002.23, 66572.74]
    err_ymin_mag = [73870.33, 91906.02, 138835.92, 113871.32, 108532.62, None]
    err_ymax_mag = [74870.33, 91906.02, 138835.92, 113871.32, 108532.62, None]
    err_xmin_mag, err_xmax_mag = [], []
    for zmin, zmax in z_bins_mag:
        zmid = (zmin + zmax) / 2
        lt = Planck18.lookback_time
        err_xmin_mag.append(lt(zmid).value - lt(zmin).value)
        err_xmax_mag.append(lt(zmax).value - lt(zmid).value)
    scale_mag = 0.043 / 0.047

    # --- BERTA+25 --- #
    z_bins_berta = [(1.6, 2.4), (2.4, 4.2), (4.2, 7.2)]
    lb_berta = [Planck18.lookback_time((zmin + zmax) / 2).value for (zmin, zmax) in z_bins_berta]
    h = 0.674
    rho_berta = [145186.17/h, 64463.74/h, 18229.29/h]
    err_ymin_berta = [96552.17/h, 38893.05/h, 13035.83/h]
    err_ymax_berta = [283211.58/h, 108937.63/h, 35956.43/h]
    err_ymin_b = [r - ymin for r, ymin in zip(rho_berta, err_ymin_berta)]
    err_ymax_b = [ymax - r for r, ymax in zip(rho_berta, err_ymax_berta)]
    err_xmin_b, err_xmax_b = [], []
    for zmin, zmax in z_bins_berta:
        zmid = (zmin + zmax) / 2
        lt = Planck18.lookback_time
        err_xmin_b.append(lt(zmid).value - lt(zmin).value)
        err_xmax_b.append(lt(zmax).value - lt(zmid).value)

    # --- CHIANG+25 --- #
    lb_chiang = [
        1.3438, 2.7243, 3.8952, 5.0457, 6.1322, 7.0768, 7.9351, 8.6661,
        9.3421, 9.9279, 10.4486, 10.9035, 11.2964, 11.6330, 11.9329, 12.1848
    ]
    rho_chiang = [
        166100.35, 158624.60, 213978.70, 257258.98, 288649.32, 380513.92,
        371852.36, 380513.92, 339133.39, 389377.22, 331413.77, 275657.96,
        169969.32, 107243.39, 67666.01, 55000.99
    ]
    err_yp_chiang = [
        29050.54, 15303.82, 15303.61, 12124.24, 13603.62, 27214.09,
        35875.65, 36711.30, 32718.98, 37566.41, 15619.05, 12991.36,
        8010.41, 7669.97, 10024.96, 14241.16
    ]
    err_ym_chiang = [
        27944.10, 17250.28, 18827.81, 17170.93, 19266.10, 25397.67,
        32718.98, 33481.10, 29840.06, 34260.98, 22120.44, 12406.65,
        7649.88, 7158.04, 10072.89, 14228.19
    ]
    scale_chiang = 0.077 / 0.047

    # ▶ PLOT MANUAL LITERATURE POINTS ON AXIS        

    # ▶ MAGNELLI+20
    for lb, rho, dxm, dxp, dym, dyp in zip(
        lb_mag[:-1], rho_mag[:-1],
        err_xmin_mag[:-1], err_xmax_mag[:-1],
        err_ymin_mag[:-1], err_ymax_mag[:-1]
    ):
        ax_time.errorbar(
            lb,
            rho * scale_mag,
            xerr=[[dxm], [dxp]],
            yerr=[[dym * scale_mag], [dyp * scale_mag]],
            fmt='*', markersize=14,
            color='blue', alpha=0.3,
            linewidth=1.5, capsize=2,
            label='_nolegend_', zorder=2
        )

    # ▶ Last point Magnelli (inferior limit)
    ax_time.annotate(
        '',
        xy=(lb_mag[-1], rho_mag[-1] * scale_mag * 1.3),
        xytext=(lb_mag[-1], rho_mag[-1] * scale_mag),
        arrowprops=dict(arrowstyle='-|>', color='blue', alpha=0.3, lw=2),
        zorder=6
    )
    ax_time.scatter(
        lb_mag[-1], rho_mag[-1] * scale_mag,
        marker='*', s=250,
        color='blue', alpha=0.3,
        linewidth=1.5,
        label='_nolegend_', zorder=6
    )

    # ▶ BERTA+25
    for lb, rho, dxm, dxp, dym, dyp in zip(
        lb_berta, rho_berta,
        err_xmin_b, err_xmax_b,
        err_ymin_b, err_ymax_b
    ):
        ax_time.errorbar(
            lb, rho,
            xerr=[[dxm], [dxp]],
            yerr=[[dym], [dyp]],
            fmt='D', markersize=6,
            color='blue', alpha=0.3,
            linewidth=1.2, capsize=3,
            label='_nolegend_', zorder=2
        )

    # ▶ CHIANG+25
    for lb, rho, dym, dyp in zip(lb_chiang, rho_chiang, err_ym_chiang, err_yp_chiang):
        rho_corr = rho * scale_chiang
        err_ym_corr = dym * scale_chiang
        err_yp_corr = dyp * scale_chiang

        ax_time.errorbar(
            lb, rho_corr,
            yerr=[[err_ym_corr], [err_yp_corr]],
            fmt='s', markersize=6,
            color='blue', alpha=0.3,
            linewidth=1.2, capsize=3,
            label='_nolegend_', zorder=2
        )

    # ▶ SIMULATION COMPARISONS
    # Plot theoretical predictions from multiple simulations
    simu_list = [
        (r"Popping$^{\boldsymbol{+17}}$", simu5),
        (r"Gioannini$^{\boldsymbol{+17}}$", simu2),
        (r"Aoyama$^{\boldsymbol{+18}}$", simu1),
        (r"Li$^{\boldsymbol{+19}}$ no ejecta", simu3),
        (r"Li$^{\boldsymbol{+19}}$", simu3b),
        (r"Parente$^{\boldsymbol{+23}}$", simu4),
        (r"Yates$^{\boldsymbol{+24}}$", simu6),
    ]

    # Define custom style for each simulation
    styles = {
        r"Popping$^{\boldsymbol{+17}}$": ("blue", "-.", 1),
        r"Gioannini$^{\boldsymbol{+17}}$": ("blue", "--", 1),
        r"Aoyama$^{\boldsymbol{+18}}$": ("blue", "-", 1),
        r"Li$^{\boldsymbol{+19}}$ no ejecta": ("darkblue", ":", 0.5),
        r"Li$^{\boldsymbol{+19}}$": ("darkblue", "-.", 0.5),
        r"Parente$^{\boldsymbol{+23}}$": ("darkblue", "-.", 1),
        r"Yates$^{\boldsymbol{+24}}$": ("darkblue", "-", 1),
    }

    # Plot each simulation curve
    for name, arr in simu_list:
        # Expected format: array of shape (N, 3) = [z, lookback_time, log10(rho_dust)]
        x = arr[:, 1]
        rho = 10 ** arr[:, 2]
        color, linestyle, alpha = styles[name]
        ax_time.plot(
            x, rho,
            color=color,
            linestyle=linestyle,
            alpha=alpha,
            linewidth=2,
            label=f"{name}",
            zorder=2
        )

    # ▶ LEGEND: observations and models
    legend = []
    for name in styles.keys():
        color, linestyle, alpha = styles[name]
        legend.append(Line2D([0], [0],
                            color=color, linestyle=linestyle, linewidth=1.3, alpha=alpha,
                            label=f"{name}"))

    ax_time.legend(
        handles=legend,
        loc='center left',
        bbox_to_anchor=(0.08, 0.3),
        fontsize=17,
        borderaxespad=0.,
        frameon=False
    )

    # ▶ Y AXIS: dust mass density
    ax_time.set_yscale('log')
    ax_time.set_ylabel(r'$\rho_{\mathrm{dust}}\; \; \; [\mathrm{M_\odot}/\mathrm{Mpc}^3]$', fontsize=23, family='serif')
    ax_time.set_ylim(10**(3.2), 10**(6.3))

    # ▶ X AXIS (bottom): look-back time in Gyr (linear scale)
    ax_time.set_xlim(0, Planck18.lookback_time(10).value)
    ax_time.set_xlabel(r'$\mathrm{Look\text{-}back\ time\ [Gyr]}$', fontsize=22, family='serif')

    # ▶ X AXIS (top): redshift values (converted from look-back time)
    ax_z = ax_time.twiny()
    ax_z.tick_params(colors='black', which='both')
    ax_z.spines['bottom'].set_color('black')
    ax_z.spines['top'].set_color('black')
    ax_z.xaxis.label.set_color('black')
    ax_z.set_xlim(ax_time.get_xlim())

    # Define redshift ticks and their corresponding look-back times
    z_ticks = [0.4, 0.5, 1, 2, 3, 5, 10]
    lbt_ticks = Planck18.lookback_time(z_ticks).value
    ax_z.set_xticks(lbt_ticks)
    ax_z.set_xticklabels([f"{z:g}" for z in z_ticks])
    ax_z.set_xlabel(r'$\mathrm{Redshift}$ $z$', fontsize=22, family='serif')

    # ▶ FINAL STYLING
    ax_time.grid(True, which='both', ls='-', alpha=0.1)
    ax_time.tick_params(axis='both', which='both', length=3, width=2, colors='black', labelsize=16)
    ax_z.tick_params(axis='x', which='both', length=3, width=1.5, colors='black', labelsize=16)

    # ▶ SAVE FIGURE
    plt.tight_layout()
    plt.savefig(output_path_simu, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n Figure saved at: {output_path_simu}")
