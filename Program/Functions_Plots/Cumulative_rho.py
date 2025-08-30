
     #╔════════════════════════════════════════════════════════════════════════════╗#
     #║                   IMPORTING PROJECT MODULES & LIBRARIES                    ║#
     #╚════════════════════════════════════════════════════════════════════════════╝#


from tqdm import tqdm

 # ▶ Built-in Python        
import math                                                         # Basic math functions
import warnings                                                     # Handle Python warnings

 # ▶ Astropy
from astropy.utils.exceptions import AstropyWarning                 # Astropy-specific warnings

 # ▶ Emcee & Corner
import emcee                                                        # MCMC sampler for Bayesian inference  
import corner                                                       # MCMC posterior visualization (corner plots)
         
 # ▶ Matplotlib
import matplotlib as mpl                                            # Global Matplotlib settings
import matplotlib.pyplot as plt                                     # Main plotting interface
from matplotlib.gridspec import GridSpec                            # Custom subplot grids
from matplotlib.lines import Line2D                                 # Custom line artists
from matplotlib.ticker import MultipleLocator                        # Axis tick formatters/locators


 # ▶ Numpy
import numpy as np                                                  # Fast numerical computing (arrays, matrices…)

 # ▶ Pandas
import pandas as pd                                                 # Tabular data manipulation (DataFrame)

 # ▶ Scipy
from scipy.integrate import quad                                    # 1D numerical integration
from scipy.stats import norm                                        # Stats: linear regression, normal distribution

 # ▶ Global config
warnings.simplefilter('ignore', AstropyWarning)                     # Ignore often-harmless Astropy warnings
mpl.rcParams['mathtext.fontset'] = 'stix'                           # Use STIX math symbols
mpl.rcParams['font.family'] = 'Times New Roman'                     # Set Times New Roman as default figure font

        #────────────────────────────────────────────#
        #         Schechter function for SMF         #
        #────────────────────────────────────────────#

# [From Schechter (1976)]
def schechter_smf(M, logM_star, log_phi_star, alpha): 

    """
    Schechter function for the stellar mass function (SMF).

    Parameters
    ──────────
    M : float or array-like
        Stellar mass (in M☉).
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

    M_star = 10**logM_star
    phi_star = 10**log_phi_star
    return phi_star * (M / M_star)**(1 + alpha) * np.exp(-M / M_star)


        #────────────────────────────────────#
        #           fdust(M) model           #
        #────────────────────────────────────#

# [From Magnelli et al. (2020)]
def fdust(M, A, B, logM_pivot):
    
    """
    Dust-to-stellar mass ratio model: f_dust(M) = A × 10^{B × (logM − logM_pivot)}.

    Parameters
    ──────────
    M : float or array-like
        Stellar mass (in M☉).
    A : float
        Normalization of the dust-to-stellar mass ratio.
    B : float
        Mass dependence slope.
    logM_pivot : float
        Pivot mass in log10(M☉) used to center the scaling.

    Returns
    ───────
    float or array-like
        Dust-to-stellar mass ratio f_dust(M).
    """

    logM = np.log10(M)
    x = logM - logM_pivot
    return A * (10 ** (B * x))


        # ───────────────────────────────────────────────────────────── #
        #     Generic log-likelihood with detection and upper limits    #
        # ───────────────────────────────────────────────────────────── #

def generic_log_likelihood(obs, obs_err, model_pred, is_upper, n_params=2, verbose=False, name=""):

    """
    Compute a log-likelihood including detection and upper limits.

    Parameters
    ──────────
    obs : array-like
        Observed values.
    obs_err : array-like
        Uncertainties on observed values.
    model_pred : array-like
        Predicted model values.
    is_upper : array-like (bool)
        Boolean mask indicating upper limits (True = upper limit).
    n_params : int
        Number of model parameters.
    verbose : bool
        If True, prints chi² information.
    name : str
        Optional model name to display.

    Returns
    ───────
    float
        Total log-likelihood.
    """

    obs_err_safe = np.maximum(obs_err, 1e-10)
    residuals = obs - model_pred

    # ▶ Detections
    mask_det = ~is_upper
    if np.any(mask_det):
        res_det = residuals[mask_det]
        err_det = obs_err_safe[mask_det]
        ll_detected = -0.5 * np.sum((res_det / err_det)**2 + np.log(2 * np.pi * err_det**2))
    else:
        ll_detected = 0.0

    # ▶ Upper limits
    mask_up = is_upper
    if np.any(mask_up):
        res_up = residuals[mask_up]
        err_up = obs_err_safe[mask_up]
        ll_upper = np.sum(norm.logsf(res_up / err_up))
    else:
        ll_upper = 0.0

    if verbose and np.any(mask_det):
        chi2 = np.sum((residuals[mask_det] / obs_err_safe[mask_det])**2)
        dof = max(np.sum(mask_det) - n_params, 1)
        print(f"➡ {name} | Chi² = {chi2:.2f}, reduced = {chi2 / dof:.2f} (dof = {dof})")

    return ll_detected + ll_upper


        # ───────────────────────────────────────────────────────────────────────────── #
        #     Log-likelihood for fdust(M) × SMF integrated above logM_min values        #
        # ───────────────────────────────────────────────────────────────────────────── #
            
def log_likelihood_fdust_weibel(params, logM_min_vals, rho_dust_obs, rho_dust_err, schechter_params, logM_pivot, verbose=False):
  
    """
    Log-likelihood for the fdust * SMF model compared to observed ρ_dust values.

    Parameters
    ──────────
    params : list
        [A, B] parameters for fdust(M).
    logM_min_vals : array-like
        Integration lower limits in log10(M).
    rho_dust_obs : array-like
        Observed dust mass densities.
    rho_dust_err : array-like
        Observational uncertainties.
    schechter_params : list
        [logM_star, log_phi_star, alpha] of the stellar mass function.
    logM_pivot : float
        Pivot mass in log10(M_sun) for fdust(M).

    Returns
    ───────
    float
        Log-likelihood value.
    """

    A, B = params
    logM_star, log_phi_star, alpha_smf = schechter_params

    model_rho = []

    for logM_min in logM_min_vals:
        result, _ = quad(
            lambda logM: fdust(10**logM, A, B, logM_pivot) *
                         schechter_smf(10**logM, logM_star, log_phi_star, alpha_smf) *
                         10**logM * np.log(10),
            logM_min, 13, limit=500
        )
        model_rho.append(result)

    model_rho = np.array(model_rho)

    return generic_log_likelihood(
        rho_dust_obs, rho_dust_err, model_rho,
        is_upper=np.zeros_like(rho_dust_obs, dtype=bool),
        n_params=2, verbose=verbose, name="fdust"
    )


        # ───────────────────────────────────────────────────────────────────────────── #
        #    Posterior probability for fdust * SMF fit using dust mass observations     #
        # ───────────────────────────────────────────────────────────────────────────── #

def log_posterior_fdust_simple(params, logM_min_vals, rho_dust_obs, rho_dust_err, schechter_params, logM_pivot):
  
    """
    Compute posterior log-probability (prior + likelihood) for fdust * SMF fit.

    Parameters
    ──────────
    params : list
        [A, B] parameters of the fdust model.
    logM_min_vals : array-like
        Lower integration limits (log10(M_min)) for cumulative dust density.
    rho_dust_obs : array-like
        Observed comoving dust mass density values.
    rho_dust_err : array-like
        Associated uncertainties.
    schechter_params : list or array
        [logM_star, log_phi_star, alpha] Schechter function parameters.
    logM_pivot : float
        Pivot mass in log10(M_sun) for fdust model.

    Returns
    ───────
    float
        Log-posterior probability.
    """

    lp = log_prior_fdust(params)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood_fdust_weibel(params, logM_min_vals, rho_dust_obs, rho_dust_err, schechter_params, logM_pivot)


# ──────────────────────────────────────────────────────── #
#    Prior on fdust parameters: uniform in log(A), B       #
# ──────────────────────────────────────────────────────── #

def log_prior_fdust(p):

    """
    Log-prior on the fdust model parameters.

    Parameters
    ──────────
    p : list or array-like
        [A, B] where A is the normalization and B the slope of the fdust model.

    Returns
    ───────
    float
        0.0 if A and B are within allowed range, else -inf.
    """

    A, B = p
    if 1e-4 < A < 1e-1 and -1 < B < 1.5:
        return 0.0
    return -np.inf

#───────────────────────────────────────────────────────────────────────────#
#     Global fdust(M, z) Function — Dust-to-Stellar Mass Ratio              #
#     - Encodes redshift evolution of the fdust scaling                     #
#     - Uses a global quadratic fit in logA(z) and linear fit in B(z)       #
#───────────────────────────────────────────────────────────────────────────#

def fdust_global_updated(M, z):

    """
    Compute the dust-to-stellar mass ratio fdust(M, z) as a function of stellar 
    mass M and redshift z using a global parameterization:

        log10(A(z)) = A0 + A1·x + A3·x²       (quadratic in x = log10(1+z))
        B(z)        = B0 + B1·x              (linear in x = log10(1+z))
        
    Final formula:
        fdust(M, z) = A(z) · (M / 10^10.7)^B(z)

    Parameters
    ──────────
    M : float or np.ndarray
        Stellar mass in solar masses (M☉).
    z : float or np.ndarray
        Redshift.

    Returns
    ───────
    fdust : float or np.ndarray
        Dust-to-stellar mass ratio at given (M, z).
        
    """

    # ▶ Fit parameters for log10[A(z)] = A0 + A1·x + A3·x²
    A0 = -3.142     # ▶ Intercept
    A1 = 4.194      # ▶ Linear term in log(1+z)
    A3 = -3.163     # ▶ Quadratic term in log(1+z)

    # ▶ Fit parameters for B(z) = B0 + B1·x
    B0 = -0.597     # ▶ Slope normalization
    B1 = 1.375      # ▶ Redshift evolution term

    # ▶ Compute x = log10(1 + z)
    x = np.log10(1 + z)

    # ▶ Compute A(z) = 10^[A0 + A1·x + A3·x²]
    logA = A0 + A1 * x + A3 * x**2
    A = 10**logA

    # ▶ Compute B(z) = B0 + B1·x
    B = B0 + B1 * x

    # ▶ Return fdust(M, z) = A(z) · (M / 10^10.7)^B(z)
    return A * (M / 10**10.7)**B


#─────────────────────────────────────────────────────────────#
#        Cumulative Comoving dust mass density vs mass        #
#─────────────────────────────────────────────────────────────#

def comoving_dust_mass_density_vs_mass_cumulative(results_stacking_path, results_stacking_path_OD, local_fit, global_fit,
                                                  output_path_corner_fdust_A_B_zmin = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Cumulative_rho_plots",
                                                  output_path_cumulative_plot = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Cumulative_rho_plots/Comoving_dust_mass_density_vs_mass.png",
                                                  output_path_corner_fdust_logA_fit = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Cumulative_rho_plots/corner_fdust_logA_fit.png",
                                                  output_path_corner_fdust_B_fit = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Cumulative_rho_plots/corner_fdust_B_fit.png",
                                                  output_path_fdust_evolution = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Cumulative_rho_plots/fdust_evolution.png"):

    """
    Plot the cumulative comoving dust mass density as a function of stellar mass.

    Parameters
    ──────────
    results_stacking_path : 
        Path to the CSV file containing stacking results for ASPECS and GOODS (FITS file)
    results_stacking_path_OD : 
        Path to the CSV file containing overdensity-corrected stacking results (FITS file)
    local_fit : str
        If "yes", performs MCMC fitting (emcee) of fdust parameters A and B 
        for each redshift bin using GOODS and ASPECS data.
    global_fit : str
        If "yes", performs MCMC fitting (emcee) of all redshifts bins simultaneously
        using an analytical function of fdust(M, z), and A & B parameters obtained previously.

    Returns
    ───────
    Saves a multi-panel figure of ρ_dust(M > M) vs stellar mass for each redshift bin,
    including observational points and model fits (Magnelli+20, local/global Mortlock+15 & Weibel+24 Parameters).
    """

    # ▶ Random seed
    np.random.seed(42)

    # ▶ Font parameters
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams.update({'axes.labelsize': 15})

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

                #--- Magnelli+20 Comparison ---

    # ▶ Mortlock+15 parameters for Schechter function (For comparison with Magnelli+20)
    mortlock_params = {(0.3, 0.6): [10.821, -3.305, -1.416],
                       (0.6, 1.0): [10.755, -3.264, -1.441],
                       (1.0, 1.6): [10.681, -3.24, -1.411],
                       (1.6, 2.3): [10.976, -4.0, -1.753],
                       (2.3, 3.2): [11.08, -4.41, -1.92]
    }

    # ▶ Magnelli+20 parameters for fdust(M)
    fdust_params = {
        (0.3, 0.6): (3.4e-4, -0.85),
        (0.6, 1.0): (4.2e-3, -0.38),
        (1.0, 1.6): (1.7e-2, 0.33),
        (1.6, 2.3): (2.1e-2, 0.14),
        (2.3, 3.2): (2.7e-2, 0.14)
    }

                #--- This Study ---

    # ▶ A & B parameters for fdust(M) from the local MCMC fit (local_fit option)
    fdust_params_local_weibel = {
        (0.3, 0.6): (4.747e-03, 0.067),
        (0.6, 1.0): (2.845e-03, -0.286),
        (1.0, 1.6): (7.439e-03, -0.046),
        (1.6, 2.3): (1.249e-02, 0.049),
        (2.3, 3.2): (2.120e-02, 0.180),
        (3.2, 4.2): (6.251e-03, 0.021),
        (4.2, 5.5): (1.929e-02, 0.955),
        (5.5, 7.5): (3.593e-02, 0.998),
    }

    # ▶ A & B parameters errors for fdust(M) from the local MCMC fit (local_fit option)
    fdust_params_errors_weibel = {
        (0.3, 0.6): ((1.3e-03, 1.4e-03), (0.759, 0.386)),
        (0.6, 1.0): ((8.9e-04, 8.8e-04), (0.266, 0.206)),
        (1.0, 1.6): ((1.2e-03, 1.2e-03), (0.167, 0.144)),
        (1.6, 2.3): ((1.4e-03, 1.5e-03), (0.130, 0.115)),
        (2.3, 3.2): ((1.8e-03, 1.8e-03), (0.090, 0.087)),
        (3.2, 4.2): ((1.3e-03, 1.4e-03), (0.215, 0.185)),
        (4.2, 5.5): ((9.3e-03, 8.4e-03), (0.357, 0.404)),
        (5.5, 7.5): ((3.6e-02, 2.6e-02), (0.350, 0.529)),
    }

    
    # ▶ Mortlock+15 for z < 3 & Weibel+24 for z > 3 parameters for Schechter function
    params_global = {
        (0.3, 0.6): [10.821, -3.305, -1.416],
        (0.6, 1.0): [10.755, -3.264, -1.441],
        (1.0, 1.6): [10.681, -3.24, -1.411],
        (1.6, 2.3): [10.976, -4.0, -1.753],
        (2.3, 3.2): [11.08, -4.41, -1.92],
        (3.2, 4.2): [11.025, -4.496, -1.818],
        (4.2, 5.5): [10.364, -4.132, -1.85],
        (5.5, 7.5): [10.005, -4.312, -1.94],
        (7.5, 9.5): [10.0, -4.896, -2.078],
    }

    # ▶ Import stacking results
    results = pd.read_csv(results_stacking_path)
    results_OD = pd.read_csv(results_stacking_path_OD)

    # ▶ Update cumulative data (remove NIKA2)
    cumul_data = results[
        (results['Stacking_Type'] == 'cumulative') & 
        (results['Survey'] != 'NIKA2')
    ]
    cumul_data_OD = results_OD[
        (results_OD['Stacking_Type'] == 'cumulative') & 
        (results_OD['Survey'] != 'NIKA2')
    ]

    redshift_bins = [
        (0.3, 0.6), (0.6, 1.0), (1.0, 1.6), (1.6, 2.3),
        (2.3, 3.2), (3.2, 4.2), (4.2, 5.5), (5.5, 7.5), (7.5, 9.5)
    ]

    n_bins = len(redshift_bins)
    ncols = 4
    nrows = math.ceil(n_bins / ncols)
    square_size = 5
    fig = plt.figure(figsize=(square_size * ncols, square_size * nrows * 0.8))
    fig.patch.set_facecolor('white') 
    gs = GridSpec(nrows, ncols, figure=fig, wspace=0, hspace=0)
    axes = []

    # ▶ Create subplots
    for i in range(n_bins):
        ax = fig.add_subplot(gs[i // ncols, i % ncols])
        axes.append(ax)

    if len(axes) > 10:
        fig.add_subplot(gs[2, 2]).axis('off')
        fig.add_subplot(gs[2, 3]).axis('off')
    
    if local_fit == "yes":

        # ▶ Fit emcee local weibel
        
        fdust_params_weibel = {}
        fdust_params_errors_weibel = {}
        fdust_params_is_limit_weibel = {}
        
        # ▶ Loop over redshift bins
        for (z_min, z_max) in tqdm(redshift_bins, desc="Fitting bins"):
            
            z_cumul = cumul_data[
                (cumul_data['Z_Min'] == z_min) & 
                (cumul_data['Z_Max'] == z_max) &
                (cumul_data['Survey'] != 'NIKA2')
            ]

            logM_star_nom, log_phi_star_nom, alpha_nom = params_global[(z_min, z_max)]

            logM_vals_all = np.array(z_cumul['Mass_Min'])
            rho_all = np.array(z_cumul['Dust_Mass_Density'])
            err_all = np.array(z_cumul['Dust_Density_Uncertainty'])

            mass_limit = completeness_limits.get((z_min, z_max), 6.7)

            # ➤ Cut : exclure flux ≤ 0
            mask_pos = rho_all > 0
            logM_pos = logM_vals_all[mask_pos]
            rho_pos = rho_all[mask_pos]
            err_pos = err_all[mask_pos]
            snr_pos = rho_pos / np.maximum(err_pos, 1e-10)

            # ➤ Masque de sélection final
            mask_final = (logM_pos >= mass_limit) & (snr_pos > 0.3)
            logM_min_vals = logM_pos[mask_final]
            logM_pivot = 10.7
            rho_dust_obs = rho_pos[mask_final]
            rho_dust_err = err_pos[mask_final]   

            # ▶ Exclude GOODS data
            if (z_min, z_max) == (4.2, 5.5):
                mask_exclude = ~(
                    ((np.isclose(logM_min_vals, 8.5, atol=0.01)) | (np.isclose(logM_min_vals, 9.0, atol=0.01))) &
                    (z_cumul['Survey'][mask_pos][mask_final].values == 'GOODS')
                )
                logM_min_vals = logM_min_vals[mask_exclude]
                rho_dust_obs = rho_dust_obs[mask_exclude]
                rho_dust_err = rho_dust_err[mask_exclude]

            # ▶ Check before MCMC (essential security)
            if len(logM_min_vals) == 0:
                print(f"[LOCAL FIT WEIBEL] {z_min} < z < {z_max}:  no valid GOODS data — Fit skipped")
                fdust_params_weibel[(z_min, z_max)] = (np.nan, np.nan)
                fdust_params_errors_weibel[(z_min, z_max)] = (np.nan, np.nan)
                fdust_params_is_limit_weibel[(z_min, z_max)] = True
                continue

            # ▶ Monte Carlo
            nwalkers = 40
            nsteps = 1000

            # ▶ walkers initialization
            p0_center = np.array([1e-3, 0.5])
            p0_walkers = p0_center + 1e-3 * np.random.randn(nwalkers, 2)

            # ▶ MCMC fit
            sampler = emcee.EnsembleSampler(
                nwalkers, 2, log_posterior_fdust_simple,
                args=(logM_min_vals, rho_dust_obs, rho_dust_err,
                    (logM_star_nom, log_phi_star_nom, alpha_nom), logM_pivot)
            )
            sampler.run_mcmc(p0_walkers, nsteps, progress=True)

            # ▶ Automatic discard and thin calculation from autocorrelation
            try:
                tau = sampler.get_autocorr_time(tol=0)
                discard = int(2 * np.max(tau))
                thin = int(0.5 * np.min(tau))
            except emcee.autocorr.AutocorrError:
                discard = 500
                thin = 5

            flat_all = sampler.get_chain(discard=discard, flat=True, thin=thin)

            # ▶ Estimation of asymmetric errors from posterior quantiles
            A_q16, A_q50, A_q84 = np.percentile(flat_all[:, 0], [16, 50, 84])
            B_q16, B_q50, B_q84 = np.percentile(flat_all[:, 1], [16, 50, 84])

            A_best_weibel = A_q50
            A_err_minus = A_q50 - A_q16
            A_err_plus  = A_q84 - A_q50

            B_best_weibel = B_q50
            B_err_minus = B_q50 - B_q16
            B_err_plus  = B_q84 - B_q50

            # ▶ Compute model prediction using best-fit parameters
            model_rho = []
            for logM_min in logM_min_vals:
                result, _ = quad(
                    lambda logM: fdust(10**logM, A_best_weibel, B_best_weibel, logM_pivot) *
                                 schechter_smf(10**logM, logM_star_nom, log_phi_star_nom, alpha_nom) *
                                 10**logM * np.log(10),
                    logM_min, 13, limit=500
                )
                model_rho.append(result)
            model_rho = np.array(model_rho)

            # ▶ Compute reduced χ² to evaluate fit quality
            chi2_manual = np.sum(((rho_dust_obs - model_rho) / rho_dust_err)**2)
            dof = max(len(rho_dust_obs) - 2, 1)
            chi2_red = chi2_manual / dof
            print(f"[χ² FINAL] {z_min} < z < {z_max} : χ² = {chi2_manual:.2f}, reduced = {chi2_red:.2f} (dof = {dof})")

            # ▶ Store fitted parameters and error bars
            fdust_params_is_limit_weibel[(z_min, z_max)] = False
            fdust_params_weibel[(z_min, z_max)] = (A_best_weibel, B_best_weibel)
            fdust_params_errors_weibel[(z_min, z_max)] = (A_err_minus, A_err_plus, B_err_minus, B_err_plus)

            print(f"[LOCAL FIT WEIBEL] {z_min} < z < {z_max}: A = {A_best_weibel:.3e} ± {A_err_plus:.1e} / {A_err_minus:.1e}, B = {B_best_weibel:.3f} ± {B_err_plus:.3f} / {B_err_minus:.3f}")

            # ▶ Generate and save corner plot of posterior distributions
            fig_corner_AB = corner.corner(
                flat_all,
                labels=["A", "B"],
                truths=[A_best_weibel, B_best_weibel],
                show_titles=True,
                title_fmt=".3f", 
                title_kwargs={"fontsize": 12},
            )
            fig_corner_AB.suptitle(
                f"{z_min} < z < {z_max}   |   A = {A_best_weibel:.3e} ± {A_err_plus:.1e} / {A_err_minus:.1e}   |   B = {B_best_weibel:.3f} ± {B_err_plus:.3f} / {B_err_minus:.3f}",
                fontsize=13, y=1.03
            )

            fig_corner_AB.savefig(
                f"{output_path_corner_fdust_A_B_zmin}/corner_fdust_A_B_zmin{z_min}_zmax{z_max}.png",
                dpi=300)
            plt.close(fig_corner_AB)
    else:
        pass

    # ▶ Plot cumulative dust mass density for each redshift bin
    for idx, (z_min, z_max) in enumerate(redshift_bins):
        ax = axes[idx]

        # ▶ Select cumulative data for main surveys (excluding NIKA2)
        z_cumul = cumul_data[
            (cumul_data['Z_Min'] == z_min) & 
            (cumul_data['Z_Max'] == z_max) & 
            (cumul_data['Survey'] != 'NIKA2')
        ]
        z_cumul_OD = cumul_data_OD[
            (cumul_data_OD['Z_Min'] == z_min) & 
            (cumul_data_OD['Z_Max'] == z_max) & 
            (cumul_data_OD['Survey'] != 'NIKA2')
        ]

        # ▶ Mass completeness limit for current redshift bin
        mass_limit = completeness_limits.get((z_min, z_max), 6.7)

        z_cumul_plot = z_cumul
        z_cumul_plot_OD = z_cumul_OD

        # ▶ Loop over surveys (ASPECS and GOODS)
        for field in ['ASPECS', 'GOODS']:
            z_field = z_cumul_plot[z_cumul_plot['Survey'] == field]

            if len(z_field) == 0:
                continue

            # ▶ Plot points: detections (SNR ≥ 3) and upper limits (SNR < 3)
            for _, row in z_field.iterrows():
                mass = row['Mass_Min']
                rho_raw = row['Dust_Mass_Density']
                rho = rho_raw if rho_raw > 0 else 1e-7
                sigma_rho_dust = row['Dust_Density_Uncertainty']
                sigma_aperture = row['Stack_Uncertainty']
                snr = row['Aperture_SNR']

                if mass >= 8.0:
                    if mass > mass_limit and rho > 0:
                        print(f"{mass:.1f} : {rho/1e5:.2f}$\\pm${sigma_rho_dust/1e5:.2f}")
                    else:
                        print(f"{mass:.1f} : -")

                if snr < 3:
                    facecolor = '#FFD699' if field == 'GOODS' else '#FF9999'
                    zorder_point = 5 if field == 'GOODS' else 6
                    ax.errorbar(mass, rho, yerr=sigma_rho_dust, fmt='none',
                                ecolor='black', elinewidth=1, capsize=3, zorder=2)
                    ax.scatter(mass, rho, s=250, facecolors=facecolor,
                               edgecolors='white', linewidths=2.3, zorder=zorder_point)

                if snr >= 3:
                    facecolor = 'darkorange' if field == 'GOODS' else 'red'
                    zorder_point = 7 if field == 'GOODS' else 8
                    ax.errorbar(mass, rho, yerr=sigma_rho_dust, fmt='none',
                                ecolor='black', elinewidth=1, capsize=3, zorder=2)
                    ax.scatter(mass, rho, s=250, facecolors=facecolor,
                               edgecolors='white', linewidths=2.3, zorder=zorder_point)

        # ▶ Overlay OD GOODS data for z > 3.2 (faint contours)
        if z_min >= 0.3:
            for field in ['GOODS']:
                z_field_OD = z_cumul_plot_OD[z_cumul_plot_OD['Survey'] == field]

                if len(z_field_OD) == 0:
                    continue

                for _, row in z_field_OD.iterrows():
                    mass = row['Mass_Min']
                    rho_raw = row['Dust_Mass_Density']
                    rho = rho_raw if rho_raw > 0 else 1e-7
                    sigma_rho_dust = row['Dust_Density_Uncertainty']
                    snr = row['Aperture_SNR']

                    if snr < 3:
                        facecolor = '#F2F2F2'
                        zorder_point = 3
                        ax.errorbar(mass, rho, yerr=sigma_rho_dust, fmt='none',
                                    ecolor='black', elinewidth=1, capsize=0, zorder=2, alpha=0.5)
                        ax.scatter(mass, rho, s=250, facecolors=facecolor,
                                   edgecolors='white', linewidths=2.3, zorder=zorder_point)

                    if snr >= 3:
                        facecolor = 'lightgray'
                        zorder_point = 3
                        ax.errorbar(mass, rho, yerr=sigma_rho_dust, fmt='none',
                                    ecolor='black', elinewidth=1, capsize=0, zorder=2, alpha=0.5)
                        ax.scatter(mass, rho, s=250, facecolors=facecolor,
                                   edgecolors='white', linewidths=2.3, zorder=zorder_point)

        # ▶ Plot local fits of Magnelli+20 using Mortlock+15 SMF parameters (solid gray curve).
        if (z_min, z_max) in mortlock_params and (z_min, z_max) in fdust_params:
            logM_star, log_phi_star, alpha_smf = mortlock_params[(z_min, z_max)]
            A, B = fdust_params[(z_min, z_max)]
            rho_vals = []
            M_vals = np.linspace(6.7, 13.0, 300)

            for logM_min in M_vals:
                def integrand(logM):
                    M = 10**logM
                    return fdust(M, A, B, logM_pivot=10.7) * \
                           schechter_smf(M, logM_star, log_phi_star, alpha_smf) * M * np.log(10)
                result, _ = quad(integrand, logM_min, 13, limit=500)
                rho_vals.append(result)

            ax.plot(M_vals, rho_vals, linestyle='-', color='darkgray', linewidth=2.7, zorder=0)

        #             ---   This Study :   ---

        # ▶ Plot local fits using using Mortlock+15 & Weibel+24 SMF parameters (solid black curve).
        if (z_min, z_max) in fdust_params_local_weibel and (z_min, z_max) in params_global:
            logM_star, log_phi_star, alpha_smf = params_global[(z_min, z_max)]
            A_weibel, B_weibel = fdust_params_local_weibel[(z_min, z_max)]
            M_vals = np.linspace(6.7, 12.0, 300)
            rho_vals_weibel = []
            z_center = (z_min + z_max) / 2

            for logM_min in M_vals:
                result_local, _ = quad(
                    lambda logM: fdust(10**logM, A_weibel, B_weibel, logM_pivot=10.7) *
                                 schechter_smf(10**logM, logM_star, log_phi_star, alpha_smf) *
                                 10**logM * np.log(10),
                    logM_min, 13, limit=500
                )
                rho_vals_weibel.append(result_local)

                if np.isclose(logM_min, 8.0, atol=1e-2):
                    print(f"[Fit local Weibel] z ∈ [{z_min}, {z_max}] → ρ_dust(M > 10^8) = {result_local:.2e} M☉/Mpc³")

            ax.plot(M_vals, rho_vals_weibel, linestyle='-', color='black', linewidth=2.7, zorder=0)

        # ▶ Plot global fits using using Mortlock+15 & Weibel+24 SMF parameters (dashed black curve).
        if (z_min, z_max) in fdust_params_local_weibel and (z_min, z_max) in params_global:
            logM_star, log_phi_star, alpha_smf = params_global[(z_min, z_max)]
            A_weibel, B_weibel = fdust_params_local_weibel[(z_min, z_max)]
            M_vals = np.linspace(6.7, 12.0, 300)
            rho_vals_global_fit_weibel = []
            z_center = (z_min + z_max) / 2

            for logM_min in M_vals:
                result_global, _ = quad(
                    lambda logM: fdust_global_updated(10**logM, z_center) *
                                 schechter_smf(10**logM, logM_star, log_phi_star, alpha_smf) *
                                 10**logM * np.log(10),
                    logM_min, 13, limit=500
                )
                rho_vals_global_fit_weibel.append(result_global)

            ax.plot(M_vals, rho_vals_global_fit_weibel, linestyle='--', color='black', linewidth=2.7, zorder=0)

        # ▶ Set axis scale and formatting
        ax.set_yscale('log')
        ax.set_ylim(1100, 1.1e6)
        ax.set_xlim(7.3, 12.2)
        ax.set_xticks([8, 9, 10, 11, 12])
        ax.set_xticklabels([r'$8$', r'$9$', r'$10$', r'$11$', r'$12$'])
        ax.set_yticks([1e4, 1e5, 1e6])
        ax.set_yticklabels([r'$10^4$', r'$10^5$', r'$10^6$'])
        ax.xaxis.set_minor_locator(MultipleLocator(0.1))
        ax.tick_params(axis='both', which='both', direction='in', top=True, bottom=True, left=True, right=True)

    # ▶ Format ticks, axis labels, and redshift annotations
    for i, ax in enumerate(axes):
        ax.tick_params(axis='both', which='major', labelsize=25, pad=10, width=2.5)
        ax.tick_params(axis='both', which='minor', labelsize=25, pad=6, width=1.5)
        ax.tick_params(axis='both', colors='black')
        ax.xaxis.label.set_color('black')
        ax.yaxis.label.set_color('black')
        if i not in [4, 5, 6, 7]: ax.tick_params(labelbottom=False)
        if i not in [0, 4, 8]: ax.tick_params(labelleft=False)
        if i == 6:
            ax.set_xlabel(r'$\log_{10}(M_* / M_{\odot})\; \; \; [\mathrm{M_{\odot}}]$', fontsize=33, family='serif')
            ax.xaxis.set_label_coords(0.5, -0.15)
        if i == 4:
            ax.set_ylabel(r'$\rho_{\mathrm{dust}}(M_* > M)\; \; \; [\mathrm{M_\odot}/\mathrm{Mpc}^3]$', fontsize=33, family='serif')

        # ▶ Add redshift bin label
        z_min, z_max = redshift_bins[i]
        text = ax.text(0.95, 0.05, f'{z_min} < z < {z_max}', transform=ax.transAxes,
                       ha='right', va='bottom', fontsize=20,
                       bbox=dict(facecolor='white', alpha=0.8, pad=5))
        text.set_zorder(10)

    # ▶ Add gray area below completeness limit
    for idx, (z_min, z_max) in enumerate(redshift_bins):
        ax = axes[idx]
        mass_limit = completeness_limits.get((z_min, z_max))
        ax.axvspan(6.7, mass_limit, color='lightgray', alpha=0.3, zorder=0)

    axes[-1].set_visible(False)

    # ▶ Adjust global layout and spacing
    plt.tight_layout(pad=0)
    plt.subplots_adjust(left=0.05, right=0.86, bottom=0.05, top=0.95, wspace=0, hspace=0)
    axes[4].yaxis.set_label_coords(-0.18, 1)
    axes[6].xaxis.set_label_coords(0.05, -0.13)

    # ▶ Legend for survey markers (ASPECS / GOODS)
    legend_points = [
        Line2D([0], [0], marker='o', markerfacecolor='red', markeredgecolor='white',
               markeredgewidth=3, markersize=16, linestyle='None'),
        Line2D([0], [0], marker='o', markerfacecolor='#F2F2F2', markeredgecolor='white',
               markeredgewidth=3, markersize=16, linestyle='None'),
        Line2D([0], [0], marker='o', markerfacecolor='darkorange', markeredgecolor='white',
               markeredgewidth=3, markersize=16, linestyle='None'),
        Line2D([0], [0], marker='o', markerfacecolor='#FF9999', markeredgecolor='white',
               markeredgewidth=3, markersize=16, linestyle='None')
    ]

    # ▶ Legend for OD GOODS points
    legend_points2 = [
        Line2D([0], [0], marker='o', markerfacecolor='lightgray', markeredgecolor='white',
               markeredgewidth=3, markersize=16, linestyle='None'),
        Line2D([0], [0], marker='o', markerfacecolor='#FFD699', markeredgecolor='white',
               markeredgewidth=3, markersize=16, linestyle='None')
    ]

    # ▶ Legend labels for each point category (SNR ≥ 3 and SNR < 3)
    legend_labels = [
        # Column 1
        r'ASPECS $ \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \boldsymbol{\mathbf{S}_{\mathbf{ap}}/N_{\mathbf{ap}} \geq 3}$',
        r'GOODS $ \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \boldsymbol{\mathbf{S}_{\mathbf{ap}}/N_{\mathbf{ap}} \geq 3}$',
        r'GOODS w/o Over. $\boldsymbol{\mathbf{S}_{\mathbf{ap}}/N_{\mathbf{ap}} \geq 3}$',
        # Column 2
        r'ASPECS $ \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \boldsymbol{\mathbf{S}_{\mathbf{ap}}/N_{\mathbf{ap}} < 3}$',
        r'GOODS $ \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \; \boldsymbol{\mathbf{S}_{\mathbf{ap}}/N_{\mathbf{ap}} < 3}$',
        r'GOODS w/o Over. $\boldsymbol{\mathbf{S}_{\mathbf{ap}}/N_{\mathbf{ap}} < 3}$'
    ]

    # ▶ Define legend entries for model curves (literature and this work)
    legend_curves = [
        Line2D([0], [0], color='darkgray', lw=2.5, linestyle='-', label=r'Magnelli$^{\boldsymbol{+20}}$ Fit Local'),
    ]

    legend_curves2 = [
        Line2D([0], [0], color='black', lw=2.5, linestyle='-', label=r'Fit Local'),
        Line2D([0], [0], color='black', lw=2.5, linestyle='--', label=r'Fit Global')
    ]

    # ▶ Add "This study :" label above curve legend
    fig.text(0.6, 0.26, 'This study :', fontsize=27, weight='bold', color='black')

    # ▶ Create combined legend for point markers (detections and upper limits)
    leg1 = fig.legend(
        handles=legend_points + legend_points2,
        labels=legend_labels,
        loc='lower center',
        bbox_to_anchor=(0.6, 0.05),
        fontsize=23,
        frameon=False,
        ncol=2,
    )
    for text in leg1.get_texts():
        text.set_color('black')

    # ▶ Add legend for literature curve (e.g., Magnelli+20)
    leg3 = fig.legend(
        handles=legend_curves,
        loc='lower center',
        bbox_to_anchor=(0.15, 0.13),
        fontsize=23,
        frameon=False,
        ncol=1
    )
    for text in leg3.get_texts():
        text.set_color('black')

    # ▶ Add legend for fits from this work (local + global)
    leg4 = fig.legend(
        handles=legend_curves2,
        loc='lower center',
        bbox_to_anchor=(0.6, 0.19),
        fontsize=23,
        frameon=False,
        ncol=2
    )
    for text in leg4.get_texts():
        text.set_color('black')

    # ▶ Save the full cumulative plot to file
    plt.savefig(output_path_cumulative_plot, dpi=300, bbox_inches='tight')


    if global_fit == "yes":

        # ▶ EMCEE Global Fit for A(z) and B(z)

        # ▶ Initialize previously calculated local fit parameters

        # ▶ Exclude the last bin (poorly constrained at high-z)
        z_bins_weibel = [zbin for zbin in fdust_params_local_weibel if zbin != (7.5, 9.5)]

        # ▶ Extract bin centers and best-fit parameters (A, B) and their asymmetric errors
        z_mids       = np.array([(zmin + zmax) / 2 for zmin, zmax in z_bins_weibel])
        A_vals       = np.array([fdust_params_local_weibel[z][0] for z in z_bins_weibel])
        B_vals       = np.array([fdust_params_local_weibel[z][1] for z in z_bins_weibel])
        A_errs_low   = np.array([fdust_params_errors_weibel[z][0][0] for z in z_bins_weibel])
        A_errs_high  = np.array([fdust_params_errors_weibel[z][0][1] for z in z_bins_weibel])
        B_errs_low   = np.array([fdust_params_errors_weibel[z][1][0] for z in z_bins_weibel])
        B_errs_high  = np.array([fdust_params_errors_weibel[z][1][1] for z in z_bins_weibel])
        B_errs       = np.sqrt(B_errs_low**2 + B_errs_high**2) / 2  # ▶ Symmetrized mean error for B

        # ▶ Fit log10(A(z)) using MCMC with asymmetric errors
        z_all         = np.array(z_mids)
        logA_all      = np.log10(A_vals)
        logA_errs_low = A_errs_low / (A_vals * np.log(10))  # ▶ Propagation of asymmetric errors to log space
        logA_errs_high= A_errs_high / (A_vals * np.log(10))

        # ▶ Define log-likelihood function for logA with asymmetric uncertainties
        def log_likelihood(theta, z, logA, logA_err_low, logA_err_high):
            A0, A1, A3 = theta
            x = np.log10(1 + z)
            model = A0 + A1 * x + A3 * x**2
            sigma = np.where(model < logA, logA_err_low, logA_err_high)
            return -0.5 * np.sum(((logA - model) / sigma)**2 + np.log(2 * np.pi * sigma**2))

        # ▶ Uniform bounded prior on parameters
        def log_prior(theta):
            A0, A1, A3 = theta
            if -10 < A0 < 10 and -10 < A1 < 10 and -10 < A3 < 10:
                return 0.0
            return -np.inf

        # ▶ Posterior probability = prior + likelihood
        def log_posterior(theta, z, logA, logA_err_low, logA_err_high):
            lp = log_prior(theta)
            return lp + log_likelihood(theta, z, logA, logA_err_low, logA_err_high) if np.isfinite(lp) else -np.inf

        # ▶ Initialize MCMC sampler
        ndim = 3
        nwalkers = 32
        nsteps = 15000
        discard = 3000
        thin = 10
        p0 = np.array([-2.5, 0.5, -1.0]) + 1e-1 * np.random.randn(nwalkers, ndim)

        # ▶ Run MCMC
        sampler = emcee.EnsembleSampler(
            nwalkers, ndim, log_posterior,
            args=(z_all, logA_all, logA_errs_low, logA_errs_high)
        )
        sampler.run_mcmc(p0, nsteps, progress=True)

        # ▶ Flatten the chains and extract posterior distributions
        flat_samples = sampler.get_chain(discard=discard, thin=thin, flat=True)

        # ▶ Compute median values and standard deviations of fitted parameters
        A0_fit, A1_fit, A3_fit = np.median(flat_samples, axis=0)
        A0_err, A1_err, A3_err = np.std(flat_samples[:, 0]), np.std(flat_samples[:, 1]), np.std(flat_samples[:, 2])

        # ▶ Display fitted parameters with errors
        print(f"A0 = {A0_fit:.3f} ± {A0_err:.3f}")
        print(f"A1 = {A1_fit:.3f} ± {A1_err:.3f}")
        print(f"A3 = {A3_fit:.3f} ± {A3_err:.3f}")

        # ▶ Posterior visualization and reduced chi-square

        fig_corner = corner.corner(
            flat_samples,
            labels=["A0", "A1", "A3"],
            truths=[A0_fit, A1_fit, A3_fit],
            show_titles=True,
            title_fmt=".3f",
            title_kwargs={"fontsize": 12}
        )
        fig_corner.savefig(output_path_corner_fdust_logA_fit, dpi=300, bbox_inches="tight")
        plt.close(fig_corner)

        # ▶ Compute model and residuals
        x_all = np.log10(1 + z_all)
        model_fit = A0_fit + A1_fit * x_all + A3_fit * x_all**2
        sigma = np.where(model_fit < logA_all, logA_errs_low, logA_errs_high)
        residuals = (logA_all - model_fit) / sigma
        chi2 = np.sum(residuals**2)
        dof = len(z_all) - ndim
        chi2_reduced = chi2 / dof
        print(f"Reduced Chi-square = {chi2_reduced:.3f}")

        # ▶ Prediction and uncertainty on A(z)

        z_fit = np.linspace(0, 10, 300)
        x_fit = np.log10(1 + z_fit)
        logA_best = A0_fit + A1_fit * x_fit + A3_fit * x_fit**2

        # ▶ 300 random samples from posterior to estimate confidence band
        logA_samples = np.array([
            A0 + A1 * x_fit + A3 * x_fit**2
            for A0, A1, A3 in flat_samples[np.random.choice(len(flat_samples), 300, replace=False)]
        ])
        logA_low = np.percentile(logA_samples, 16, axis=0)
        logA_high = np.percentile(logA_samples, 84, axis=0)

        # ▶ Back-convert to linear scale
        A_best = 10**logA_best
        A_low = 10**logA_low
        A_high = 10**logA_high

        # ▶ Final plot: A(z) fit + confidence region

        fig_fdust, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 8), sharex=True)

        # ▶ Plot confidence band and median fit
        ax1.fill_between(z_fit, A_low, A_high, color='gray', alpha=0.4, label='68% credible')
        ax1.plot(z_fit, A_best, 'k--', linewidth=1.5, label='Median fit')

        # ▶ Plot observed values with error bars
        ax1.errorbar(
            z_mids, A_vals,
            yerr=[A_errs_low, A_errs_high],
            fmt='o', color='red',
            markeredgecolor='white', markersize=9.5,
            markeredgewidth=2, ecolor='gray', elinewidth=1,
        )

        ax1.set_ylabel("A – Normalization")
        ax1.set_yscale('log')
        ax1.set_xlim(0, 10)
        ax1.set_ylim(1e-5, 0)

        # ▶ Fit of B(z) – Slope of fdust(M*, z) relation

        def log_likelihood_B_asym(theta, z, B, B_err_low, B_err_high):
            """▶ Log-likelihood with asymmetric errors."""
            B0, B1 = theta
            x = np.log10(1 + z)
            model = B0 + B1 * x
            sigma = np.where(model < B, B_err_low, B_err_high)
            return -0.5 * np.sum(((B - model) / sigma)**2 + np.log(2 * np.pi * sigma**2))

        def log_prior_B(theta):
            """▶ Uniform prior on (B0, B1)"""
            B0, B1 = theta
            if -2 < B0 < 2 and -2 < B1 < 4:
                return 0.0
            return -np.inf

        def log_posterior_B_asym(theta, z, B, B_err_low, B_err_high):
            """▶ Posterior = prior + likelihood"""
            lp = log_prior_B(theta)
            return lp + log_likelihood_B_asym(theta, z, B, B_err_low, B_err_high) if np.isfinite(lp) else -np.inf

        # ▶ MCMC fit parameters for B(z)
        ndim_B, nwalkers_B = 2, 48
        nsteps_B = 6000
        discard_B = int(0.2 * nsteps_B)
        p0_B = np.array([0.1, 0.0]) + 5e-3 * np.random.randn(nwalkers_B, ndim_B)

        # ▶ Run MCMC for B(z)
        sampler_B = emcee.EnsembleSampler(
            nwalkers_B, ndim_B, log_posterior_B_asym,
            args=(z_mids, B_vals, B_errs_low, B_errs_high)
        )
        sampler_B.run_mcmc(p0_B, nsteps_B, progress=True)

        # ▶ Flatten MCMC chains
        flat_samples_B = sampler_B.get_chain(discard=discard_B, flat=True)

        # ▶ Extract median and std dev of posterior
        B0_fit, B1_fit = np.median(flat_samples_B, axis=0)
        B0_err, B1_err = np.std(flat_samples_B[:, 0]), np.std(flat_samples_B[:, 1])
        print(f"B0 = {B0_fit:.3f} ± {B0_err:.3f}")
        print(f"B1 = {B1_fit:.3f} ± {B1_err:.3f}")

        # ▶ Posterior visualization for B
        fig_corner_B = corner.corner(
            flat_samples_B,
            labels=["B0", "B1"],
            truths=[B0_fit, B1_fit],
            show_titles=True,
            title_fmt=".3f",
            title_kwargs={"fontsize": 12}
        )
        fig_corner_B.savefig(output_path_corner_fdust_B_fit, dpi=300)
        plt.close(fig_corner_B)

        # ▶ Compute reduced chi-square for B(z)
        x_mids = np.log10(1 + z_mids)
        model_B_fit = B0_fit + B1_fit * x_mids
        residuals_B = (B_vals - model_B_fit) / B_errs
        chi2_B = np.sum(residuals_B**2)
        chi2_reduced_B = chi2_B / (len(z_mids) - ndim_B)
        print(f"Reduced Chi-square B(z) = {chi2_reduced_B:.3f}")

        # ▶ Confidence band from 300 random samples of B posterior
        x_vals = np.log10(1 + z_fit)
        B_best = B0_fit + B1_fit * x_vals
        B_samples = np.array([
            B0 + B1 * x_vals
            for B0, B1 in flat_samples_B[np.random.choice(len(flat_samples_B), 300, replace=False)]
        ])
        B_low = np.percentile(B_samples, 16, axis=0)
        B_high = np.percentile(B_samples, 84, axis=0)

        # ▶ Final plot: B(z) fit + confidence region
        ax2.fill_between(z_fit, B_low, B_high, color='gray', alpha=0.4, label='68% credible')
        ax2.plot(z_fit, B_best, 'k--', linewidth=1.5, label='Median fit')

        ax2.errorbar(
            z_mids, B_vals,
            yerr=[B_errs_low, B_errs_high],
            fmt='o', color='red',
            markeredgecolor='white', markersize=9.5,
            markeredgewidth=2, ecolor='gray', elinewidth=1,
            label='Observed'
        )

        ax2.set_xlabel("Redshift z")
        ax2.set_ylabel("B – Slope")
        ax2.set_xlim(0, 10)

        # ▶ Final layout and save figure
        plt.tight_layout()
        plt.savefig(output_path_fdust_evolution, dpi=300)
        plt.close(fig_fdust)
    else:
        pass