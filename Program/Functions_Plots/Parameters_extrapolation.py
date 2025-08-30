import numpy as np
from scipy.interpolate import interp1d
import pprint

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
#            Interpolation of Schechter parameters             #
#             (Use for plot mass functions for QG)             #
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ▶ from Weaver+23 Quiescent galaxies only (QG) (Table C.3.)
# ▶ Source bins: (z_min, z_max, logM*, α₁, φ₁, α₂, φ₂)
source_bins = [
    (0.2, 0.5, 10.90, -1.82, 0.80e-5, -0.63, 90.81e-5),
    (0.5, 0.8, 10.88, -2.01, 0.19e-5, -0.46, 94.44e-5),
    (0.8, 1.1, 10.89, -2.01, 0.11e-5, -0.47, 96.00e-5),
    (1.1, 1.5, 10.63, -2.01, 0.12e-5,  0.11, 70.06e-5),
    (1.5, 2.0, 10.48,   None,   None ,  0.54, 35.38e-5),
    (2.0, 2.5, 10.49,   None,   None ,  0.66, 11.49e-5),
    (2.5, 3.0, 10.33,   None,   None ,  1.30,  5.66e-5),
    (3.0, 3.5, 10.41,   None,   None ,  1.41,  2.12e-5),
    (3.5, 4.5, 10.58,   None,   None ,  0.95,  1.36e-5),
    (4.5, 5.5, 10.76,   None,   None ,  0.95,  0.29e-5),
]

# ▶ Target bins: (z_min, z_max)
target_bins = [
    (0.3, 0.6), (0.6, 1.0), (1.0, 1.6),
    (1.6, 2.3), (2.3, 3.2), (3.2, 4.2), (4.2, 5.5)
]

# ▶ Compute centers and log(1+z) for target and source bins
target_centers   = np.array([(z0 + z1)/2 for z0, z1 in target_bins])
log1pz_target    = np.log10(1 + target_centers)
src_centers      = np.array([(z0 + z1)/2 for z0, z1, *_ in source_bins])
log1pz_source    = np.log10(1 + src_centers)

# ▶ Extract parameters from source bins
logM_star_src = np.array([b[2] for b in source_bins])
alpha1_src    = np.array([b[3] for b in source_bins])
phi1_src      = np.array([b[4] for b in source_bins])
alpha2_src    = np.array([b[5] for b in source_bins])
phi2_src      = np.array([b[6] for b in source_bins])

# ▶ Convert None to NaN for interpolation
to_float_nan = lambda arr: np.array([np.nan if v is None else float(v) for v in arr])
alpha1_src = to_float_nan(alpha1_src)
phi1_src   = to_float_nan(phi1_src)
alpha2_src = to_float_nan(alpha2_src)
phi2_src   = to_float_nan(phi2_src)

# ▶ Take log10 of φ values
log_phi1_src = np.log10(phi1_src)
log_phi2_src = np.log10(phi2_src)

# ▶ Safe interpolation function ignoring NaNs
def interpolate_safe(x_src, y_src, x_tgt):
    valid = np.isfinite(y_src)
    f = interp1d(x_src[valid], y_src[valid], kind='linear', fill_value='extrapolate')
    return f(x_tgt)

# ▶ Interpolate each parameter to target bins
logM_star_tgt = interpolate_safe(log1pz_source, logM_star_src, log1pz_target)
log_phi1_tgt  = interpolate_safe(log1pz_source, log_phi1_src,  log1pz_target)
alpha1_tgt    = interpolate_safe(log1pz_source, alpha1_src,     log1pz_target)
log_phi2_tgt  = interpolate_safe(log1pz_source, log_phi2_src,  log1pz_target)
alpha2_tgt    = interpolate_safe(log1pz_source, alpha2_src,     log1pz_target)

# ▶ Define redshift centers for α₁ / φ₁ cutoff (set to None for z > 1.5)
z_median_target = target_centers

# ▶ Build final dictionary with interpolated Schechter parameters
params = {}
for (z0, z1), m, lp1, a1, lp2, a2, zmed in zip(target_bins,
                                               logM_star_tgt,
                                               log_phi1_tgt,
                                               alpha1_tgt,
                                               log_phi2_tgt,
                                               alpha2_tgt,
                                               z_median_target):

    # ▶ Remove φ₁ / α₁ for high-z bins
    if zmed > 1.5:
        lp1_out = None
        a1_out  = None
    else:
        lp1_out = round(lp1, 3)
        a1_out  = round(a1, 3)

    # ▶ Store parameters rounded to 3 decimals
    params[(z0, z1)] = [
        float(round(m, 3)),         # log10(M*)
        float(lp1_out) if lp1_out is not None else None,   # log10(Φ₁)
        float(a1_out)  if a1_out  is not None else None,    # α₁
        float(round(lp2, 3)),       # log10(Φ₂)
        float(round(a2, 3)),        # α₂
    ]


# ▶ Print final interpolated parameters dictionary
pprint.pprint(params)


#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
#        Interpolation of Schechter parameters (double SMF)    #
#             (Use for plot mass functions QG + SFG)           #
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ▶ from Weaver+23 Total mass sample (QG + SFG) (Table C.1.)
# ▶ Source bins: (z_min, z_max, logM*, α₁, φ₁ [lin], α₂, φ₂ [lin])
source_bins = [
    (0.2, 0.5, 10.89, -1.42, 0.73e-3, -0.46, 1.09e-3),
    (0.5, 0.8, 10.96, -1.39, 0.66e-3, -0.61, 0.83e-3),
    (0.8, 1.1, 11.02, -1.32, 0.84e-3, -0.63, 0.66e-3),
    (1.1, 1.5, 11.00, -1.33, 0.72e-3, -0.51, 0.34e-3),
    (1.5, 2.0, 10.86, -1.48, 0.29e-3, -0.43, 0.64e-3),
    (2.0, 2.5, 10.78, -1.46, 0.27e-3,  0.07, 0.27e-3),
    (2.5, 3.0, 10.97, -1.46, 0.24e-3,  0.07, 0.27e-3),
]

# ▶ Target bins (to interpolate onto)
target_bins = [
    (0.3, 0.6), (0.6, 1.0), (1.0, 1.6),
    (1.6, 2.3), (2.3, 3.2)
]

# ▶ Compute centers and log10(1+z) for source and target bins
target_centers = np.array([(z0 + z1) / 2 for z0, z1 in target_bins])
log1pz_target  = np.log10(1 + target_centers)

src_centers    = np.array([(z0 + z1) / 2 for z0, z1, *_ in source_bins])
log1pz_source  = np.log10(1 + src_centers)

# ▶ Extract individual parameters from source bins
logM_star_src = np.array([b[2] for b in source_bins])
alpha1_src    = np.array([b[3] for b in source_bins])
phi1_src      = np.array([b[4] for b in source_bins])
alpha2_src    = np.array([b[5] for b in source_bins])
phi2_src      = np.array([b[6] for b in source_bins])

# ▶ Convert φ values to log10 and handle NaNs
log_phi1_src = np.log10(phi1_src)
log_phi2_src = np.where(np.isfinite(phi2_src),
                        np.log10(phi2_src),
                        np.nan)

# Safe interpolation ignoring NaNs
def interpolate_safe(x_src, y_src, x_tgt):
    """
    Linearly interpolate y_src(x_src) onto x_tgt, skipping NaNs.
    """
    valid = np.isfinite(y_src)
    f = interp1d(x_src[valid], y_src[valid], kind='linear', fill_value='extrapolate')
    return f(x_tgt)

# ▶ Interpolate each parameter to the target bins
logM_star_tgt = interpolate_safe(log1pz_source, logM_star_src, log1pz_target)
alpha1_tgt    = interpolate_safe(log1pz_source, alpha1_src,    log1pz_target)
log_phi1_tgt  = interpolate_safe(log1pz_source, log_phi1_src,  log1pz_target)
alpha2_tgt    = interpolate_safe(log1pz_source, alpha2_src,    log1pz_target)
log_phi2_tgt  = interpolate_safe(log1pz_source, log_phi2_src,  log1pz_target)

# Build dictionary with interpolated parameters
params_double = {}
for (z0, z1), m, lp1, a1, lp2, a2 in zip(target_bins,
                                         logM_star_tgt,
                                         log_phi1_tgt, alpha1_tgt,
                                         log_phi2_tgt, alpha2_tgt):
    # ▶ Round to 3 decimals, replace NaN with None
    params_double[(z0, z1)] = [
        float(round(m,   3)),
        float(round(lp1, 3)),
        float(round(a1,  3)),
        float(None if not np.isfinite(lp2) else round(lp2, 3)),
        float(None if not np.isfinite(a2)  else round(a2,  3)),
    ]

# ▶ Print resulting dictionary
pprint.pprint(params_double)


#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
#           Interpolation of single Schechter function parameters              #
#                          (For the local fit)                                 #
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ▶ from Mortlock+15 Low-z data (z < 3)
data_lowz = {
    "z_min": [0.3, 0.5, 1, 1.5, 2, 2.5],
    "z_max": [0.5, 1, 1.5, 2, 2.5, 3.0],
    "logM_star": [10.83, 10.77, 10.64, 11.01, 10.93, 11.08],
    "logM_star_err": [0.06, 0.03, 0.02, 0.06, 0.07, 0.11],
    "log_phi_star": [-3.31, -3.28, -3.14, -4.05, -3.93, -4.41],
    "log_phi_star_err": [0.05, 0.03, 0.02, 0.07, 0.10, 0.17],
    "alpha_smf": [-1.41, -1.45, -1.37, -1.74, -1.77, -1.92],
    "alpha_smf_err": [0.02, 0.01, 0.01, 0.02, 0.04, 0.05],
}

# ▶ High-z data from Weibel+2023 (z > 3)
data_highz = {
    "z": [4, 5, 6, 7, 8, 9],
    "logM_star": [11.01, 10.26, 10.01, 10.0, 10.0, 10.0],
    "logM_star_err": [0.14, 0.11, 0.28, None, None, None],
    "log_phi_star": [-4.52, -4.07, -4.26, -4.36, -4.86, -4.93],
    "log_phi_star_err": [0.135, 0.135, 0.36, 0.055, 0.20, 0.075],
    "alpha_smf": [-1.79, -1.86, -1.95, -1.93, -2.16, -2.0],
    "alpha_smf_err": [0.01, 0.03, 0.07, 0.04, 0.19, None],
}

# ▶ Target bins for interpolation
target_bins = [(3.2, 4.2), (4.2, 5.5), (5.5, 7.5), (7.5, 9.5)]
target_z_centers = np.array([(z0 + z1) / 2 for z0, z1 in target_bins])
target_log1pz = np.log10(1 + target_z_centers)

# ▶ Prepare redshift arrays
z_centers_lowz = np.array([(z0 + z1) / 2 for z0, z1 in zip(data_lowz["z_min"], data_lowz["z_max"])])
z_centers_highz = np.array(data_highz["z"])
z_all = np.concatenate([z_centers_lowz, z_centers_highz])
log1pz_all = np.log10(1 + z_all)

# ▶ Initialize final dictionary
schechter_params_all = {}

# ▶ Merge low-z and high-z parameter arrays
def interpolate_param(param_lowz, param_highz, key):
    y_low = np.array(param_lowz[key])
    y_high = np.array(param_highz[key])
    return np.concatenate([y_low, y_high])

def interpolate_param_err(param_lowz, param_highz, key):
    yerr_low = np.array(param_lowz[key])
    yerr_high = np.array([
        e if e is not None else np.nan for e in param_highz[key]
    ])
    return np.concatenate([yerr_low, yerr_high])

# ▶ Interpolate each Schechter parameter
for param in ["logM_star", "log_phi_star", "alpha_smf"]:
    y = interpolate_param(data_lowz, data_highz, param)
    y_err = interpolate_param_err(data_lowz, data_highz, f"{param}_err")

    # ▶ Interpolate values
    valid = ~np.isnan(y)
    f_val = interp1d(log1pz_all[valid], y[valid], kind='linear', fill_value='extrapolate')
    interp_vals = f_val(target_log1pz)

    # ▶ Interpolate uncertainties
    valid_err = ~np.isnan(y_err)
    f_err = interp1d(log1pz_all[valid_err], y_err[valid_err], kind='linear', fill_value='extrapolate')
    interp_errs = f_err(target_log1pz)

    # ▶ Assign to dictionary with rounding and float cast
    for i, (z0, z1) in enumerate(target_bins):
        if (z0, z1) not in schechter_params_all:
            schechter_params_all[(z0, z1)] = {}

        val = float(round(interp_vals[i], 3))
        err = float(round(interp_errs[i], 3))

        # ▶ Force logM_star = 10.0 for z > 6.5 (per Weibel convention)
        if param == "logM_star" and z0 >= 6.5:
            val = float(10.0)

        schechter_params_all[(z0, z1)][param] = val
        schechter_params_all[(z0, z1)][f"{param}_err"] = err

# ▶ Print result
pprint.pprint(schechter_params_all)


#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
#              Interpolation of Schechter Parameters               #
#            (To plot the comparision with Magnelli+20)            #
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# ▶ from Mortlock+15
# ▶ Source data for z < 3 (central values + errors)
data = {
    "z_min":            [0.3, 0.5, 1, 1.5, 2, 2.5],
    "z_max":            [0.5, 1, 1.5, 2, 2.5, 3.0],
    "logM_star":        [10.83, 10.77, 10.64, 11.01, 10.93, 11.08],
    "logM_star_err":    [0.06, 0.03, 0.02, 0.06, 0.07, 0.11],
    "log_phi_star":     [-3.31, -3.28, -3.14, -4.05, -3.93, -4.41],
    "log_phi_star_err": [0.05, 0.03, 0.02, 0.07, 0.10, 0.17],
    "alpha_smf":        [-1.41, -1.45, -1.37, -1.74, -1.77, -1.92],
    "alpha_smf_err":    [0.02, 0.01, 0.01, 0.02, 0.04, 0.05],
}

# ▶ Target redshift bins to interpolate over
target_bins = [(0.3, 0.6), (0.6, 1.0), (1.0, 1.6),
               (1.6, 2.3), (2.3, 3.2), (3.2, 4.2)]
target_z_centers = np.array([(z0 + z1) / 2 for z0, z1 in target_bins])
target_log1pz = np.log10(1 + target_z_centers)

# ▶ Compute midpoints and log(1+z) for source bins
z_centers = np.array([(z0 + z1) / 2 for z0, z1 in zip(data["z_min"], data["z_max"])])
log1pz_centers = np.log10(1 + z_centers)

# ▶ Interpolate each parameter and its uncertainty
interpolated = {}
for key in ["logM_star", "log_phi_star", "alpha_smf"]:
    y = np.array(data[key])
    y_err = np.array(data[f"{key}_err"])
    valid = ~np.isnan(y)

    # ▶ Interpolation of central values
    f_val = interp1d(log1pz_centers[valid], y[valid],
                     kind='linear', fill_value="extrapolate")
    interpolated[key] = f_val(target_log1pz)

    # ▶ Interpolation of errors
    f_err = interp1d(log1pz_centers[valid], y_err[valid],
                     kind='linear', fill_value="extrapolate")
    interpolated[f"{key}_err"] = f_err(target_log1pz)

# ▶ Build the final dictionary with interpolated values
schechter_params = {}
for i, (z0, z1) in enumerate(target_bins):
    schechter_params[(z0, z1)] = [
        (float(round(interpolated["logM_star"][i], 3)),
         float(round(interpolated["logM_star_err"][i], 3))),
        
        (float(round(interpolated["log_phi_star"][i], 3)),
         float(round(interpolated["log_phi_star_err"][i], 3))),
        
        (float(round(interpolated["alpha_smf"][i], 3)),
         float(round(interpolated["alpha_smf_err"][i], 3)))
    ]

# ▶ Display the result
pprint.pprint(schechter_params)