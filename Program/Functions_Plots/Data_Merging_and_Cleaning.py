   
        #╔════════════════════════════════════════════════════════════════════════════╗#
        #║                   IMPORTING PROJECT MODULES & LIBRARIES                    ║#
        #╚════════════════════════════════════════════════════════════════════════════╝#

import os                                                           # File system access
import warnings                                                     # Handle Python warnings

# ▶ Astropy
from astropy.io import fits                                         # Read/write FITS files
from astropy.table import Table, join, unique                       # Table manipulations (concat, join, unique…)
from astropy.utils.exceptions import AstropyWarning                 # Astropy-specific warnings
from astropy.utils.masked import Masked                             # Robust mask for NaN/masked

# ▶ Healpix
import healpy as hp                                                 # Healpix

# ▶ Matplotlib
import matplotlib as mpl                                            # Global Matplotlib settings
import matplotlib.pyplot as plt                                     # Main plotting interface

# ▶ Scientific
import numpy as np                                                  # Fast numerical computing (arrays, matrices…)

# ▶ Global config
warnings.simplefilter('ignore', AstropyWarning)                     # Ignore often-harmless Astropy warnings
mpl.rcParams['mathtext.fontset'] = 'stix'                           # Use STIX math symbols
mpl.rcParams['font.family'] = 'Times New Roman'                     # Set Times New Roman as default figure font



        # ──────────────────────────────────────────────────────────────────────────────────────# 
        #        Merging photometry, Bayesian inference and spectroscopic redshifts files       #
        # ──────────────────────────────────────────────────────────────────────────────────────#

def Merging_function(file_bayes,
                     file_phot,
                     file_spec,
                     output_path_catalogue = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Outputs/Catalog_MERGED_FINAL.fits",
                     Output_path_histogram = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Data_Merging_and_Cleaning_plots/Histogram_GOODS_Magnitude_F444W_BLUEvsRED.png",
                     Output_path_positions = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Data_Merging_and_Cleaning_plots/Positions_GOODS_BlueRed.png"):

    """
    Merge photometry, Bayesian parameters and spectroscopic redshifts into a
    single Astropy Table, apply science cuts, add manually a galaxie, create a few diagnostic plots,
    and write the final catalogue.

    Parameters
    ──────────
    file_bayes : path-like
        Bayesian masses (extension 1) (FITS file).
    file_phot : path-like
        Photometric catalogue (HDUs 2, 7 and 9) (FITS file).
    file_spec : path-like
        Spectroscopic catalogue (extension 1) (FITS file).

    Returns
    ───────
    Merged catalogue (FITS file).
    Histograms of magnitudes (blue vs red) (PNG file).
    A map of positions (blue & red) (PNG file).
    """

    # ▶ Read photometric catalogue blocks

    with fits.open(file_phot) as h:
        ext2, ext7, ext9 = h[2].data, h[7].data, h[9].data

    base = unique(Table({'id': ext7['ID']}), keys='id')
    
    # ▶ Read Bayes catalogue
    bayes = unique(Table(fits.getdata(file_bayes, 1)), keys='id')
    
    # ▶ Merge base ← bayes (left join so we keep all base ids)
    merged = join(base, bayes, keys='id', join_type='left')
    assert len(merged) == len(base), "‼ size changed after bayes merge"
    
    # ▶ Add photometric columns (each as a small table joined on 'id')
    phot_cols = {
        'RA'         : (ext2['ID'], ext2['RA']),
        'DEC'        : (ext2['ID'], ext2['DEC']),
        'Phot_z'     : (ext9['ID'], ext9['EAZY_z_a']),
        'NFILT'      : (ext9['ID'], ext9['EAZY_nfilt']),
        'F444W_KRON' : (ext7['ID'], ext7['F444W_KRON']),
        'F160W_KRON' : (ext7['ID'], ext7['F160W_KRON']),
        'FLAG_ST'    : (ext2['ID'], ext2['FLAG_ST']),
        'FLAG_BS'    : (ext2['ID'], ext2['FLAG_BS']),
        'FLAG_BN'    : (ext2['ID'], ext2['FLAG_BN']),
    }

    for name, (ids, vals) in phot_cols.items():
        tab = unique(Table({'id': ids, name: vals}), keys='id')
        before = len(merged)
        merged = join(merged, tab, keys='id', join_type='left')
        assert len(merged) == before, f"‼ duplicates created on join {name}"
    
    # ▶ Add spectroscopy (keep best per id using flag priority A<B<C)
    spec = Table(fits.getdata(file_spec, 1))
    spec = spec[np.isin(spec['z_Spec_flag'], ['A', 'B', 'C'])]

    # Prioritisation A < B < C, then lower Priority
    spec_df = (spec.to_pandas()
        .assign(fscore=lambda d: d['z_Spec_flag'].map({'A': 0, 'B': 1, 'C': 2}),
                pscore=lambda d: d['Priority'].fillna(99))
        .sort_values(['fscore', 'pscore'])
        .drop_duplicates('NIRCam_ID'))

    spec = Table.from_pandas(spec_df[['NIRCam_ID', 'z_Spec']])
    spec.rename_column('NIRCam_ID', 'id')
    merged = join(merged, spec, keys='id', join_type='left')
    print(f"[debug] After spec join: {len(merged)} rows")

    # ▶ Best redshift (spec if available else phot)

    # Robust mask for NaN/masked
    if isinstance(merged['z_Spec'], Masked) or hasattr(merged['z_Spec'], 'mask'):
        zspec_missing = merged['z_Spec'].mask
    else:
        zspec_missing = np.isnan(merged['z_Spec'])

    merged['source_z'] = np.where(zspec_missing, 'phot', 'spec')
    merged['z_best']   = np.where(zspec_missing, merged['Phot_z'], merged['z_Spec'])

    print(f"[check] Nb rows with valid z_Spec : {np.sum(~zspec_missing)}")
    print(f"[check] Nb rows using phot_z      : {np.sum(zspec_missing)}")
        
    # ▶ Science cuts
    science_mask = ((merged['FLAG_ST'] == 32768) &
                    (merged['NFILT'] >= 13) &
                    (merged['F444W_KRON'] >= 30) &
                    (merged['FLAG_BS'] == 0))
    merged = merged[science_mask]
    print(f"[step ] after science cuts   : {len(merged):>6}")
    
    # ▶ Manual Galaxy addition (id = 192025)
    merged.add_row({
        'id'        : 192025,
        'RA'        : 53.15725173,
        'DEC'       : -27.83350430,
        'Phot_z'    : 3.47,
        'NFILT'     : 18,
        'F444W_KRON': 38312.203,
        'FLAG_ST'   : 32768,
        'FLAG_BS'   : 0,
        'FLAG_BN'   : 0,
        'bayes.stellar.m_star'     : np.nan,
        'bayes.stellar.m_star_err' : np.nan,
        'z_Spec'    : np.nan,
        'z_best'    : 3.47,
        'source_z'  : 'phot',
    })
    print("[info ] galaxy 192025 added")
    
    # ▶ Select columns to keep in the final catalogue
    keep_cols = [
        'id', 'RA', 'DEC',
        'z_best', 'source_z', 'Phot_z', 'z_Spec',
        'NFILT', 'F444W_KRON', 'F160W_KRON', 'FLAG_ST', 'FLAG_BS', 'FLAG_BN',
        'bayes.stellar.m_star', 'bayes.stellar.m_star_err',
    ]
    merged_reduced = merged[keep_cols].copy()
    
    # ▶ Save catalogue
    os.makedirs(os.path.dirname(output_path_catalogue), exist_ok=True)
    merged_reduced.write(output_path_catalogue, overwrite=True)
    print(f"[done ] written: {output_path_catalogue}  ("\
          f"{len(merged_reduced)} rows, {len(keep_cols)} cols)")
    
    # ▶ Flux[nJy] to AB magnitude
    def flux_to_mag(flux_nJy):
        return -2.5 * np.log10(flux_nJy) + 31.4

    mag_lim = flux_to_mag(30)  # completeness line in AB magnitude
    
    # ▶ Define blue/red samples once
    mask_blue = (merged['NFILT'] >= 13) & (merged['NFILT'] <= 15)
    mask_red  = (merged['NFILT'] > 15)

    print(f"→ Total BLUE galaxies : {np.sum(mask_blue)}")
    print(f"→ Total RED  galaxies : {np.sum(mask_red)}")

    # ▶ HEALPix effective areas

    nside = 16384 * 4                              
    area_pix_deg2 = hp.nside2pixarea(nside, degrees=True)  # pixel area in deg²

    # ▶ HEALPix uses theta = colatitude (90°-DEC), phi = longitude (RA), both in radians

    # ▶ Blue sample
    theta_blue = np.radians(90.0 - merged['DEC'][mask_blue])
    phi_blue   = np.radians(merged['RA'][mask_blue])
   
    # ▶ Red sample
    theta_red  = np.radians(90.0 - merged['DEC'][mask_red])
    phi_red    = np.radians(merged['RA'][mask_red])

    # ▶ HEALPix pixels
    pix_blue = hp.ang2pix(nside, theta_blue, phi_blue)
    pix_red  = hp.ang2pix(nside, theta_red,  phi_red)

    area_blue_deg2 = np.unique(pix_blue).size * area_pix_deg2
    area_red_deg2  = np.unique(pix_red ).size * area_pix_deg2

    area_blue_arcmin2 = area_blue_deg2 * 3600
    area_red_arcmin2  = area_red_deg2  * 3600

    print(f"→ Blue area  : {area_blue_deg2:.3f} deg² and {area_blue_arcmin2:.3f} arcmin²")
    print(f"→ Red area   : {area_red_deg2:.3f} deg² and {area_red_arcmin2:.3f} arcmin²")

    # ▶ Magnitude histograms & surface densities
    mag_blue = flux_to_mag(merged['F444W_KRON'][mask_blue])
    mag_red  = flux_to_mag(merged['F444W_KRON'][mask_red])

    bins_mag      = np.linspace(18, 34, 100)
    counts_blue,_ = np.histogram(mag_blue, bins=bins_mag)
    counts_red,_  = np.histogram(mag_red,  bins=bins_mag)

    bin_centers = 0.5 * (bins_mag[:-1] + bins_mag[1:])
    bin_widths  = np.diff(bins_mag)

    density_blue = counts_blue / (area_blue_deg2 * bin_widths)
    density_red  = counts_red  / (area_red_deg2  * bin_widths)

    err_blue = np.sqrt(counts_blue) / (area_blue_deg2 * bin_widths)
    err_red  = np.sqrt(counts_red)  / (area_red_deg2  * bin_widths)

    # ▶ Plot histogram
    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor='white')
    ax.set_facecolor('white')

    ax.errorbar(bin_centers, density_blue, yerr=err_blue,
                ls='none', marker='none', ecolor='blue', alpha=0.3)
    ax.errorbar(bin_centers, density_red,  yerr=err_red,
                ls='none', marker='none', ecolor='red',  alpha=0.3)

    ax.step(bin_centers, density_blue, where='mid', color='blue', linewidth=2)
    ax.step(bin_centers, density_red,  where='mid', color='red',  linewidth=2)

    # Completeness line
    ax.axvline(x=mag_lim, color='gray', linestyle='--', linewidth=2)

    # Hatched region (AB > mag_lim)
    ax.axvspan(mag_lim, 35, facecolor='none', edgecolor='gray', hatch='////',
               alpha=0.25, zorder=0)

    # Annotations
    ax.text(19, 4e4, r'$\mathrm{N_{FLIT} > 15}$', color='red', fontsize=14)
    ax.text(22, 5e3, r'$\mathrm{13 \leq N_{FLIT} \leq 15}$', color='blue', fontsize=14)

    # Formatting
    ax.set_yscale('log')
    ax.set_xlim(18, 34)
    ax.set_xlabel(r'$\mathrm{Magnitude\ AB\ (F444W)}$', fontsize=17, color='black')
    ax.set_ylabel(r'$\mathrm{Surface\ density\ [gal\ deg^{-2}\ mag^{-1}]}$', fontsize=17, color='black')
    ax.tick_params(axis='both', colors='black', labelsize=14)
    ax.grid(True, which='both', linestyle=':', linewidth=0.5, alpha=0.4)

    for spine in ax.spines.values():
        spine.set_color('black')

    plt.tight_layout()
    plt.savefig(Output_path_histogram, dpi=300, bbox_inches='tight')
    plt.close()

    # ▶ Sky-position map
    fig_pos, ax_pos = plt.subplots(figsize=(6, 6), facecolor='white')
    ax_pos.set_facecolor('white')
    ax_pos.invert_xaxis()

    ax_pos.scatter(merged['RA'][mask_red],  merged['DEC'][mask_red],
                   s=12, color='red',  alpha=0.35, label=r'$N_{\mathrm{FILT}}>15$')
    ax_pos.scatter(merged['RA'][mask_blue], merged['DEC'][mask_blue],
                   s=12, color='blue', alpha=0.35, label=r'$13\leq N_{\mathrm{FILT}}\leq15$')

    ax_pos.set_xlabel(r'$\mathrm{RA\ [deg]}$',  fontsize=14, color='black')
    ax_pos.set_ylabel(r'$\mathrm{DEC\ [deg]}$', fontsize=14, color='black')
    ax_pos.tick_params(colors='black', labelsize=12)
    for spine in ax_pos.spines.values():
        spine.set_color('black')

    ax_pos.set_aspect('equal', adjustable='box')
    ax_pos.grid(True, ls=':', lw=0.4, alpha=0.4)
    ax_pos.legend(frameon=False, fontsize=12)

    plt.tight_layout()
    plt.savefig(Output_path_positions, dpi=300, bbox_inches='tight')
    plt.close()