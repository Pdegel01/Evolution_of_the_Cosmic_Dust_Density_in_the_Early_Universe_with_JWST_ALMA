  
        #╔════════════════════════════════════════════════════════════════════════════╗#
        #║                   IMPORTING PROJECT MODULES & LIBRARIES                    ║#
        #╚════════════════════════════════════════════════════════════════════════════╝#

import os                                                           # File system access
import csv                                                          # CSV export
import re                                                           # Regular expressions

# ▶ Astropy
from astropy.io import fits                                         # Read/write FITS files
from astropy.table import Table                                     # Table loading (FITS catalogs)
from astropy.wcs import WCS                                         # World Coordinate System handling
from astropy.coordinates import SkyCoord                            # Sky coordinate conversions
import astropy.units as u                                           # Physical units
from astropy.cosmology import FlatLambdaCDM                         # Planck 2018 cosmology model           

# Overwrite Planck18 with correct parameters (Planck 2018)
Planck18 = FlatLambdaCDM(
    H0=67.36,
    Om0=0.3153,
    Tcmb0=2.7255,
    name="Planck18"
)
# ▶ Photutils
from photutils.aperture import (
    CircularAperture, aperture_photometry                          # Aperture photometry (flux in a region)
)

 # ▶ Pandas
import pandas as pd                                                 # Tabular data manipulation (DataFrame)

# ▶ Matplotlib
import matplotlib.pyplot as plt                                     # Plotting
from matplotlib.patches import Circle, Polygon                      # Draw circles and polygons
import matplotlib.patheffects as pe                                 # Outline text for visibility
from matplotlib.colors import LogNorm, LinearSegmentedColormap      # Log scaling & custom colormaps
from matplotlib.gridspec import GridSpec                            # Custom subplot grids

# ▶ Scipy
from scipy.constants import c, h, k                                 # Physical constants

# ▶ Scientific
import numpy as np                                                  # Numerical computations
from scipy.interpolate import RegularGridInterpolator               # Interpolation on 2D grid
from matplotlib.path import Path                                    # Polygon inclusion tests



        #─────────────────────────────────#
        #         Comoving Volume         #
        #─────────────────────────────────#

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


        #───────────────────────────#
        #           M_dust          #
        #───────────────────────────#

def M_dust(flux_vobs_imagette, z, nu_obs, kappa_nu0, nu0, T_rest):
    
    """
    Estimate the mass of dust from the flux observed in a millimetric image
    taking into account the temperature of the dust, opacity, and cosmological
    background (CMB).

    Parameters
    ──────────
    flux_vobs_imagette : float
        Flux observed in a millimetric image.
    z : float
        Redshift of the source.
    nu_obs : float
        Observed frequency in Hz.
    kappa_nu0 : float
        Dust opacity at rest frequency in m²/kg⁻¹.
    nu0 : float
        Rest frequency in Hz.
    T_rest : float
        Rest temperature in Kelvin.
    
    Returns
    ───────
    Mass of dust in M_sun.
    """
    
    # ▶ Calculate the luminosity distance
    D_L = Planck18.luminosity_distance(z).to(u.m).value
    
    # ▶ Rest frequency
    nu_rest = nu_obs * (1 + z)
    
    # ▶ Beta parameter [from Magnelli et al. 2020]
    beta = 1.8       

    # ▶ Dust opacity at rest frequency
    kappa_nu = kappa_nu0 * (nu_rest / nu0)**beta
    
    # ▶ CMB temperature [from da Cunha et al. 2013]
    T_CMB = 2.73 * (1 + z)
    B_TCMB = (2 * h * nu_rest**3 / c**2) / (np.exp((h * nu_rest) / (k * T_CMB)) - 1)

    # ▶ Dust temperature [from da Cunha et al. 2013]
    T_dust = ((T_rest)**(4 + beta) + (2.73)**(4 + beta) * ((1 + z)**(4 + beta) - 1))**(1 / (4 + beta))
    B_Tdust = (2 * h * nu_rest**3 / c**2) / (np.exp((h * nu_rest) / (k * T_dust)) - 1)

    # ▶ CMB Correction
    correction = (B_Tdust - B_TCMB) / B_Tdust

    # ▶ Calculate B_nu at nu_obs (observed), in Jy/sr using Blackbody function
    T_obs = T_dust / (1 + z)
    B_nu = (2 * h * nu_obs**3 / c**2) / (np.exp((h * nu_obs) / (k * T_obs)) - 1) * 1e26

    # ▶ Flux correction
    flux_corr = flux_vobs_imagette / correction  # Jy/beam

    # ▶ Dust mass in M_sun [from Magnelli et al. 2020]
    dust_mass_msun = (5.03e-31 * flux_corr * D_L**2) / (kappa_nu * B_nu * (1 + z)**4) 

    return dust_mass_msun


        #─────────────────────────────────#
        #   Random Apertures Generation   #
        #─────────────────────────────────#

def generate_random_aperture_positions(shape, center, radius, n_apertures=200, min_distance=2.0):
    
    """
    Generate random aperture positions in an image.

    Parameters
    ──────────
    shape : tuple
        Shape of the image (height, width).
    center : tuple
        Center of the image (y, x).
    radius : float
        Radius of the apertures.
    n_apertures : int, optional
        Number of apertures to generate. Default is 200.
    min_distance : float, optional
        Minimum distance between apertures. Default is 2.0.
    
    Returns
    ───────
    List of (x, y) positions for the apertures.
    """

    positions = []
        
    for _ in range(n_apertures * 20):  # Increase the number of attempts to be sure
        x = np.random.randint(radius, shape[1] - radius)
        y = np.random.randint(radius, shape[0] - radius)
        dist = np.sqrt((x - center[0])**2 + (y - center[1])**2)
        if dist > radius * min_distance:
            positions.append((x, y))
            if len(positions) >= n_apertures:
                break
    return positions


        #─────────────────────────────────#
        #        Stamp Extractor          #
        #─────────────────────────────────#

def extract_stamp_safe(image, x_center, y_center, size, fill_value=np.nan):
    """
    Extract a square stamp centered on given pixel coordinates (x, y),
    safely handling edge cases by padding with a fill value if necessary.

    Parameters
    ──────────
    image : 2D ndarray
        Input image from which to extract the stamp.
    x_center : int
        X-coordinate (column) of the stamp center.
    y_center : int
        Y-coordinate (row) of the stamp center.
    size : int
        Size of the square stamp (in pixels).
    fill_value : float, optional
        Value used to pad areas outside the image boundary. Default is NaN.

    Returns
    ───────
    stamp : 2D ndarray
        Extracted stamp of shape (size, size), padded if needed.
    """

    # ▶ Compute half-size of the stamp
    half = size // 2

    # ▶ Initialize an empty stamp filled with the fill_value
    stamp = np.full((size, size), fill_value, dtype=image.dtype)

    # ▶ Define source coordinates in the original image
    y1_src = max(0, y_center - half)
    y2_src = min(image.shape[0], y_center + half + 1)
    x1_src = max(0, x_center - half)
    x2_src = min(image.shape[1], x_center + half + 1)

    # ▶ Compute corresponding destination coordinates in the stamp
    y1_dst = y1_src - (y_center - half)
    y2_dst = y1_dst + (y2_src - y1_src)
    x1_dst = x1_src - (x_center - half)
    x2_dst = x1_dst + (x2_src - x1_src)

    # ▶ Fill the valid region of the stamp with data from the image
    stamp[y1_dst:y2_dst, x1_dst:x2_dst] = np.nan_to_num(image[y1_src:y2_src, x1_src:x2_src], nan=fill_value)

    return stamp


        #─────────────────────────────────#
        #       Cumulative Stacking       #
        #─────────────────────────────────#

def stacking_cumulative_Aspecs_Goods_alma(map_aspecs, residual_aspecs, catalog_aspecs,psf_aspecs,
                                          map_goods, residual_goods, catalog_goods,psf_goods,
                                          output_path_aspecs_map = f'/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Stacking_plots/Aspecs_Cumulative_Stacking.png',
                                          output_path_goods_map = f'/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/Stacking_plots/Goods_Cumulative_Stacking.png'):
 
    """
    Perform cumulative stacking of millimeter maps for the ASPECS and GOODS surveys,
    in stellar mass and redshift bins.

    This stacking procedure estimates the comoving dust mass density (ρ_dust) in the universe 
    at different epochs, by combining the fluxes of individually undetected galaxies.

    Parameters
    ──────────
    map_aspecs : str
        Path to the millimeter ASPECS science map (FITS file).
    residual_aspecs : str
        Path to the ASPECS residual map after source subtraction (FITS file).
    catalog_aspecs : str
        Path to the ASPECS catalog containing galaxy positions, redshifts, and stellar masses (FITS file).
    psf_aspecs : str
        Path to the ASPECS point spread function (PSF) map (FITS file).

    map_goods : str
        Path to the millimeter GOODS-ALMA science map (FITS file).
    residual_goods : str
        Path to the maps_goods (residual map is not used) (FITS file).
    catalog_goods : str
        Path to the GOODS-ALMA galaxy catalog containing galaxy positions, redshifts, and stellar masses (FITS file).
    psf_goods : str
        Path to the GOODS-ALMA PSF map (FITS file).

    Returns
    ───────
    None
        - Saves the stacked density maps as PNG files for each Survey.
        - Merges all results into a single CSV file: `Data_Stacking_final.csv`.
    """

    # ▶ Set random seed for reproducibility (e.g., aperture positions)
    np.random.seed(42)

    # ▶ Survey configurations (ASPECS and GOODS)
    survey_configs = [
        {
            'name': 'ASPECS',
            'map': map_aspecs,
            'residual': residual_aspecs,
            'catalog': catalog_aspecs,
            'nu_obs': 242e9,          # ▶ Observed frequency in Hz
            'output_prefix': 'Aspecs',
            'psf': psf_aspecs,
            'kappa_nu0': 0.047,       # ▶ Dust opacity at reference frequency (m²/kg)
            'nu0': 352.6e9,           # ▶ Reference frequency in Hz
            'size_psf': 1.2,          # ▶ Aperture radius = FWHM × size_psf
            'T_rest': 25.0            # ▶ Dust temperature at rest (K)
        },
        {
            'name': 'GOODS',
            'map': map_goods,
            'residual': residual_goods,
            'catalog': catalog_goods,
            'nu_obs': 272.55e9,
            'output_prefix': 'Goods',
            'psf': psf_goods,
            'kappa_nu0': 0.047,
            'nu0': 352.6e9,
            'size_psf': 1.2,
            'T_rest': 25.0
        },
    ]

    
    # ▶ Completeness limits in log(M⋆) for each redshift bin
    completeness_limits = {
        (0.3, 0.6): 7.51, (0.6, 1.0): 7.76, (1.0, 1.6): 7.88,
        (1.6, 2.3): 8.04, (2.3, 3.2): 8.16, (3.2, 4.2): 8.27,
        (4.2, 5.5): 8.44, (5.5, 7.5): 8.55, (7.5, 9.5): 8.66
    }

    # ▶ Redshift bins used for stacking
    redshift_bins = list(completeness_limits.keys())

    # ▶ Main loop over surveys
    for config in survey_configs:

        # ▶ Read map data and extract WCS
        map_data = fits.open(config['map'])[0].data.squeeze()
        header = fits.getheader(config['map'])
        wcs = WCS(header).celestial

        # ▶ Pixel scale in deg/pixel
        pixel_scale = abs(header['CDELT1'])
        print(f"{config['name']} — pixel_scale = {pixel_scale:.5e} deg/pix")

        # ▶ Load residual map and photometric catalog
        residual_data = fits.getdata(config['residual']).squeeze()
        catalog = Table.read(config['catalog'])

        # ▶ Beam FWHM in degrees
        bmaj, bmin = header['BMAJ'], header['BMIN']

        # ▶ Beam FWHM in arcseconds
        fwhm_arcsec = 3600.0 * np.sqrt(bmaj * bmin)

        # ▶ Aperture radius in arcseconds (scaled from FWHM)
        radius_arcsec = config['size_psf'] * fwhm_arcsec

        # ▶ Aperture radius in pixels
        radius_px = radius_arcsec / (pixel_scale * 3600.0)
        print(f"{config['name']} — radius_px = {radius_px:.2f} px")

        # ▶ Aperture radius in degrees
        radius_deg = radius_arcsec / 3600.0
        print(f"{config['name']} — radius = {radius_deg:.5f} deg")

        # ▶ Use ASPECS pixel scale as reference for stamp size
        ref_header = fits.getheader(map_aspecs)
        ref_pixel_scale = abs(ref_header['CDELT1'])

        # ▶ Physical stamp size in arcsec
        ref_stamp_size_arcsec = 16.0

        # ▶ Convert to degrees
        ref_stamp_size_deg = ref_stamp_size_arcsec / 3600.0

        # ▶ Stamp size in pixels (rounded)
        ref_stamp_size_px = int(np.round(ref_stamp_size_deg / ref_pixel_scale))

        # ▶ Enforce odd stamp size for centering
        if ref_stamp_size_px % 2 == 0:
            ref_stamp_size_px += 1

        # ▶ Final stamp size and center index
        stamp_size_px = ref_stamp_size_px
        half_size = stamp_size_px // 2

        # ▶ Create circular aperture mask
        y_grid, x_grid = np.ogrid[:stamp_size_px, :stamp_size_px]
        circle_mask = ((x_grid - half_size)**2 + (y_grid - half_size)**2) <= radius_px**2

        # ▶ Load PSF map
        psf_data = fits.getdata(config['psf']).squeeze()

        # ▶ Find peak of PSF to center the aperture
        peak_y, peak_x = np.unravel_index(np.argmax(psf_data), psf_data.shape)
        psf_center = (peak_x, peak_y)

        # ▶ Perform aperture photometry on the PSF
        psf_aperture = CircularAperture(psf_center, r=radius_px)
        psf_phot_table = aperture_photometry(psf_data, psf_aperture)
        psf_sum = psf_phot_table['aperture_sum'][0]

        # ▶ Aperture diameter in arcseconds
        print(f"{config['name']} — aperture diameter = {2 * radius_arcsec:.2f} arcsec")

        # ▶ Effective survey area (excluding masked regions)
        if config['name'] == 'GOODS':
            total_area_arcsec2 = 156405 - 43313.2
        else:
            total_area_arcsec2 = 8350

        # ▶ Convert area from arcsec² → deg² → sr
        survey_area_deg2 = total_area_arcsec2 / (3600.0**2)
        survey_area_arcmin2 = survey_area_deg2 * 3600.0
        survey_area_sr = survey_area_deg2 * (np.pi / 180.0)**2

        print(f"{config['name']} — usable area : {survey_area_arcmin2:.2f} arcmin² ({survey_area_deg2:.6f} deg²)")

        # ▶ Initialize result containers
        results_data = []
        normalized_stacks_dict = {}

        # ▶ Define stellar mass bins (only cumulative case is used)
        mass_bins = [7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5]
        if config['name'] == 'GOODS':
            mass_bins += [11, 11.5]

        # ▶ Loop over redshift and mass bins
        for (z_min, z_max) in redshift_bins:
            for mass_min in mass_bins:

                # ▶ Initialize temporary storage
                dust_density_values = []
                stamps_residual_display = []
                stamps = []
                flux_aperture_sums = []
                stamps_rho_dust = []
                count_galaxies = 0

                # ▶ Compute comoving volume of the bin
                comoving_volume = compute_comoving_volume(z_min, z_max, survey_area_sr)

                # ▶ Loop over all sources
                for source in catalog:
                    z = source['z_best']
                    mstar = source['bayes.stellar.m_star_best']

                    # ▶ Select sources within the redshift and mass bin
                    if not (z_min <= z < z_max):
                        continue
                    if mstar <= 10**mass_min:
                        continue

                    # ▶ Convert RA/DEC to pixel coordinates
                    pos = SkyCoord(source['RA'], source['DEC'], unit='deg')
                    x_pix, y_pix = map(int, np.round(wcs.world_to_pixel_values(pos.ra, pos.dec)))

                    # ▶ Extract stamps from map and residuals
                    stamp = extract_stamp_safe(map_data, x_pix, y_pix, stamp_size_px, fill_value=0.0)
                    residual_stamp = extract_stamp_safe(residual_data, x_pix, y_pix, stamp_size_px, fill_value=0.0)

                    # ▶ Aperture photometry at the center
                    center_aperture = CircularAperture((half_size, half_size), r=radius_px)
                    phot_table = aperture_photometry(stamp, center_aperture)
                    flux_aperture_sum = phot_table['aperture_sum'][0]

                    # ▶ Compute dust mass and convert stamp to density
                    flux_mean_jybeam = flux_aperture_sum / psf_sum
                    mdust = M_dust(flux_mean_jybeam, z, config['nu_obs'], config['kappa_nu0'], config['nu0'], config['T_rest'])
                    rho_dust = mdust / comoving_volume
                    stamp_rho = stamp * (rho_dust / flux_aperture_sum)

                    # ▶ Append values to lists
                    stamps.append(stamp)
                    flux_aperture_sums.append(flux_aperture_sum)
                    stamps_rho_dust.append(stamp_rho)
                    stamps_residual_display.append(residual_stamp)
                    dust_density_values.append(rho_dust)
                    count_galaxies += 1

                if count_galaxies == 0:
                    continue

                # ▶ Convert residuals to comoving density units
                stamps_rho_dust_residual = [
                    res * (rho / flux)
                    for res, rho, flux in zip(stamps_residual_display, dust_density_values, flux_aperture_sums)
                ]

                # ▶ Stack density stamps
                stack_rho_dust = np.sum(stamps_rho_dust, axis=0)
                stack_residual = np.sum(stamps_rho_dust_residual, axis=0)
                center = stamp_size_px // 2

                # ▶ Replace outer ring of the stack with residual background
                normalized_stack_display = stack_rho_dust.copy()
                normalized_stack_display[~circle_mask] = stack_residual[~circle_mask]

                # ▶ Estimate background noise from random apertures
                random_positions = generate_random_aperture_positions(
                    normalized_stack_display.shape, (center, center), radius_px,
                    n_apertures=200, min_distance=2
                )
                apertures_random = CircularAperture(random_positions, r=radius_px)
                random_phot = aperture_photometry(normalized_stack_display, apertures_random)
                sigma_aperture_stack = np.std(random_phot['aperture_sum'].data)

                # ▶ Central photometry on corrected stack
                aperture_central = CircularAperture((center, center), r=radius_px)
                phot_stack = aperture_photometry(normalized_stack_display, aperture_central)
                mean_rho_dust = phot_stack['aperture_sum'][0]

                # ▶ Error estimates
                sigma_poisson_rho = np.abs(mean_rho_dust / np.sqrt(count_galaxies))
                sigma_rho_dust = np.sqrt(sigma_aperture_stack**2 + sigma_poisson_rho**2)
                aperture_snr = mean_rho_dust / sigma_aperture_stack

                # ▶ Save results
                key = ('cumulative', z_min, z_max, mass_min, None)
                normalized_stacks_dict[key] = normalized_stack_display
                results_data.append({
                    'Survey': config['name'],
                    'Stacking_Type': 'cumulative',
                    'Z_Min': z_min,
                    'Z_Max': z_max,
                    'Mass_Min': mass_min,
                    'Mass_Max': None,
                    'N_Galaxies': count_galaxies,
                    'Dust_Mass_Density': mean_rho_dust,
                    'Stack_Uncertainty': sigma_aperture_stack,
                    'Dust_Density_Uncertainty': sigma_rho_dust,
                    'Poisson_Uncertainty': sigma_poisson_rho,
                    'Aperture_SNR': aperture_snr,
                    'Flux_Aperture_Sum': np.sum(flux_aperture_sums)
                })

            # ▶ Define grid dimensions and create subplot figure
            n_rows = len(redshift_bins)
            n_cols = len(mass_bins)
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 25.2), gridspec_kw={'wspace': 0, 'hspace': 0})
            plt.subplots_adjust(left=0.15, right=0.85, bottom=0.15, top=0.85, wspace=0, hspace=0)

            # ▶ Set white background for the figure and all subplots
            fig.patch.set_facecolor('white')
            for ax_row in axes:
                for ax in ax_row:
                    if isinstance(ax, plt.Axes):
                        ax.set_facecolor('white')

            # ▶ Remove irrelevant subplots for ASPECS
            if config['name'] == 'ASPECS':
                indices_to_disable = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0),
                                     (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (8, 1),
                                     (5, 2), (6, 2), (7, 2), (8, 2),
                                     (0, 7), (5, 6), (5, 7), (6, 5), (6, 6), (6, 7), (7, 6), (7, 7), (8, 4), (8, 5), (8, 6), (8, 7),(0, 1),(3, 2),(4, 2),(7, 3), (8, 3)
                                     ]
                for i, j in indices_to_disable:
                    axes[i, j].remove()

            # ▶ Remove irrelevant subplots for GOODS
            if config['name'] == 'GOODS':
                indices_to_disable = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0),
                                      (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (8, 1),
                                      (5, 2), (6, 2), (7, 2), (8, 2), 
                                      (0, 9), (1, 9), (4, 9), (7, 9), (8, 9),
                                      (7, 8), (8, 8), (8, 7), (8, 6), (8, 5), (7, 7), (6, 8), (6, 9),(0, 1),(3, 2),(4, 2),(7, 3), (8, 3)
                                     ] #(6, 8), (6, 9), (7, 7)
                for i, j in indices_to_disable:
                    axes[i, j].remove()

            # ▶ Plot each individual stack into its corresponding subplot
            for entry in results_data:

                # ▶ Get redshift bin index safely
                try:
                    z_idx = redshift_bins.index((entry['Z_Min'], entry['Z_Max']))
                except ValueError:
                    continue

                # ▶ Get mass bin index with rounding
                m_key = round(entry['Mass_Min'], 1)
                if m_key not in mass_bins:
                    continue
                m_idx = mass_bins.index(m_key)

                # ▶ Retrieve the normalized stack
                key = ('cumulative', entry['Z_Min'], entry['Z_Max'], entry['Mass_Min'], entry['Mass_Max'])
                normalized_stack = normalized_stacks_dict.get(key, np.zeros((stamp_size_px, stamp_size_px)))

                # ▶ Assign subplot
                ax = axes[z_idx, m_idx]

                # ▶ Define custom colormap for visualization
                custom_colors = [
                    (0.0, '#000040'),  # dark blue
                    (0.3, '#0050A0'),  # medium blue
                    (0.6, '#00C060'),  # light green
                    (1.0, '#FFFF00'),  # pure yellow
                ]
                custom_cmap = LinearSegmentedColormap.from_list("blue_green_yellow", custom_colors, N=256)

                # ▶ Display stack in the subplot
                ax.imshow(normalized_stack, cmap='viridis', aspect='auto', interpolation='none')

                # ▶ Add galaxy count annotation
                legend_text = r'$\mathbf{N} = \mathbf{' + f'{entry["N_Galaxies"]}' + r'}$'
                ax.text(0.95, 0.05, legend_text, ha='right', va='bottom', color='white', fontsize=15,
                        bbox=dict(facecolor='white', edgecolor='white', alpha=0.2, boxstyle='square,pad=0.3'),
                        transform=ax.transAxes)

                # ▶ Remove axis frame and ticks
                ax.set_frame_on(False)
                ax.set_xticks([])
                ax.set_yticks([])

                # ▶ Label sizes for axes
                xlabel_fontsize = 17
                ylabel_fontsize = 17

                # ▶ Add redshift label (y-axis) for specific positions
                if ((config['name'] == 'ASPECS' and (m_idx, z_idx) in [(3, 8), (1, 0), (2, 1), (2, 2), (2, 3), (2, 4), (3, 5), (3, 6), (3, 7),(4, 7),(3, 3), (3, 4),(2,0)]) or 
                    (config['name'] == 'GOODS' and (m_idx, z_idx) in [(1, 0), (2, 1), (2, 2), (2, 3), (2, 4), (3, 5), (3, 6), (3, 7), (3, 8), (2, 0), (3, 3), (3, 4), (4, 7), (4, 8)])):
                    ax.text(-0.0001, 0.5, fr'$\mathbf{{{entry["Z_Min"]}}}<z<\mathbf{{{entry["Z_Max"]}}}$',
                            ha='center', va='center', rotation=90, color='black', fontsize=ylabel_fontsize,
                            transform=ax.transAxes,
                            bbox=dict(facecolor='white', edgecolor='black', alpha=1, boxstyle='square,pad=0.3'))


                # ▶ Add stellar mass threshold label (x-axis) for top row
                if (z_idx == 0 or 
                    (config['name'] == 'ASPECS' and z_idx == 1 and m_idx in [7]) or 
                    (config['name'] == 'GOODS' and z_idx == 2 and m_idx == 9)):
                    formatted_mass_min = f"{entry['Mass_Min']:.1f}".rstrip('0').rstrip('.')
                    label = fr'$\boldsymbol{{M_\boldsymbol{{*}}}} \mathbf{{>}} \mathbf{{10^{{{formatted_mass_min}}}}}$'
                    ax.set_xlabel(label, color='black', fontsize=xlabel_fontsize,
                                bbox=dict(facecolor='white', edgecolor='black', alpha=1, boxstyle='square,pad=0.3'))
                    ax.xaxis.set_label_position('top')
                    ax.xaxis.set_label_coords(0.5, 0.97)

            # ▶ Add horizontal colorbar depending on survey
            if config['name'] == 'GOODS':
                cax = fig.add_axes([0.67, 0.19, 0.15, 0.02])
            else:
                cax = fig.add_axes([0.67, 0.19, 0.15, 0.02])

            # ▶ Format tick labels in scientific notation
            def clean_sci_notation(val):
                s = f"{int(val):.0e}" if abs(val) >= 1e2 else str(int(val))
                return re.sub(r'e\+?0*', 'e', s)

            # ▶ Compute symmetric colorbar limits from full stack distribution
            all_values = np.concatenate([
                stack.flatten() for stack in normalized_stacks_dict.values() if stack is not None
            ])
            abs_max = np.percentile(np.abs(all_values), 99)
            abs_max_rounded = int(np.ceil(abs_max / 100.0)) * 100

            # ▶ Define tick values and labels for colorbar
            tick_vals = [-abs_max_rounded, 0, abs_max_rounded]
            tick_labels = [clean_sci_notation(v) for v in tick_vals]

            # ▶ Create scalar mappable and colorbar
            sm = plt.cm.ScalarMappable(cmap=custom_cmap)
            sm.set_array([])
            sm.set_clim(-abs_max_rounded, abs_max_rounded)

            cbar = fig.colorbar(sm, cax=cax, orientation='horizontal')
            cbar.set_ticks(tick_vals)
            cbar.set_ticklabels(tick_labels)
            cbar.ax.tick_params(labelsize=24, colors='black')
            cbar.set_label(r'$\rho_{\mathrm{dust}}$ [M$_\odot$ Mpc$^{-3}$ beam$^{-1}$]', fontsize=28, color='black')

            # ▶ Define output path based on survey name
            if config['name'] == 'ASPECS':
                output_path = output_path_aspecs_map
            elif config['name'] == 'GOODS':
                output_path = output_path_goods_map

            # ▶ Define CSV paths
            csv_path_aspecs = '/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Outputs/Aspecs_Stacking_Results.csv'
            csv_path_goods  = '/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Outputs/Goods_Stacking_Results.csv'

            df_results = pd.DataFrame(results_data)

            if config['name'] == 'ASPECS':
                df_results.to_csv(csv_path_aspecs, index=False)
            elif config['name'] == 'GOODS':
                df_results.to_csv(csv_path_goods, index=False)

        # ▶ Save final stacked map figure
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Cumulative Stacking map saved to {output_path}")

    #────────────────────────────────────────────────────#
    #   Merge final CSVs from both surveys into one file  #
    #────────────────────────────────────────────────────#

    # ▶ Load individual CSVs
    df_aspecs = pd.read_csv(csv_path_aspecs)
    df_goods  = pd.read_csv(csv_path_goods)

    # ▶ Concatenate into single DataFrame
    final_df = pd.concat([df_aspecs, df_goods], ignore_index=True)

    # ▶ Save the merged CSV
    output_path_final = '/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Outputs/Data_Stacking_final.csv'
    final_df.to_csv(output_path_final, index=False)
    print(f"Merged stacking results saved to: {output_path_final}")
