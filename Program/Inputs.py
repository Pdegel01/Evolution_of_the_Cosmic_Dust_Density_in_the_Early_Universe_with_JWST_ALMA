
        #╔════════════════════════════════════════════════════════════════════════════╗#
        #║                   IMPORTING PROJECT MODULES & LIBRARIES                    ║#
        #╚════════════════════════════════════════════════════════════════════════════╝#

# ▶ Built-in Python
import warnings                                 # Manage Python warning messages

# ▶ Astropy
from astropy.utils.exceptions import AstropyWarning   # Handle Astropy-specific warnings

# ▶ Matplotlib
import matplotlib as mpl                        # Control global Matplotlib settings

# ▶ Numpy
import numpy as np                              # Core numerical library (arrays, math ops, etc.)

# ▶ Global configurations
warnings.simplefilter('ignore', AstropyWarning)        # Suppress non-critical Astropy warnings
mpl.rcParams['mathtext.fontset'] = 'stix'              # Use STIX font for math rendering
mpl.rcParams['font.family'] = 'Times New Roman'        # Set main font for plots

import sys
sys.path.append(r"C:\Users\pd282617\Desktop\Observational_Analysis")   # Add custom module path


        #╔════════════════════════════════════════════════════════════════════════════╗#
        #║                              IMPORTING DATA                                ║#
        #╚════════════════════════════════════════════════════════════════════════════╝#

# ▶ Photometric & spectroscopic catalogues
file1 = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Inputs/results_0_z_2.fits"
file2 = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Inputs/results_2_z_22.fits"
file3 = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Inputs/1_2MERGED.fits"
file4 = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Inputs/hlsp_jades_jwst_nircam_goods-s-deep_photometry_v2.0_catalog.fits"
file_spec = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Inputs/hlsp_jades_jwst_nirspec_goods-s_prism-line-fluxes_v1.1_catalog.fits"

# ▶ Galaxy catalogues (filtered/unfiltered)
file8 = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Outputs/Catalog_MERGED_FINAL.fits"
file8_corrected = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Outputs/Catalog_MERGED_FINAL_corrected.fits"
file9 = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Outputs/Catalog_MERGED_FILTRE_FINAL_ASPECS_0.75.fits"
file10 = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Outputs/Catalog_MERGED_FILTRE_FINAL_GOODS_0.60.fits"

# ▶ ASPECS maps and PSFs
map_aspecs = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Inputs/UDF_mosaic_1mm.mfs.image.pbcor.clean.fits"
flux_path_aspecs = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Inputs/UDF_mosaic_1mm.mfs.pb.fits"
map_residual_aspecs = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Inputs/ALMA_ASPECS_cont_residual.fits"
psf_aspecs = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Inputs/UDF_mosaic_1mm.mfs.psf.fits"

# ▶ GOODS-S ALMA maps and PSFs
map_goods_alma = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Inputs/GS_Cycle5_2019.image.pbcor.fits"
flux_path_goods_alma = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Inputs/GS_Cycle5_2019.flux.fits"
psf_goods_alma = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Inputs/GS.natural.dirty.Cycle5.ALL.Cont.psf.fits"

# ▶ Output stacking results
Aspecs_Stacking_results = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Outputs/Aspecs_Stacking_Results.csv"
Goods_Stacking_results  = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Outputs/Goods_Stacking_Results.csv"
NIKA2_Stacking_results  = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Outputs/Nika2_Stacking_Results.csv"
Data_Stacking_final     = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Outputs/Data_Stacking_final.csv"
Data_Stacking_final_OD  = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Outputs/Data_Stacking_final_OD.csv"

# ▶ Simulation models (dust mass density vs redshift)
simu1 = np.loadtxt("/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/models_rho_z/model_rho_aoyama2018.txt")
simu2 = np.loadtxt("/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/models_rho_z/model_rho_gioannini2017.txt")

# ▶ Load Li+2019 manually (due to custom formatting)
simu3_list = []
simu3b_list = []
with open("/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/models_rho_z/model_rho_li2019.txt", 'r') as f:
    for line in f:
        if line.strip().startswith("#") or not line.strip():
            continue  # Skip empty lines or comments
        parts = line.strip().split()
        if len(parts) >= 3:
            simu3_list.append([float(parts[0]), float(parts[1]), float(parts[2])])
        if len(parts) >= 6:
            simu3b_list.append([float(parts[3]), float(parts[4]), float(parts[5])])

# ▶ Convert lists to numpy arrays
simu3  = np.array(simu3_list)   # Main model
simu3b = np.array(simu3b_list)  # Secondary version
simu4  = np.loadtxt("/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/models_rho_z/model_rho_parente2023.txt")
simu5  = np.loadtxt("/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/models_rho_z/model_rho_popping2017.txt")
simu6  = np.loadtxt("/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/models_rho_z/model_rho_yates2024.txt")

        #╔════════════════════════════════════════════════════════════════════════════╗#
        #║                           EXECUTION SELECTION                              ║#
        #╚════════════════════════════════════════════════════════════════════════════╝#


# ▶ Toggle execution of individual modules by setting flags to "yes" or "no"

# > Merging catalogues
Add_Columns_to_Merge_File = "yes"

# > Catalog plots
Redshift_Distribution      = "no"
Mass_vs_Redshift           = "no"
Luminosity_vs_Redshift     = "no"

# > Mass-luminosity relation
Mass_Luminosity = "no"

# > Stellar mass estimation (Inference with mass-luminosity relations)
Mass_Estimation = "no"

# > Primary beam filtering
PB_Filtering = "no"

# > Galaxy stellar mass function from ASPECS & GOODS
mass_function = "no"

# > Export REG & CSV catalog files
save_reg_csv = "no"

# > Millimeter stacking on ASPECS / GOODS
stacking = "no"

# > ρ_dust as a function of stellar mass
Comoving_dust_mass_density_vs_mass = "no"

# > ρ_dust as a function of redshift
rho_dust_vs_redshift = "no"

# > Compare results with simulations
simulations_comparisons = "no"
