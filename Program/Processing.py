
###!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!      

                # LAUNCH THIS FILE AFTER SELECTION ON INPUTS.PY FILE

###!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!                      



     #╔════════════════════════════════════════════════════════════════════════════╗#
     #║                   IMPORTING PROJECT MODULES & LIBRARIES                    ║#
     #╚════════════════════════════════════════════════════════════════════════════╝#

import astropy.io.fits as fits

import sys
sys.path.append(r"C:\Users\pd282617\Desktop\STAGE\Observational_Analysis\Program\Functions_Plots")

from Inputs import (
    file3, file4, file8, file9, file10,
    map_aspecs, map_residual_aspecs,flux_path_aspecs, flux_path_goods_alma,
    map_goods_alma, Redshift_Distribution, 
    Mass_vs_Redshift, Mass_Luminosity, 
    Add_Columns_to_Merge_File, PB_Filtering, save_reg_csv,
    stacking, Comoving_dust_mass_density_vs_mass,
    Data_Stacking_final, psf_aspecs, psf_goods_alma,
    Mass_Estimation,
    file8_corrected, mass_function,
    rho_dust_vs_redshift,
    file_spec, Data_Stacking_final_OD,
    simulations_comparisons, simu1, simu2, simu3, simu3b, simu4, simu5, simu6
)
from Functions_Plots.Data_Merging_and_Cleaning import Merging_function

from Functions_Plots.Catalog_Visualization import (
    plot_redshift_distribution,
    plot_mass_vs_redshift_scatter_style,
    plot_mass_vs_redshift_hexbin_style,
    Masses_functions
)

from Functions_Plots.Mass_Luminosity_Relation import plot_mass_luminosity

from Functions_Plots.Masses_Inference import Mstar_estimation_from_mass_luminosity_relations

from Functions_Plots.PB_Filtering_and_Protocluster import (
    pb_filtering,
    export_goods_coordinates_and_stats
)

from Functions_Plots.Stacking import stacking_cumulative_Aspecs_Goods_alma

from Functions_Plots.Cumulative_rho import comoving_dust_mass_density_vs_mass_cumulative

from Functions_Plots.Dust_Evolution import (
    plot_rho_dust_vs_redshift,
    Simulations_comparisons
)

     #╔════════════════════════════════════════════════════════════════════════════╗#
     #║                             PROGRAM EXECUTION                              ║#
     #╚════════════════════════════════════════════════════════════════════════════╝#

# ▶ Data Loading
hdul = fits.open(file8_corrected)     # ▶ To estimate the mass of missing galaxies take file8 else take file8_corrected

data = hdul[1].data
stellar_mass = data['bayes.stellar.m_star_best']     # ▶ To estimate the mass of missing galaxies take 'bayes.stellar.m_star' else take 'bayes.stellar.m_star_best'
stellar_mass_initial = data['bayes.stellar.m_star']                           
Right_Ascension = data['RA']
Declination = data['DEC']
photometric_redshift = data['Phot_z']
redshift_best = data['z_best']
F444W_KRON = data['F444W_KRON']
F160W_KRON = data['F160W_KRON']
ID = data['id']
Nflit = data['NFILT']
spectroscopic_redshift = data['z_Spec']
hdul.close()


     #╔════════════════════════════════════════════════════════════════════════════╗#
     #║                             FUNCTIONS EXECUTION                            ║#
     #╚════════════════════════════════════════════════════════════════════════════╝#


# ▶ Main Merging function
if Add_Columns_to_Merge_File == "yes":
    Merging_function(file3, file4, file_spec)  
else:
    pass

# ▶ Redshift distribution
if Redshift_Distribution == "yes":
     plot_redshift_distribution(file9, file10)  
else:
    pass

# ▶ Mass vs Redshift scatter & hexbin plot
if Mass_vs_Redshift == "yes":   
     plot_mass_vs_redshift_scatter_style(redshift_best, stellar_mass)  
     plot_mass_vs_redshift_hexbin_style(redshift_best, stellar_mass)  
else:
    pass

# ▶ Mass vs Luminosity plot
if Mass_Luminosity == "yes":
     relations_by_zbin = plot_mass_luminosity(stellar_mass, F444W_KRON, F160W_KRON, photometric_redshift)
else:
    pass

# ▶ Mass Estimation
if Mass_Estimation == "yes":
    relations_by_zbin = plot_mass_luminosity(stellar_mass, F444W_KRON, F160W_KRON, photometric_redshift)
    file8_FINAL = Mstar_estimation_from_mass_luminosity_relations(file8, relations_by_zbin)
else:
    pass

# ▶ PB Filtering
if PB_Filtering == "yes":
    pb_filtering(flux_path_aspecs, flux_path_goods_alma, file8_corrected)
else:
    pass

# ▶ Save as REG CSV
if save_reg_csv == "yes":
    export_goods_coordinates_and_stats(file10, file9, map_goods_alma)
else:
    pass

# ▶ Stacking
if stacking == "yes":
    stacking_cumulative_Aspecs_Goods_alma(map_aspecs, map_residual_aspecs, file9, psf_aspecs,
                                            map_goods_alma, map_goods_alma, file10, psf_goods_alma)
else:
    pass                

# ▶ Comoving dust mass density vs mass
if Comoving_dust_mass_density_vs_mass == "yes":
    comoving_dust_mass_density_vs_mass_cumulative(Data_Stacking_final, Data_Stacking_final_OD, local_fit="no", global_fit="no")
else:
    pass

# ▶ Mass function
if mass_function == "yes":
    Masses_functions(file9, file10)
else:
    pass

# ▶ Rho dust vs redshift
if rho_dust_vs_redshift == "yes":
    plot_rho_dust_vs_redshift(Data_Stacking_final)
else:
    pass

# ▶ Simulations comparisons
if simulations_comparisons == "yes":
    Simulations_comparisons(Data_Stacking_final, simu1, simu2, simu3, simu3b, simu4, simu5, simu6)
else:
    pass
