        
        #╔════════════════════════════════════════════════════════════════════════════╗#
        #║                   IMPORTING PROJECT MODULES & LIBRARIES                    ║#
        #╚════════════════════════════════════════════════════════════════════════════╝#

import os                                                           # File system access
import csv                                                          # CSV export

# ▶ Astropy
from astropy.io import fits                                         # Read/write FITS files
from astropy.table import Table                                     # Table loading (FITS catalogs)
from astropy.wcs import WCS                                         # World Coordinate System handling
import astropy.units as u                                           # Physical units
from astropy.coordinates import SkyCoord                            # Sky coordinate conversions

# ▶ Matplotlib
import matplotlib.pyplot as plt                                     # Plotting
from matplotlib.patches import Circle, Polygon                      # Draw circles and polygons
import matplotlib.patheffects as pe                                 # Outline text for visibility

# ▶ Scientific
import numpy as np                                                  # Numerical computations
from scipy.interpolate import RegularGridInterpolator               # Interpolation on 2D grid
from matplotlib.path import Path                                    # Polygon inclusion tests



    #─────────────────────────────────#
    #          PB FILTERING           #
    #─────────────────────────────────#

def pb_filtering(
    flux_path_aspecs,        # ▶ PB map 1.2 mm ASPECS
    flux_path_goods_alma,    # ▶ PB map 1.1 mm GOODS‑ALMA
    Initial_Catalogue,
    Output_path_aspecs = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Outputs/Catalog_MERGED_FILTRE_FINAL_ASPECS_0.75.fits",
    Output_path_goods = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/DATA/Outputs/Catalog_MERGED_FILTRE_FINAL_GOODS_0.60.fits"):
 
    """
    Adds a missing galaxy (id=50737) to the catalog.
    Interpolates the Primary Beam (PB) maps at each RA/DEC position.
    Applies the following filters:
        • PB_ASPECS      > 0.75   
        • PB_GOODS_ALMA  > 0.60 
        • Excludes a polygonal overdensity region in GOODS.
    Saves the filtered ASPECS and GOODS catalogs (FITS format).

    Parameters
    ──────────
    flux_path_aspecs : str
        Path to the ASPECS PB map (FITS file).
    flux_path_goods_alma : str
        Path to the GOODS‑ALMA PB map (FITS file).

    Returns
    ───────
    Filtered ASPECS catalogue (FITS file).
    Filtered GOODS catalogue (FITS file).
    """

    # ▶ Load the main catalog and add the missing galaxy if not already present
    catalogue = Table.read(Initial_Catalogue)
    if 50737 not in catalogue['id']:
        manual_row = {c: np.nan for c in catalogue.colnames}
        manual_row.update({
            'id': 50737,
            'RA': 53.15400, 'DEC': -27.79088,
            'bayes.stellar.m_star_best': np.nan,
            'FLAG_ST': 32768, 'FLAG_BS': 0, 'FLAG_BN': 0,
            'NFILT': 20, 'F444W_KRON': 14510,
            'z_best': 1.759, 'source_z': 'phot',
        })
        catalogue.add_row(manual_row)
        print("→ Galaxy 50737 added to the catalog")

    # ▶ Bilinear interpolation of the PB map at each RA/DEC position
    def interpolate_pb(pb_fits, ra, dec):
        with fits.open(pb_fits) as hdul:
            data = np.squeeze(hdul[0].data)     # ▶ 2D image
            wcs  = WCS(hdul[0].header).celestial
        x_pix, y_pix = wcs.world_to_pixel(SkyCoord(ra*u.deg, dec*u.deg))
        interp = RegularGridInterpolator(
            (np.arange(data.shape[0]), np.arange(data.shape[1])),
            data, bounds_error=False, fill_value=np.nan
        )
        return interp(np.column_stack([y_pix, x_pix]))

    # ▶ Add PB columns for ASPECS and GOODS‑ALMA
    catalogue['PB_ASPECS'] = np.nan_to_num(
        interpolate_pb(flux_path_aspecs, catalogue['RA'], catalogue['DEC']),
        nan=0.0
    )
    catalogue['PB_GOODS_ALMA'] = np.nan_to_num(
        interpolate_pb(flux_path_goods_alma, catalogue['RA'], catalogue['DEC']),
        nan=0.0
    )

    # ▶ Apply ASPECS filtering: PB > 0.75
    mask_aspecs = (catalogue['PB_ASPECS'] > 0.75)
    filtered_aspecs = catalogue[mask_aspecs]

    os.makedirs(os.path.dirname(Output_path_aspecs), exist_ok=True)
    filtered_aspecs.write(Output_path_aspecs, overwrite=True)
    print(f"ASPECS  — {len(filtered_aspecs):>5} galaxies   (PB>0.75)  → {Output_path_aspecs}")

    # ▶ Apply GOODS filtering: PB > 0.60 and outside defined polygon
    polygon_vertices = np.array([
        [53.1497600, -27.8605076],
        [53.09055,   -27.813924 ],
        [53.06353,   -27.832428 ],
        [53.0540602, -27.8676581],
        [53.06466,   -27.887123 ],
    ])
    poly = Path(polygon_vertices)

    inside_poly = poly.contains_points(
        np.column_stack([catalogue['RA'], catalogue['DEC']])
    )
    mask_goods = (
        (catalogue['PB_GOODS_ALMA'] > 0.60) &
        (~inside_poly)
    )
    
    filtered_goods = catalogue[mask_goods]
    filtered_goods.write(Output_path_goods, overwrite=True)
    print(f"GOODS   — {len(filtered_goods):>5} galaxies   (PB>0.60 & outside polygon)  → {Output_path_goods}")

    return Output_path_aspecs, Output_path_goods

        #─────────────────────────────────────────────────────#
        #     Save GOODS coordinates as .reg and .csv files   #
        #─────────────────────────────────────────────────────#

def export_goods_coordinates_and_stats(
    catalogue_path,
    catalogue_path_aspecs,
    map_path,
    id_col='id',
    mass_col='bayes.stellar.m_star',
    output_path_Map = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/Program/Functions_Plots/PB_Filtering_and_Protocluster_plots/Map_GOODS.png",
    output_reg_path = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/Data/Outputs/Galaxies_Coordinates_GOODS.reg",
    output_csv_path = "/Users/pd282617/Desktop/STAGE/Observational_Analysis/Data/Outputs/Galaxies_Coordinates_GOODS.csv",
):

    """
    Export GOODS coordinates (RA/DEC) to .reg and .csv formats.
    Display mass completeness statistics for GOODS, ASPECS, and the union.
    Also generates a sky map with apertures and polygon overlay.

    Parameters
    ──────────
    catalogue_path : str
        Path to the GOODS catalog (FITS file).
    catalogue_path_aspecs : str
        Path to the ASPECS catalog (FITS file).
    map_path : str
        Path to the 1.1 mm GOODS map (FITS file).

    Returns
    ───────
    Map of GOODS galaxies (PNG file).
    Positions of galaxies (reg file).
    Positions of galaxies (CSV file).
    """

    # ▶ Load GOODS and ASPECS catalogs
    cat_goods   = Table.read(catalogue_path)
    cat_aspecs  = Table.read(catalogue_path_aspecs)

    # ▶ Redshift statistics (GOODS only — adjust if needed)
    source_redshift = cat_goods['source_z']
    n_total = len(source_redshift)
    n_spec  = np.sum(source_redshift == 'spec')
    print(f"{n_spec}/{n_total} sources ({n_spec/n_total*100:.1f}%) have spectroscopic redshift")

    # ▶ Count galaxies with available stellar masses
    def _count(table, label):
        n_tot   = len(table)
        n_with  = np.sum(np.isfinite(table[mass_col]))
        print(f"{label:<7}: {n_with:5d}/{n_tot:<5d} with mass "
              f"({n_tot - n_with:3d} missing)")
        ids      = set(table[id_col])
        ids_with = set(table[id_col][np.isfinite(table[mass_col])])
        return ids, ids_with

    ids_goods,  ids_goods_with  = _count(cat_goods,  "GOODS")
    ids_aspecs, ids_aspecs_with = _count(cat_aspecs, "ASPECS")

    ids_total      = ids_goods | ids_aspecs
    ids_total_with = ids_goods_with | ids_aspecs_with
    print(f"TOTAL  : {len(ids_total_with):5d}/{len(ids_total):5d} with mass "
          f"({len(ids_total) - len(ids_total_with):3d} missing)")

    # ▶ Prepare sky map visualization
    ra     = cat_goods['RA']
    dec    = cat_goods['DEC']
    nflit  = cat_goods['NFILT']
    ids    = cat_goods['id']
    has_flux = ~np.isnan(cat_goods['F444W_KRON']) & (cat_goods['F444W_KRON'] > 0)

    wcs = WCS(fits.getheader(map_path))
    img = fits.getdata(map_path)[0, 0]

    plt.figure(figsize=(10, 8))
    ax = plt.subplot(projection=wcs.celestial)
    ax.imshow(img, cmap='gray', origin='lower')

    # ▶ Convert RA/DEC → pixel
    x_pix, y_pix = wcs.celestial.world_to_pixel(SkyCoord(ra*u.deg, dec*u.deg, frame='icrs'))

    # ▶ Draw apertures on the map
    for x, y, nf, id, hx in zip(x_pix, y_pix, nflit, ids, has_flux):
        if id in [50737, 192025]:
            circle = Circle((x, y), radius=10, color='white', fill=False, linewidth=5, zorder=3)
            ax.add_patch(circle)

            ax.text(
                x, y - (10 - 180),
                f'ID = {int(id)}',
                color='white', fontsize=18, ha='center', va='bottom', weight='bold',
                path_effects=[pe.Stroke(linewidth=2, foreground='black'), pe.Normal()]
            )
        elif hx:
            color = 'blue' if nf <= 15 else 'red'
            circle = Circle((x, y), radius=2, color=color, fill=False, linewidth=0.5, zorder=2)
            ax.add_patch(circle)

    # ▶ Draw exclusion polygon (e.g., for z_best > 4.2)
    polygon_vertices = np.array([
        [53.1497600, -27.8605076],
        [53.09055,   -27.813924 ],
        [53.06353,   -27.832428 ],
        [53.0540602, -27.8676581],
        [53.06466,   -27.887123 ],
    ])
    polygon_coords = SkyCoord(polygon_vertices[:, 0]*u.deg, polygon_vertices[:, 1]*u.deg, frame='icrs')
    x_poly, y_poly = wcs.celestial.world_to_pixel(polygon_coords)

    poly = Polygon(np.array([x_poly, y_poly]).T, closed=True,
                   edgecolor='white', facecolor='white', alpha=0.2, linewidth=1.5, zorder=1)
    ax.add_patch(poly)

    ax.set_xlabel('RA', fontsize=14)
    ax.set_ylabel('DEC', fontsize=14)
    ax.set_title('GOODS 1.1 mm Map', fontsize=14)

    plt.tight_layout()
    plt.savefig(output_path_Map, dpi=300, bbox_inches='tight')
    print(f"Number of galaxies : {len(cat_goods)}")

    # ▶ Save coordinates to .reg file
    with open(output_reg_path, 'w') as f:
        f.write("# Region file format: DS9 version 4.1\n")
        f.write("global color=red dashlist=8 3 width=1 font='helvetica 10 normal roman' select=1 highlite=1 dash=0 fixed=0 edit=1 move=1 delete=1 include=1 source=1\n")
        f.write("icrs\n")
        for ra_val, dec_val in zip(ra, dec):
            f.write(f"circle({ra_val:.6f},{dec_val:.6f},{0.00025 * 3600}\")\n")
    print(f"The .reg file has been saved to {output_reg_path}")

    # ▶ Save coordinates to .csv file
    with open(output_csv_path, 'w', newline='') as csvfile:
        fieldnames = ['RA', 'DEC']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for ra_val, dec_val in zip(ra, dec):
            writer.writerow({'RA': ra_val, 'DEC': dec_val})
    print(f"The CSV file has been saved to {output_csv_path}")