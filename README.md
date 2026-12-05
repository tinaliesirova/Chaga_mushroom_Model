# Chaga suitability model: ArcGIS Pro and QGIS/GDAL comparison

This repository shares two implementations of a Chaga suitability model and a
visual comparison of their final Karlstad results. **No input geodatabase,
source raster, or ArcGIS Pro project is included.**

The author carried out all data collection, processing and reporting independently.

## Contents

- `scripts/Chaga_Model_arcpy.py` - ArcGIS Pro implementation; requires ArcPy.
- `scripts/chaga_model_gdal.py` - GDAL/OGR and NumPy implementation; does not
  use ArcPy and has been tested with QGIS's OSGeo4W Python environment.
- `results/model_comparison.pdf` - a four-page comparison, with one enlarged
  map per page for the ArcGIS Pro and QGIS/GDAL versions of both final
  suitability rasters. Light-gray outlines mark the final forest study area;
  map axes show longitude and latitude in WGS 84.

The PDF uses a shared 0-0.7 display range over a gray NoData background.
Orange begins at 0.2, values around 0.4-0.5 are red, and 0.6 is magenta-pink.
Its maps are rendered results, not the underlying input rasters. Values above
0.7 use the top color. The two implementations are similar but not
pixel-identical; differences in raster alignment, resampling, rasterization,
and NoData handling are summarized in the figure.

## Data source

Outputs derived from raster imagery © Lantmäteriet, accessed for educational purposes via the Geodata Extraction Tool (GET) and from Umeå University.

The source datasets are not redistributed here. Users must obtain their own
authorized copies and follow the applicable access and usage terms.

## Data to provide for your own run

Both scripts expect a compatible file geodatabase with feature layers called:

- `Urban_areas_EF` with a `NAME` field for selecting the study area.
- `Forest_boundaries_EF` (urban forests)
- `Harvested_areas_EF` (harvested areas in the forest to be removed)
- `Roads` 
- `Soil_types` with designated  soil-class field (here `jg2_tx`).

They also expect raster datasets, which are called:

- `birch` (Birch volume of urban area)
- `age` (stand age of trees [ideally birches] in the urban forest)
- `DGV_leaf_stem_diameter` (stem diameter [ideally birches])
- `HGV_leaf_basal_area` (basal area [ideally birches])
- `Soil_moisture`
- `PeatMap` (mapped peat soils)

The layers must use the expected schema and compatible spatial reference
(SWEREF99 TM / EPSG:3006). The study-area name is currently `Karlstad`.
For a different study area, update the name selection and clipping extent in
the scripts, and confirm the model parameters are appropriate for the new
location.

### ArcGIS Pro / ArcPy

Place your own authorized geodatabase at
`Chaga_Mushroom/Chaga_Mushroom.gdb`, or change the `GDB` path near the top of
`scripts/Chaga_Model_arcpy.py`. Run the script with ArcGIS Pro's Python
environment and the required Spatial Analyst, Image Analyst, and 3D
extensions.

### QGIS / GDAL

Use a Python environment with GDAL/OGR, the OpenFileGDB driver, and NumPy.
Point the script to your local geodatabase; for example:

```text
python scripts/chaga_model_gdal.py --gdb "C:\path\to\your\Chaga_Mushroom.gdb" --output-dir "local_outputs"
```

The generated GeoTIFFs are local run outputs and are intentionally excluded
from this repository.

#### Run from the QGIS Python Console

Do not paste the entire script into the console. It reads the geodatabase and
output paths from command-line arguments. In the console, replace the three
paths below with your local repository, geodatabase, and output folder, then
run:

```python
import runpy
import sys

script = r"C:\path\to\repository\scripts\chaga_model_gdal.py"
gdb = r"C:\path\to\your\Chaga_Mushroom.gdb"
output = r"C:\path\to\local_outputs"
sys.argv = [script, "--gdb", gdb, "--output-dir", output]
runpy.run_path(script, run_name="__main__")
```

The geodatabase is not in this repository. It must be a local, authorized
dataset with the feature classes and rasters listed above.

When run from the QGIS Python Console, the script also adds the two final
suitability rasters to the active project. When run outside QGIS, it writes
the rasters to the output folder without changing a project.
