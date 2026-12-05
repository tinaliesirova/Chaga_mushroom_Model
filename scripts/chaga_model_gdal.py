"""Recreate the Chaga suitability model with GDAL/OGR and NumPy, without ArcPy.

The model workflow is presented in five phases: define the study area, prepare
the input rasters, calculate fuzzy memberships where applicable, combine the
criteria, and save the outputs. Raster-distribution plots informed the initial
fuzzy parameter choices; the selected values are fixed in the script rather
than being calculated from the plots during a run.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr, osr


# Make GDAL/OGR failures raise Python exceptions instead of returning silent error codes.
gdal.UseExceptions()
ogr.UseExceptions()

# Resolve input and output folders from the script's location so it can be run
# from a different working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
GEODATABASE = PROJECT_ROOT / "Chaga_Mushroom" / "Chaga_Mushroom.gdb"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs_gdal"

# ModelBuilder's fixed clipping rectangle, in SWEREF99 TM (EPSG:3006).
CLIP_EXTENT = (410067.579000001, 6581149.4538, 420337.061200001, 6587947.429)
# A floating-point NoData marker used when passing arrays through GDAL.
OUTPUT_NODATA = -9999.0
# Project-specific Soil_types.jg2_tx labels treated as mineral soil. Update
# the field and labels if adapting this classification to another dataset.
MINERAL_SOILS = {
    "Glacial lera",
    "Postglacial finsand",
    "Postglacial lera",
    "Postglacial sand",
    "Postglacial silt",
    "Sandig morän",
    "Svallsediment, grus",
    "Svämsediment, grovsilt--finsand",
    "Älvsediment, grovsilt--finsand",
    "Älvsediment, sand",
}

# HOW TO READ THE REST OF THIS FILE
# The functions below are reusable tools, not a series of model steps that run
# from top to bottom. They are called later by run() when a particular task is
# needed:
# - Geometry helpers select, repair, intersect, and rasterize study-area shapes.
# - Raster helpers open, align, resample, and save the model's raster inputs.
# - Fuzzy helpers calculate memberships and combine suitability criteria.
# - Output helpers compare results and optionally load them into the open QGIS project.
# For the actual project-specific sequence, skip to SCRIPT MAP below (currently line 602).
# run() starts that workflow; main() at the end parses options and calls run().

# Find a required vector layer by name so later steps use the intended input data.
def require_layer(dataset: gdal.Dataset, name: str) -> ogr.Layer:
    """Return a named vector layer from the geodatabase or stop with a clear error."""
    layer = dataset.GetLayerByName(name)
    if layer is None:
        raise RuntimeError(f"Required feature class not found: {name}")
    return layer


# Make a safe, valid copy of a geometry before using it in spatial calculations.
def clean_geometry(geometry: ogr.Geometry | None) -> ogr.Geometry | None:
    """Return a usable copy of a geometry, or None when it is missing or empty.

    Cloning prevents repairs from changing the feature stored in the source layer.
    MakeValid repairs self-intersections and other topology problems before overlay.
    """
    if geometry is None or geometry.IsEmpty():
        return None
    result = geometry.Clone()
    if not result.IsValid():
        result = result.MakeValid()
    return result


# Combine several polygons into one geometry representing their shared area.
def union_geometries(geometries: list[ogr.Geometry]) -> ogr.Geometry:
    """Merge valid, non-empty input geometries into one geometry.

    The function starts with the first usable polygon and unions each remaining
    polygon into it, failing clearly if there is nothing to merge.
    """
    nonempty = [clean_geometry(geometry) for geometry in geometries]
    nonempty = [geometry for geometry in nonempty if geometry is not None]
    if not nonempty:
        raise RuntimeError("An expected geometry union had no features.")

    result = nonempty[0]
    for geometry in nonempty[1:]:
        result = result.Union(geometry)
        if result is None:
            raise RuntimeError("OGR could not union the input geometries.")
    return result


# Clip features to a study-area boundary and optionally keep a chosen attribute.
def geometries_in_intersection(
    layer: ogr.Layer,
    mask: ogr.Geometry,
    attribute: str | None = None,
) -> list[tuple[ogr.Geometry, str | None]]:
    """Clip matching layer features to a mask and optionally read one attribute.

    A spatial filter narrows the search; the exact intersection then clips each
    candidate. The finally block always clears the filter so later layer reads
    are not accidentally restricted to this mask.
    """
    results: list[tuple[ogr.Geometry, str | None]] = []
    layer.SetSpatialFilter(mask)
    try:
        layer.ResetReading()
        for feature in layer:
            source_geometry = clean_geometry(feature.GetGeometryRef())
            if source_geometry is None or not source_geometry.Intersects(mask):
                continue
            geometry = source_geometry.Intersection(mask)
            geometry = clean_geometry(geometry)
            if geometry is None:
                continue
            value = feature.GetFieldAsString(attribute) if attribute else None
            results.append((geometry, value))
    finally:
        layer.SetSpatialFilter(None)
        layer.ResetReading()
    return results


# Put temporary geometries into an OGR layer so GDAL can process them.
def memory_layer(
    name: str,
    spatial_reference: osr.SpatialReference,
    geometries: list[ogr.Geometry],
    values: list[int] | None = None,
) -> tuple[ogr.DataSource, ogr.Layer]:
    """Build a temporary OGR layer for geometries that GDAL will rasterize.

    When values are supplied, each feature receives an integer soil_class field;
    otherwise the caller uses the geometry only as a binary mask.
    """
    driver = ogr.GetDriverByName("Memory")
    if driver is None:
        raise RuntimeError("GDAL's OGR Memory vector driver is unavailable.")
    datasource = driver.CreateDataSource(name)
    layer = datasource.CreateLayer(name, spatial_reference, ogr.wkbUnknown)
    if values is not None:
        # Store per-polygon classes as an attribute so rasterization can burn them.
        field = ogr.FieldDefn("soil_class", ogr.OFTInteger)
        if layer.CreateField(field) != 0:
            raise RuntimeError("Could not create the in-memory soil class field.")

    for index, geometry in enumerate(geometries):
        # OGR rasterizes features from layers, so wrap each geometry as a feature.
        feature = ogr.Feature(layer.GetLayerDefn())
        feature.SetGeometry(geometry)
        if values is not None:
            feature.SetField("soil_class", values[index])
        if layer.CreateFeature(feature) != 0:
            raise RuntimeError(f"Could not add geometry to in-memory layer {name}.")
        feature = None
    return datasource, layer


# Turn vector shapes into raster cells on a specified size, extent, and projection.
def rasterize_geometries(
    name: str,
    width: int,
    height: int,
    geotransform: tuple[float, ...],
    projection: str,
    spatial_reference: osr.SpatialReference,
    geometries: list[ogr.Geometry],
    values: list[int] | None = None,
) -> np.ndarray:
    """Burn vector geometries into a NumPy raster on the requested grid.

    Pixels outside features remain zero. For a mask, pixels touched by polygons
    become 1; when values are provided, each pixel gets its feature's class.
    """
    datasource, layer = memory_layer(name, spatial_reference, geometries, values)
    raster = gdal.GetDriverByName("MEM").Create(
        "", width, height, 1, gdal.GDT_Byte
    )
    raster.SetGeoTransform(geotransform)
    raster.SetProjection(projection)
    # Zero represents background; polygons are burned over it below.
    raster.GetRasterBand(1).Fill(0)
    if values is None:
        error = gdal.RasterizeLayer(raster, [1], layer, burn_values=[1])
    else:
        error = gdal.RasterizeLayer(
            raster, [1], layer, options=["ATTRIBUTE=soil_class"]
        )
    if error != 0:
        raise RuntimeError(f"Could not rasterize {name}.")
    result = raster.ReadAsArray()
    raster = None
    layer = None
    datasource = None
    return result


# Retrieve one named raster from the input file geodatabase.
def open_raster(gdb: Path, name: str) -> gdal.Dataset:
    """Open a named raster stored inside the File Geodatabase."""
    dataset = gdal.Open(f"OpenFileGDB:{gdb}:{name}")
    if dataset is None:
        raise RuntimeError(f"Required raster not found in geodatabase: {name}")
    return dataset


# Read a raster's dimensions and map alignment for reuse by other layers.
def grid_from_raster(
    gdb: Path, name: str
) -> tuple[int, int, tuple[float, ...], str]:
    """Capture a raster's dimensions and spatial alignment as a reusable grid tuple."""
    dataset = open_raster(gdb, name)
    grid = (
        dataset.RasterXSize,
        dataset.RasterYSize,
        dataset.GetGeoTransform(),
        dataset.GetProjection(),
    )
    dataset = None
    return grid


# Load a geodatabase raster and align its cells with the model's target grid.
def read_on_grid(
    gdb: Path,
    name: str,
    grid: tuple[int, int, tuple[float, ...], str],
) -> np.ndarray:
    """Read a geodatabase raster and resample it to a reference grid.

    Reprojection, extent, and pixel dimensions are taken from the target grid;
    nearest-neighbour resampling preserves categorical values. NoData and
    non-finite sentinel values are converted to NumPy NaN for later masking.
    """
    width, height, geotransform, projection = grid
    left = geotransform[0]
    top = geotransform[3]
    right = left + width * geotransform[1]
    bottom = top + height * geotransform[5]
    source = open_raster(gdb, name)
    # Keep the warp in memory; the model writes named outputs separately.
    warped = gdal.Warp(
        "",
        source,
        format="MEM",
        outputBounds=(left, bottom, right, top),
        width=width,
        height=height,
        dstSRS=projection,
        resampleAlg=gdal.GRA_NearestNeighbour,
    )
    if warped is None:
        raise RuntimeError(f"Could not align raster {name} to the model grid.")
    band = warped.GetRasterBand(1)
    result = band.ReadAsArray().astype(np.float32)
    nodata = band.GetNoDataValue()
    if nodata is not None:
        result[result == nodata] = np.nan
    result[(~np.isfinite(result)) | (np.abs(result) > 1e30)] = np.nan
    warped = None
    source = None
    return result


# Resample an in-memory array so its cells line up with a different raster grid.
def warp_array_to_grid(
    values: np.ndarray,
    source_grid: tuple[int, int, tuple[float, ...], str],
    target_grid: tuple[int, int, tuple[float, ...], str],
) -> np.ndarray:
    """Move a NumPy raster array between grids while retaining its map coordinates.

    GDAL needs georeferenced raster datasets, so this wraps the source array in a
    temporary in-memory raster, warps it to the target grid, and restores NoData
    cells to NaN.
    """
    source_width, source_height, source_transform, source_projection = source_grid
    target_width, target_height, target_transform, target_projection = target_grid
    source = gdal.GetDriverByName("MEM").Create(
        "", source_width, source_height, 1, gdal.GDT_Float32
    )
    source.SetGeoTransform(source_transform)
    source.SetProjection(source_projection)
    source_band = source.GetRasterBand(1)
    # Translate NaN to a GDAL NoData value so interpolation cannot treat it as data.
    source_band.SetNoDataValue(OUTPUT_NODATA)
    source_band.WriteArray(
        np.where(np.isfinite(values), values, OUTPUT_NODATA).astype(np.float32)
    )
    left = target_transform[0]
    top = target_transform[3]
    right = left + target_width * target_transform[1]
    bottom = top + target_height * target_transform[5]
    # Nearest-neighbour avoids inventing class values between categorical cells.
    warped = gdal.Warp(
        "",
        source,
        format="MEM",
        outputBounds=(left, bottom, right, top),
        width=target_width,
        height=target_height,
        dstSRS=target_projection,
        resampleAlg=gdal.GRA_NearestNeighbour,
    )
    if warped is None:
        raise RuntimeError("GDAL could not resample an intermediate raster.")
    band = warped.GetRasterBand(1)
    result = band.ReadAsArray().astype(np.float32)
    nodata = band.GetNoDataValue()
    if nodata is not None:
        result[result == nodata] = np.nan
    result[(~np.isfinite(result)) | (np.abs(result) > 1e30)] = np.nan
    warped = None
    source = None
    return result


# Save raster values and their map information as a GeoTIFF file.
def write_raster(
    path: Path,
    values: np.ndarray,
    grid: tuple[int, int, tuple[float, ...], str],
    integer: bool = False,
) -> None:
    """Save an array as a GeoTIFF, including grid, projection, and NoData metadata.

    Integer outputs use Int16 and a dedicated NoData marker; continuous scores
    use Float32 and lossless LZW compression.
    """
    width, height, geotransform, projection = grid
    path.parent.mkdir(parents=True, exist_ok=True)
    driver = gdal.GetDriverByName("GTiff")
    datatype = gdal.GDT_Int16 if integer else gdal.GDT_Float32
    nodata = -32768 if integer else OUTPUT_NODATA
    # Tiling and compression reduce storage; floating-point prediction improves compression.
    options = ["COMPRESS=LZW", "TILED=YES"]
    if not integer:
        options.append("PREDICTOR=3")
    output = driver.Create(str(path), width, height, 1, datatype, options=options)
    if output is None:
        raise RuntimeError(f"Could not create output raster: {path}")
    output.SetGeoTransform(geotransform)
    output.SetProjection(projection)
    band = output.GetRasterBand(1)
    band.SetNoDataValue(nodata)
    # GeoTIFF stores numeric NoData values, so replace in-memory NaNs before writing.
    safe_values = np.where(np.isfinite(values), values, nodata)
    band.WriteArray(safe_values.astype(np.int16 if integer else np.float32))
    band.FlushCache()
    output.FlushCache()
    output = None


# Give an intermediate or final model result a name and save it to disk.
def save_step(
    output_dir: Path,
    name: str,
    values: np.ndarray,
    grid: tuple[int, int, tuple[float, ...], str],
    integer: bool = False,
) -> None:
    """Save one named processing step as an output_dir/<name>.tif file."""
    write_raster(output_dir / f"{name}.tif", values, grid, integer)


# Score how suitable each cell is for one factor, from 0 (low) to 1 (high).
def fuzzy_membership(
    values: np.ndarray, midpoint: float, spread: float, direction: str
) -> np.ndarray:
    """Convert a raster factor to fuzzy suitability scores between 0 and 1.

    LARGE increases suitability as values rise; SMALL increases suitability as
    values fall. The midpoint is the transition point and spread controls how
    sharply membership changes around it.
    """
    result = np.full(values.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(values)
    data = values[valid]
    if direction == "LARGE":
        # Logistic curve rising toward 1; non-positive values have no membership.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            result[valid] = np.where(
                data <= 0,
                np.nan,
                1.0 / (1.0 + np.power(data / midpoint, -spread)),
            )
    elif direction == "SMALL":
        # Reverse logistic curve: low measurements score higher than high ones.
        result[valid] = 1.0 / (1.0 + np.power(data / midpoint, spread))
    else:
        raise ValueError(f"Unsupported fuzzy membership direction: {direction}")
    return result


# Combine several factor scores into one score using the selected fuzzy rule.
def fuzzy_overlay(
    inputs: list[np.ndarray], operator: str, gamma: float
) -> np.ndarray:
    """Combine same-shaped fuzzy rasters while keeping cells valid in every input.

    AND/OR select the minimum/maximum membership; PRODUCT and SUM use fuzzy
    algebra. GAMMA blends algebraic sum and product according to gamma.
    """
    valid = np.logical_and.reduce([np.isfinite(array) for array in inputs])
    # Stack factors on a new leading axis so each cell can be combined together.
    stack = np.stack(inputs)
    result = np.full(inputs[0].shape, np.nan, dtype=np.float64)
    op = operator.upper()
    if op == "AND":
        combined = np.min(stack, axis=0)
    elif op == "OR":
        combined = np.max(stack, axis=0)
    elif op == "PRODUCT":
        combined = np.prod(stack, axis=0)
    elif op == "SUM":
        combined = 1.0 - np.prod(1.0 - stack, axis=0)
    elif op == "GAMMA":
        # Gamma balances permissive algebraic sum with restrictive product.
        product = np.prod(stack, axis=0)
        algebraic_sum = 1.0 - np.prod(1.0 - stack, axis=0)
        combined = np.power(algebraic_sum, gamma) * np.power(
            product, 1.0 - gamma
        )
    else:
        raise ValueError(f"Unsupported fuzzy overlay operator: {operator}")
    result[valid] = combined[valid]
    return result


# Rank cells into equal-sized suitability groups such as quartiles.
def equal_area_slice(values: np.ndarray, zones: int = 4) -> np.ndarray:
    """Rank valid cells into equal-count classes, from lowest to highest values.

    Sorting cell values and assigning each rank to a class produces quartiles
    with approximately the same number of valid raster cells per class.
    """
    result = np.full(values.shape, np.nan, dtype=np.float64)
    valid_positions = np.flatnonzero(np.isfinite(values))
    if valid_positions.size == 0:
        return result
    # Stable sorting makes tied values deterministic between repeated runs.
    order = np.argsort(values.flat[valid_positions], kind="stable")
    ranks = np.empty(order.size, dtype=np.int16)
    ranks[order] = np.minimum(order * zones // order.size + 1, zones)
    result.flat[valid_positions] = ranks
    return result


# Measure how closely a GDAL result matches the corresponding ArcGIS raster.
def compare_to_arcgis(
    output_dir: Path,
    gdb: Path,
    output_name: str,
    actual: np.ndarray,
    grid: tuple[int, int, tuple[float, ...], str],
) -> dict[str, float | int | str]:
    """Compare a computed raster with its ArcGIS reference on a common grid.

    The report includes valid-cell coverage, NoData disagreement, and error
    statistics; a difference GeoTIFF is also saved for visual inspection.
    """
    width, height, geotransform, projection = grid
    reference_ds = open_raster(gdb, output_name)
    if (
        reference_ds.RasterXSize != width
        or reference_ds.RasterYSize != height
        or not np.allclose(reference_ds.GetGeoTransform(), geotransform, atol=1e-6)
    ):
        left, top = geotransform[0], geotransform[3]
        right = left + width * geotransform[1]
        bottom = top + height * geotransform[5]
        reference_ds = gdal.Warp(
            "",
            reference_ds,
            format="MEM",
            outputBounds=(left, bottom, right, top),
            width=width,
            height=height,
            dstSRS=projection,
            resampleAlg=gdal.GRA_NearestNeighbour,
        )
    band = reference_ds.GetRasterBand(1)
    expected = band.ReadAsArray().astype(np.float64)
    nodata = band.GetNoDataValue()
    if nodata is not None:
        expected[expected == nodata] = np.nan
    expected[(~np.isfinite(expected)) | (np.abs(expected) > 1e30)] = np.nan

    common = np.isfinite(actual) & np.isfinite(expected)
    actual_valid = np.isfinite(actual)
    expected_valid = np.isfinite(expected)
    if common.any():
        # Calculate errors only where both tools produced a valid cell.
        differences = actual[common] - expected[common]
        mae = float(np.mean(np.abs(differences)))
        rmse = float(np.sqrt(np.mean(np.square(differences))))
        maximum = float(np.max(np.abs(differences)))
        write_raster(
            output_dir / f"difference_{output_name}.tif",
            np.where(common, actual - expected, np.nan),
            grid,
        )
    else:
        # No overlapping data means error statistics cannot be calculated.
        mae = rmse = maximum = float("nan")

    record: dict[str, float | int | str] = {
        "reference_raster": output_name,
        "valid_cells_open": int(actual_valid.sum()),
        "valid_cells_arcgis": int(expected_valid.sum()),
        "common_valid_cells": int(common.sum()),
        "nodata_mask_disagreement": int(np.logical_xor(actual_valid, expected_valid).sum()),
        "mae": mae,
        "rmse": rmse,
        "max_absolute_difference": maximum,
    }
    if common.any():
        record["open_min"] = float(np.min(actual[common]))
        record["open_max"] = float(np.max(actual[common]))
        record["arcgis_min"] = float(np.min(expected[common]))
        record["arcgis_max"] = float(np.max(expected[common]))
    print(
        f"COMPARE {output_name}: common={record['common_valid_cells']}, "
        f"MAE={mae:.8f}, RMSE={rmse:.8f}, max_abs={maximum:.8f}, "
        f"NoData disagreements={record['nodata_mask_disagreement']}"
    )
    reference_ds = None
    return record


# Load final suitability maps into QGIS when the script is running there.
def add_final_rasters_to_qgis_project(output_dir: Path) -> bool:
    """Add the two final GeoTIFFs to QGIS if this script runs inside QGIS.

    Existing layers pointing at those same files are removed first, preventing
    duplicate entries when the model is run repeatedly.
    """
    qgis_core = sys.modules.get("qgis.core")
    if qgis_core is None or qgis_core.QgsApplication.instance() is None:
        print("No active QGIS project detected; final rasters remain in the output folder.")
        return False

    project = qgis_core.QgsProject.instance()
    final_names = (
        "Ecological_chaga_growth_suitability",
        "Eco_and_Roads_Suitability",
    )
    expected_sources = {
        str((output_dir / f"{name}.tif").resolve()).casefold()
        for name in final_names
    }
    for existing_layer in list(project.mapLayers().values()):
        source = existing_layer.source().split("|", 1)[0]
        if str(Path(source).resolve()).casefold() in expected_sources:
            project.removeMapLayer(existing_layer.id())

    # Load both final surfaces, and stop if QGIS reports a bad or missing file.
    for name in final_names:
        path = output_dir / f"{name}.tif"
        layer = qgis_core.QgsRasterLayer(str(path), name)
        if not layer.isValid():
            raise RuntimeError(f"QGIS could not load final output raster: {path}")
        project.addMapLayer(layer)
        print(f"QGIS_LAYER_ADDED {name}")
    return True


# Remove old copies of the final maps so reruns do not add duplicate QGIS layers.
def remove_existing_qgis_output_layers(output_dir: Path) -> None:
    """Remove stale copies of the final output layers before a new model run."""
    qgis_core = sys.modules.get("qgis.core")
    if qgis_core is None or qgis_core.QgsApplication.instance() is None:
        return
    expected_sources = {
        str((output_dir / f"{name}.tif").resolve()).casefold()
        for name in (
            "Ecological_chaga_growth_suitability",
            "Eco_and_Roads_Suitability",
        )
    }
    project = qgis_core.QgsProject.instance()
    for existing_layer in list(project.mapLayers().values()):
        source = existing_layer.source().split("|", 1)[0]
        if str(Path(source).resolve()).casefold() in expected_sources:
            project.removeMapLayer(existing_layer.id())


# SCRIPT MAP — the project-specific workflow starts here.
def run(output_dir: Path, gdb: Path, overlay_operator: str, gamma: float) -> None:
    # 1. Define the study area and shared output grid.
    # The birch raster supplies the 25 m grid used by the final maps.
    if not gdb.is_dir():
        raise FileNotFoundError(f"File geodatabase not found: {gdb}")
    vector_db = gdal.OpenEx(str(gdb), gdal.OF_VECTOR)
    if vector_db is None:
        raise RuntimeError(f"GDAL could not open the geodatabase: {gdb}")

    birch_source = open_raster(gdb, "birch")
    source_gt = birch_source.GetGeoTransform()
    cell_size = source_gt[1]
    xmin, ymin, xmax, ymax = CLIP_EXTENT
    col0 = round((xmin - source_gt[0]) / cell_size)
    row0 = round((source_gt[3] - ymax) / cell_size)
    x_origin = source_gt[0] + col0 * cell_size
    y_origin = source_gt[3] - row0 * cell_size
    width = math.ceil((xmax - x_origin) / cell_size - 1e-5)
    height = math.ceil((y_origin - ymin) / cell_size - 1e-5)
    geotransform = (
        x_origin,
        cell_size,
        0.0,
        y_origin,
        0.0,
        -cell_size,
    )
    projection = birch_source.GetProjection()
    spatial_reference = osr.SpatialReference()
    spatial_reference.ImportFromWkt(projection)
    spatial_reference.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    grid = (width, height, geotransform, projection)
    print(
        f"GRID {width}x{height}, cell={cell_size:.12f}, "
        f"origin=({x_origin:.12f}, {y_origin:.12f})"
    )

    # Select Karlstad, keep forest inside the city, and exclude harvested areas.
    urban_layer = require_layer(vector_db, "Urban_areas_EF")
    city_geometries = []
    urban_layer.ResetReading()
    for feature in urban_layer:
        if feature.GetFieldAsString("NAME") == "Karlstad":
            geometry = clean_geometry(feature.GetGeometryRef())
            if geometry is not None:
                city_geometries.append(geometry)
    if not city_geometries:
        raise RuntimeError("No urban-area feature named Karlstad was found.")
    city = union_geometries(city_geometries)

    # Find forest inside the selected city boundary, then remove harvested areas.
    forest_pieces = geometries_in_intersection(
        require_layer(vector_db, "Forest_boundaries_EF"), city
    )
    forest_in_city = union_geometries([geometry for geometry, _ in forest_pieces])
    harvested_pieces = geometries_in_intersection(
        require_layer(vector_db, "Harvested_areas_EF"), city
    )
    if harvested_pieces:
        harvested_in_city = union_geometries(
            [geometry for geometry, _ in harvested_pieces]
        )
        final_forest = forest_in_city.Difference(harvested_in_city)
    else:
        final_forest = forest_in_city.Clone()
    final_forest = clean_geometry(final_forest)
    if final_forest is None:
        raise RuntimeError("The final forest study area is empty.")
    print(
        f"STUDY_AREA forest_features={len(forest_pieces)}, "
        f"harvest_features={len(harvested_pieces)}, "
        f"area={final_forest.GetArea():.2f} square metres"
    )

    # Rasterize the boundary so every input and output uses the same study area.
    mask = rasterize_geometries(
        "study_area_mask",
        width,
        height,
        geotransform,
        projection,
        spatial_reference,
        [final_forest],
    ).astype(bool)
    if not mask.any():
        raise RuntimeError("The final study area contains no target-grid cells.")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 2. Prepare the selected input rasters.
    # Host factors: birch, age, stem diameter, and basal area.
    # Environmental factors: soil moisture, soil type, and peat; roads supply
    # the distance factor. Inputs are clipped and aligned to the model area.
    # Read an input raster and exclude cells outside the final forest area.
    def clipped_raster(name: str) -> np.ndarray:
        data = read_on_grid(gdb, name, grid)
        data[~mask] = np.nan
        return data

    # Read the host-tree rasters on the common reference grid.
    birch = clipped_raster("birch")
    age = clipped_raster("age")
    stem = clipped_raster("DGV_leaf_stem_diameter")

    # Clip basal area on its source grid, then align it to the model grid.
    clip_12_5_grid = grid_from_raster(gdb, "Stem_diameter_SA")
    clip_12_5_mask = rasterize_geometries(
        "study_area_mask_12_5m",
        clip_12_5_grid[0],
        clip_12_5_grid[1],
        clip_12_5_grid[2],
        clip_12_5_grid[3],
        spatial_reference,
        [final_forest],
    ).astype(bool)
    basal_clip = read_on_grid(gdb, "HGV_leaf_basal_area", clip_12_5_grid)
    basal_clip[~clip_12_5_mask] = np.nan
    basal = warp_array_to_grid(basal_clip, clip_12_5_grid, grid)
    basal[~mask] = np.nan

    # Reclassify soil moisture to suitability values and align to the model grid.
    clip_2m_grid = grid_from_raster(gdb, "Soil_moisture_SA")
    clip_2m_mask = rasterize_geometries(
        "study_area_mask_2m",
        clip_2m_grid[0],
        clip_2m_grid[1],
        clip_2m_grid[2],
        clip_2m_grid[3],
        spatial_reference,
        [final_forest],
    ).astype(bool)
    soil_moisture_native = read_on_grid(gdb, "Soil_moisture", clip_2m_grid)
    soil_moisture_native[~clip_2m_mask] = np.nan
    moisture_classes_native = np.full(
        soil_moisture_native.shape, np.nan, dtype=np.float32
    )
    for source_value, class_value in ((1, 3), (2, 2), (3, 1), (4, 0)):
        moisture_classes_native[soil_moisture_native == source_value] = class_value
    save_step(
        output_dir,
        "Moisture_classes_simplified",
        moisture_classes_native,
        clip_2m_grid,
        integer=True,
    )

    calculation_grid = grid_from_raster(gdb, "Moisture_classifier")
    moisture_classes = warp_array_to_grid(
        moisture_classes_native, clip_2m_grid, calculation_grid
    )
    moisture_calculation = np.full(moisture_classes.shape, np.nan, dtype=np.float32)
    moisture_valid = np.isfinite(moisture_classes)
    moisture_calculation[moisture_valid] = 0.0
    for class_value, membership_value in ((1, 0.4), (2, 0.7), (3, 1.0)):
        moisture_calculation[moisture_classes == class_value] = membership_value
    save_step(
        output_dir,
        "Moisture_classifier",
        moisture_calculation,
        calculation_grid,
    )
    moisture = warp_array_to_grid(moisture_calculation, calculation_grid, grid)
    moisture[~mask] = np.nan

    # Convert peat categories to a binary suitability criterion.
    peat_clip_grid = grid_from_raster(gdb, "PeatMap_SA")
    peat_clip_mask = rasterize_geometries(
        "peat_study_area_mask_2m",
        peat_clip_grid[0],
        peat_clip_grid[1],
        peat_clip_grid[2],
        peat_clip_grid[3],
        spatial_reference,
        [final_forest],
    ).astype(bool)
    peat_clip = read_on_grid(gdb, "PeatMap", peat_clip_grid)
    peat_clip[~peat_clip_mask] = np.nan

    peat_reclass_grid = grid_from_raster(gdb, "Reclass_PeatMap")
    peat_for_reclass = warp_array_to_grid(
        peat_clip, peat_clip_grid, peat_reclass_grid
    )
    peat_reclass = np.full(peat_for_reclass.shape, np.nan, dtype=np.float32)
    peat_reclass_valid = np.isin(peat_for_reclass, [0, 1, 2, 3, 4])
    peat_reclass[peat_reclass_valid] = np.isin(
        peat_for_reclass[peat_reclass_valid], [1, 2, 3]
    ).astype(np.float32)
    save_step(
        output_dir,
        "Reclass_PeatMap",
        peat_reclass,
        peat_reclass_grid,
        integer=True,
    )

    peat_classifier_grid = grid_from_raster(gdb, "Peat_classifier")
    peat_reclass_for_calculator = warp_array_to_grid(
        peat_reclass, peat_reclass_grid, peat_classifier_grid
    )
    peat_classifier_calculation = np.full(
        peat_reclass_for_calculator.shape, np.nan, dtype=np.float32
    )
    peat_valid_calculation = np.isfinite(peat_reclass_for_calculator)
    peat_classifier_calculation[peat_valid_calculation] = np.isin(
        peat_reclass_for_calculator[peat_valid_calculation], [1, 2, 3]
    ).astype(np.float32)
    save_step(
        output_dir,
        "Peat_classifier",
        peat_classifier_calculation,
        peat_classifier_grid,
        integer=True,
    )
    peat_classifier = warp_array_to_grid(
        peat_classifier_calculation, peat_classifier_grid, grid
    )
    peat_classifier[~mask] = np.nan
    save_step(
        output_dir,
        "Peat_classifier_Birch",
        peat_classifier,
        grid,
        integer=True,
    )

    # Convert the soil-type polygons to a binary suitability raster.
    soil_pieces = geometries_in_intersection(
        require_layer(vector_db, "Soil_types"), final_forest, "jg2_tx"
    )
    soil_geometries = [geometry for geometry, _ in soil_pieces]
    soil_classes = [
        1 if value in MINERAL_SOILS else 0 for _, value in soil_pieces
    ]
    mineral_soil = rasterize_geometries(
        "mineral_soil",
        width,
        height,
        geotransform,
        projection,
        spatial_reference,
        soil_geometries,
        soil_classes,
    ).astype(np.float64)
    mineral_soil[~mask] = np.nan

    # Calculate road distance and mask it back to the forest study area.
    roads = geometries_in_intersection(require_layer(vector_db, "Roads"), final_forest)
    if not roads:
        raise RuntimeError("No road features intersect the forest study area.")
    road_mask = rasterize_geometries(
        "roads_mask",
        width,
        height,
        geotransform,
        projection,
        spatial_reference,
        [geometry for geometry, _ in roads],
    )
    road_raster = gdal.GetDriverByName("MEM").Create(
        "", width, height, 1, gdal.GDT_Float32
    )
    road_raster.SetGeoTransform(geotransform)
    road_raster.SetProjection(projection)
    road_raster.GetRasterBand(1).SetNoDataValue(OUTPUT_NODATA)
    road_distance_band = road_raster.GetRasterBand(1)
    road_source = gdal.GetDriverByName("MEM").Create(
        "", width, height, 1, gdal.GDT_Byte
    )
    road_source.SetGeoTransform(geotransform)
    road_source.SetProjection(projection)
    road_source.GetRasterBand(1).WriteArray(road_mask)
    proximity_error = gdal.ComputeProximity(
        road_source.GetRasterBand(1),
        road_distance_band,
        options=["VALUES=1", "DISTUNITS=GEO"],
    )
    if proximity_error != 0:
        raise RuntimeError("GDAL could not calculate Euclidean road distance.")
    distance = road_distance_band.ReadAsArray().astype(np.float64)
    distance[(~mask) | (road_mask > 0) | (~np.isfinite(distance))] = np.nan

    # 3. Calculate fuzzy memberships for continuous factors.
    # Distribution plots informed these fixed midpoint and spread values.
    # LARGE favors higher values; SMALL favors lower values. The arguments
    # are midpoint, spread, then direction. Moisture and peat already have
    # suitability values from the input-preparation phase.
    birch_fuzzy = fuzzy_membership(birch, 24, 5, "LARGE")
    road_fuzzy = fuzzy_membership(distance, 130, 5, "LARGE")

    # Ignore age and stem values where birch is absent or the source is zero.
    age_valid = np.isfinite(age) & np.isfinite(birch) & (birch > 0) & (age != 0)
    age_for_membership = np.where(age_valid, age, np.nan)
    age_fuzzy = fuzzy_membership(age_for_membership, 39, 5, "SMALL")
    stem_valid = np.isfinite(stem) & np.isfinite(birch) & (birch > 0) & (stem != 0)
    stem_for_membership = np.where(stem_valid, stem, np.nan)
    stem_fuzzy = fuzzy_membership(stem_for_membership, 18, 5, "SMALL")
    basal_fuzzy = fuzzy_membership(basal, 137, 5, "LARGE")

    # 4. Combine the prepared criteria with fuzzy overlays.
    host = fuzzy_overlay([birch_fuzzy, age_fuzzy, stem_fuzzy], "AND", 0.0)
    soil_suitability = fuzzy_overlay([moisture, mineral_soil], "AND", 0.0)
    ecological = fuzzy_overlay(
        [host, soil_suitability, basal_fuzzy, peat_classifier],
        overlay_operator,
        gamma,
    )
    eco_and_roads = fuzzy_overlay([road_fuzzy, ecological], "AND", 0.0)

    # 5. Save intermediate and final rasters, then validate the final maps.
    outputs = {
        "Birch_SA": birch,
        "Distance_to_Roads_Clip": distance,
        "Roads_fuzzy_large": road_fuzzy,
        "Birch_fuzzy_large": birch_fuzzy,
        "Age_fuzzy_small": age_fuzzy,
        "Stem_fuzzy_small": stem_fuzzy,
        "Host_suitability": host,
        "Mineral_soil_raster": mineral_soil,
        "Soil_suitability": soil_suitability,
        "Basal_area_fuzzy_large": basal_fuzzy,
        "Ecological_chaga_growth_suitability": ecological,
        "Eco_and_Roads_Suitability": eco_and_roads,
    }
    remove_existing_qgis_output_layers(output_dir)
    for name, values in outputs.items():
        save_step(output_dir, name, values, grid)

    # Save quartile summaries of the four tree-factor rasters.
    for name, values in (
        ("Birch_Quartile", birch),
        ("Age_quartile", age),
        ("Stem_Quartile", stem),
        ("Basal_area_Quartile", basal),
    ):
        save_step(
            output_dir,
            name,
            equal_area_slice(values),
            grid,
            integer=True,
        )

    # Compare both final maps with the ArcGIS reference rasters and write the
    # difference maps plus a CSV summary for quality checking.
    comparisons = [
        compare_to_arcgis(
            output_dir,
            gdb,
            "Ecological_chaga_growth_suitability",
            ecological,
            grid,
        ),
        compare_to_arcgis(
            output_dir,
            gdb,
            "Eco_and_Roads_Suitability",
            eco_and_roads,
            grid,
        ),
    ]
    report_path = output_dir / "comparison.csv"
    with report_path.open("w", newline="", encoding="utf-8") as report_file:
        writer = csv.DictWriter(report_file, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)

    # If run inside QGIS, add the final maps to the open project as well.
    add_final_rasters_to_qgis_project(output_dir)
    print(f"OUTPUT_DIR {output_dir}")
    print("Final GeoTIFFs and difference rasters can be opened in ArcGIS Pro or QGIS.")
    vector_db = None
    birch_source = None


# Set up command-line options and launch the model with the selected settings.
def main() -> None:
    """Read command-line options and start the model with resolved file paths."""
    parser = argparse.ArgumentParser(
        description="Run the Chaga suitability model using GDAL/OGR and NumPy."
    )
    parser.add_argument(
        "--gdb",
        type=Path,
        default=GEODATABASE,
        help="Input File Geodatabase (default: repository Chaga_Mushroom.gdb).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Folder for GeoTIFF outputs (default: repository outputs_gdal).",
    )
    parser.add_argument(
        "--overlay",
        default="AND",
        choices=["AND", "OR", "PRODUCT", "SUM", "GAMMA"],
        help="Final ecological fuzzy overlay (matches the ModelBuilder parameter).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.9,
        help="Gamma value; used only when --overlay GAMMA.",
    )
    # Parse user options, make paths absolute, and pass them to the model workflow.
    args = parser.parse_args()
    run(args.output_dir.resolve(), args.gdb.resolve(), args.overlay, args.gamma)


if __name__ == "__main__":
    main()
