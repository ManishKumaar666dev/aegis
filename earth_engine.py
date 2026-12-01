"""Flood polygons from Sentinel-1 SAR via Google Earth Engine (UNTESTED here - needs your EE project).

Setup once:  pip install earthengine-api && earthengine authenticate
Usage:       fetch_flood_polygons(bbox, ("2026-09-01", "2026-09-20"), ("2026-10-02", "2026-10-06"), "my-gcp-project")
The result is a GeoJSON dict accepted by `--flood-geojson`.
"""

from __future__ import annotations

WATER_THRESHOLD_DB = -16.0         # open water backscatter on smoothed Sentinel-1 VV
PERMANENT_WATER_OCCURRENCE = 80    # JRC occurrence %, above = permanent water (not flood)
MAX_FEATURES = 2000


def fetch_flood_polygons(bbox_west_south_east_north: tuple[float, float, float, float],
                         pre_event_dates: tuple[str, str], post_event_dates: tuple[str, str],
                         earth_engine_project: str) -> dict:
    """Fetch new-water flood polygons as a GeoJSON FeatureCollection from Sentinel-1 SAR."""
    import ee

    ee.Initialize(project=earth_engine_project)
    region = ee.Geometry.Rectangle(list(bbox_west_south_east_north))

    def median_backscatter(date_range: tuple[str, str]) -> ee.Image:
        collection = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(region)
                      .filterDate(*date_range).filter(ee.Filter.eq("instrumentMode", "IW"))
                      .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")).select("VV"))
        return collection.median().focal_median(50, "circle", "meters").clip(region)

    post_is_water = median_backscatter(post_event_dates).lt(WATER_THRESHOLD_DB)
    pre_is_water = median_backscatter(pre_event_dates).lt(WATER_THRESHOLD_DB)
    permanent_water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").gt(PERMANENT_WATER_OCCURRENCE)
    flood = post_is_water.And(pre_is_water.Not()).And(permanent_water.Not()).selfMask()
    vectors = flood.reduceToVectors(geometry=region, scale=30, geometryType="polygon",
                                    eightConnected=False, maxPixels=1_000_000_000).limit(MAX_FEATURES)
    return vectors.getInfo()
