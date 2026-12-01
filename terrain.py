"""Terrain (DEM) access for terrain-aware georeferencing."""

from __future__ import annotations

from pathlib import Path


class FlatTerrain:
    """Constant-elevation ground (useful for tests and flat flood plains)."""

    def __init__(self, elevation_m: float = 0.0) -> None:
        self._elevation_m = elevation_m

    def elevation_m(self, latitude_deg: float, longitude_deg: float) -> float:
        """Return the constant terrain elevation in metres above sea level."""
        return self._elevation_m


class GeoTiffTerrain:
    """Elevation from a GeoTIFF DEM (SRTM, Copernicus GLO-30, ISRO CartoDEM). Needs `rasterio`."""

    def __init__(self, dem_path: Path) -> None:
        import rasterio

        self._dataset = rasterio.open(dem_path)
        self._band = self._dataset.read(1, masked=True)

    def elevation_m(self, latitude_deg: float, longitude_deg: float) -> float:
        """Sample DEM elevation (metres above sea level) at `(latitude_deg, longitude_deg)`."""
        row, column = self._dataset.index(longitude_deg, latitude_deg)
        row = min(max(row, 0), self._band.shape[0] - 1)       # clamp: stay valid at DEM borders
        column = min(max(column, 0), self._band.shape[1] - 1)
        value = self._band[row, column]
        return 0.0 if value is None or self._band.mask[row, column] else float(value)
