"""Digital elevation model (DEM) handling.

The DEM is stored as a regular grid in the local ENU frame (metres):
    z[row, col], row 0 is the NORTH edge, col 0 is the WEST edge,
    east(col) = e0 + col*res,   north(row) = n0 - row*res.
"""
from __future__ import annotations

import glob
import os

import numpy as np
from scipy.ndimage import map_coordinates

from .geo import LocalFrame


def find_dem_tile_for_points(latitudes, longitudes, dem_dir: str) -> tuple[str | None, float]:
    """Find the geographic DEM tile that actually covers the most site positions.

    Filenames and approximate site-centroid tables are deliberately ignored: dataset
    coordinates are the source of truth. If multiple tiles cover the same fraction of
    positions, prefer the finer-resolution raster. Returns ``(path, coverage_fraction)``.
    """
    latitudes = np.asarray(latitudes, dtype=float).ravel()
    longitudes = np.asarray(longitudes, dtype=float).ravel()
    valid = np.isfinite(latitudes) & np.isfinite(longitudes)
    latitudes, longitudes = latitudes[valid], longitudes[valid]
    if not latitudes.size or not os.path.isdir(dem_dir):
        return None, 0.0

    try:
        import rasterio
    except ImportError as exc:
        raise ImportError("DEM auto-selection requires rasterio (pip install rasterio)") from exc

    best_path = None
    best_coverage = 0.0
    best_resolution = float("inf")
    for path in sorted(glob.glob(os.path.join(dem_dir, "**", "*.tif"), recursive=True)):
        try:
            with rasterio.open(path) as ds:
                if ds.crs is None or not ds.crs.is_geographic:
                    continue
                left, bottom, right, top = ds.bounds
                inside = ((longitudes >= left) & (longitudes <= right) &
                          (latitudes >= bottom) & (latitudes <= top))
                coverage = float(inside.mean())
                if coverage <= 0.0:
                    continue
                # Approximate pixel size in metres at the site's latitude. This is only
                # used as a tie-breaker after actual coordinate coverage.
                lat_scale = 111_320.0
                lon_scale = lat_scale * np.cos(np.radians(float(np.mean(latitudes))))
                resolution = min(abs(ds.transform.a) * lon_scale,
                                 abs(ds.transform.e) * lat_scale)
        except (OSError, rasterio.errors.RasterioError):
            continue

        if (coverage > best_coverage or
                (coverage == best_coverage and resolution < best_resolution)):
            best_path = path
            best_coverage = coverage
            best_resolution = resolution

    return best_path, best_coverage


class DEM:
    def __init__(self, z: np.ndarray, e0: float, n0: float, res: float):
        self.z = np.asarray(z, dtype=np.float64)
        self.e0 = float(e0)
        self.n0 = float(n0)
        self.res = float(res)

    @property
    def shape(self):
        return self.z.shape

    @property
    def bounds(self):
        """(e_min, n_min, e_max, n_max) of the valid interpolation area."""
        rows, cols = self.z.shape
        return (self.e0, self.n0 - (rows - 1) * self.res,
                self.e0 + (cols - 1) * self.res, self.n0)

    def height(self, e, n):
        """Bilinear terrain height at (e, n). NaN outside the grid. Any array shape."""
        e = np.asarray(e, dtype=float)
        n = np.asarray(n, dtype=float)
        col = (e - self.e0) / self.res
        row = (self.n0 - n) / self.res
        out = map_coordinates(self.z, [row.ravel(), col.ravel()], order=1,
                              mode="constant", cval=np.nan)
        return out.reshape(e.shape)

    def local_relief(self, e, n, half_window_m: float = 500.0) -> float:
        """Standard deviation of terrain height in a square window - a simple
        'is there anything to match against here?' indicator."""
        r = int(half_window_m / self.res)
        c_col = int(round((e - self.e0) / self.res))
        c_row = int(round((self.n0 - n) / self.res))
        win = self.z[max(0, c_row - r): c_row + r + 1, max(0, c_col - r): c_col + r + 1]
        return float(np.nanstd(win)) if win.size else float("nan")

    @classmethod
    def from_geotiff(cls, path: str, frame: LocalFrame, res: float = 30.0,
                     extent_m: float | None = None) -> "DEM":
        """Load a lat/lon (EPSG:4326-style) GeoTIFF and resample it onto an ENU grid.

        Works for Copernicus GLO-30, SRTM, ALOS etc. downloaded in geographic
        coordinates. Requires `rasterio` (pip install gdnav[geo]).

        extent_m: keep only +/- this many metres around the frame origin. A full 1-degree
        Copernicus tile is ~100 km wide; cropping keeps memory small.
        """
        import rasterio  # imported lazily so the rest of the package has no hard dependency

        with rasterio.open(path) as ds:
            if ds.crs is None or not ds.crs.is_geographic:
                raise NotImplementedError(
                    "Only geographic (lat/lon) GeoTIFFs are supported; reproject with "
                    "`gdalwarp -t_srs EPSG:4326` first.")
            arr = ds.read(1).astype(np.float64)
            if ds.nodata is not None:
                arr[arr == ds.nodata] = np.nan
            inv = ~ds.transform
            left, bottom, right, top = ds.bounds

        e_min, n_min = frame.to_enu(bottom, left)
        e_max, n_max = frame.to_enu(top, right)
        if extent_m is not None:
            e_min, e_max = max(e_min, -extent_m), min(e_max, extent_m)
            n_min, n_max = max(n_min, -extent_m), min(n_max, extent_m)
        cols = int(np.floor((e_max - e_min) / res)) + 1
        rows = int(np.floor((n_max - n_min) / res)) + 1
        e = e_min + np.arange(cols) * res
        n = n_max - np.arange(rows) * res
        E, N = np.meshgrid(e, n)
        lat, lon = frame.to_latlon(E, N)
        # affine maps (lon, lat) -> continuous (col, row) where integer + 0.5 is a pixel CENTRE;
        # our arrays are indexed by pixel centre, hence the -0.5.
        src_col = inv.a * lon + inv.b * lat + inv.c - 0.5
        src_row = inv.d * lon + inv.e * lat + inv.f - 0.5
        z = map_coordinates(arr, [np.asarray(src_row).ravel(), np.asarray(src_col).ravel()],
                            order=1, mode="constant", cval=np.nan).reshape(E.shape)
        return cls(z, e0=e_min, n0=n_max, res=res)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def synthetic_dem(size_m: float, res: float = 20.0, relief_m: float = 60.0,
                  beta: float = 2.4, flat_west_fraction: float = 0.0,
                  base_elevation: float = 300.0, seed: int = 0) -> DEM:
    """Fractal terrain by spectral synthesis (power spectrum ~ k^-beta).

    relief_m           standard deviation of terrain height in the rugged part
    flat_west_fraction 0..1: this fraction of the map (from the west) is almost
                       flat, with a smooth transition - useful for showing where
                       terrain matching is (un)available.
    """
    n = int(round(size_m / res))
    rng = np.random.default_rng(seed)
    spec = np.fft.fft2(rng.standard_normal((n, n)))
    kx = np.fft.fftfreq(n)
    k = np.hypot(kx[None, :], kx[:, None])
    k[0, 0] = 1.0
    spec *= k ** (-beta / 2.0)
    spec[0, 0] = 0.0
    z = np.fft.ifft2(spec).real
    z = (z - z.mean()) / z.std() * relief_m
    if flat_west_fraction > 0:
        frac = np.arange(n)[None, :] / n
        amp = 0.05 + 0.95 * _smoothstep((frac - flat_west_fraction) / 0.12)
        z = z * amp
    return DEM(z + base_elevation, e0=0.0, n0=size_m, res=res)


def perturb_dem(dem: DEM, seed: int = 0, corr_m: float = 300.0, std_m: float = 6.0,
                white_std_m: float = 2.0) -> DEM:
    """Copy of `dem` with a spatially correlated height error plus white noise.

    Use it as the ONBOARD map while the sensor simulation uses the unperturbed DEM, so
    the matcher is not scored on a map that is identical to the world (the 'inverse crime').
    """
    import cv2  # local import keeps module import light

    rng = np.random.default_rng(seed)
    rows, cols = dem.z.shape
    cell = max(2, int(round(corr_m / dem.res)))
    g = rng.standard_normal((rows // cell + 3, cols // cell + 3)).astype(np.float32)
    field = cv2.resize(g, (cols + 2 * cell, rows + 2 * cell), interpolation=cv2.INTER_CUBIC)[:rows, :cols]
    field = field / (field.std() + 1e-9) * std_m
    return DEM(dem.z + field + rng.normal(0.0, white_std_m, dem.z.shape), dem.e0, dem.n0, dem.res)
