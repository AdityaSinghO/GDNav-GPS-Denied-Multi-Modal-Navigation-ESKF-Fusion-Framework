import numpy as np
import pytest

from gdnav.dem import DEM, find_dem_tile_for_points, perturb_dem, synthetic_dem
from gdnav.geo import LocalFrame


def test_frame_roundtrip_and_scale():
    f = LocalFrame(31.0, 76.9)
    e, n = f.to_enu(31.01, 76.92)
    lat, lon = f.to_latlon(e, n)
    assert lat == pytest.approx(31.01, abs=1e-12) and lon == pytest.approx(76.92, abs=1e-12)
    # 0.001 deg of latitude is ~111 m
    _, n1 = f.to_enu(31.001, 76.9)
    assert n1 == pytest.approx(111.3, abs=1.0)


def test_dem_bilinear_is_exact_on_a_plane():
    res, n = 20.0, 100
    cols, rows = np.meshgrid(np.arange(n), np.arange(n))
    e0, n0 = 100.0, 5000.0
    z = 0.5 * (e0 + cols * res) + 0.2 * (n0 - rows * res)
    dem = DEM(z, e0, n0, res)
    rng = np.random.default_rng(0)
    e = rng.uniform(e0 + 50, e0 + 1900, 50)
    nn = rng.uniform(n0 - 1900, n0 - 50, 50)
    assert np.allclose(dem.height(e, nn), 0.5 * e + 0.2 * nn, atol=1e-6)


def test_dem_nan_outside():
    dem = synthetic_dem(2000, 20.0, seed=0)
    assert np.isnan(dem.height(-500.0, 100.0))
    assert np.isnan(dem.height(100.0, 5000.0))
    assert np.isfinite(dem.height(1000.0, 1000.0))


def test_synthetic_dem_relief_and_flat_zone():
    dem = synthetic_dem(6000, 20.0, relief_m=60.0, flat_west_fraction=0.4, seed=2)
    west = dem.z[:, : int(0.3 * dem.z.shape[1])].std()
    east = dem.z[:, int(0.6 * dem.z.shape[1]):].std()
    assert west < 0.25 * east


def test_perturb_dem_error_size():
    dem = synthetic_dem(4000, 20.0, seed=3)
    err = perturb_dem(dem, seed=4, std_m=6.0, white_std_m=2.0).z - dem.z
    assert 5.0 < err.std() < 8.0


def test_geotiff_roundtrip(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    lat0, lon0 = 31.0, 76.9
    d = 1.0 / 3600.0  # 1 arc-second
    h, w = 400, 400
    lons = lon0 + np.arange(w) * d
    lats = lat0 + 0.1 - np.arange(h) * d
    LON, LAT = np.meshgrid(lons, lats)
    z = 100.0 + 5000.0 * (LON - lon0) + 3000.0 * (LAT - lat0)
    path = str(tmp_path / "dem.tif")
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=1, dtype="float64",
                       crs="EPSG:4326", transform=from_origin(lon0 - d / 2, lat0 + 0.1 + d / 2, d, d)) as ds:
        ds.write(z, 1)
    frame = LocalFrame(lat0 + 0.05, lon0 + 0.05)
    dem = DEM.from_geotiff(path, frame, res=30.0)
    e, n = 200.0, -300.0
    lat, lon = frame.to_latlon(e, n)
    expected = 100.0 + 5000.0 * (lon - lon0) + 3000.0 * (lat - lat0)
    assert float(dem.height(e, n)) == pytest.approx(float(expected), abs=0.05)


def test_geotiff_extent_crop(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    lat0, lon0, d = 31.0, 76.9, 1.0 / 3600.0
    h = w = 600
    z = np.add.outer(np.arange(h) * 1.0, np.arange(w) * 2.0)
    path = str(tmp_path / "dem.tif")
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=1, dtype="float64", crs="EPSG:4326",
                       transform=from_origin(lon0, lat0 + h * d, d, d)) as ds:
        ds.write(z, 1)
    frame = LocalFrame(lat0 + h * d / 2, lon0 + w * d / 2)
    full = DEM.from_geotiff(path, frame, res=30.0)
    crop = DEM.from_geotiff(path, frame, res=30.0, extent_m=2000.0)
    assert crop.z.size < full.z.size and crop.z.shape[0] <= 2 * 2000 / 30 + 2
    assert float(crop.height(0.0, 0.0)) == pytest.approx(float(full.height(0.0, 0.0)), abs=1e-6)


def test_dem_auto_selection_uses_actual_coordinates_not_filename(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    # This file's name resembles the old, incorrect site-02 mapping. Its bounds do not
    # cover the test position; a differently named tile does.
    for name, west, north, pixel_size in [
        ("Copernicus_N28_E113.tif", 113.0, 29.0, 0.0003),
        ("terrain_actual_site.tif", 116.0, 30.0, 0.002),
    ]:
        path = tmp_path / name
        with rasterio.open(path, "w", driver="GTiff", height=100, width=100, count=1,
                           dtype="float32", crs="EPSG:4326",
                           transform=from_origin(west, north, pixel_size, pixel_size)) as ds:
            ds.write(np.ones((100, 100), dtype=np.float32), 1)

    path, coverage = find_dem_tile_for_points([29.82, 29.83], [116.05, 116.06], str(tmp_path))
    assert path is not None
    assert path.endswith("terrain_actual_site.tif")
    assert coverage == pytest.approx(1.0)
