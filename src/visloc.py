"""Loader for the UAV-VisLoc dataset (https://github.com/IntelliSensing/UAV-VisLoc).

Layout (verified against the dataset's README and a real directory report):

    <root>/<NN>/drone/<NN>_0001.JPG ...      drone photos (e.g. 3976 x 2652)
    <root>/<NN>/<NN>.csv                     num,filename,date,lat,lon,height,Omega,Kappa,Phi1,Phi2
    <root>/<NN>/satellite<NN>.tif            satellite map, 3-band uint8, EPSG:4326 (lat/lon)

lat/lon in the CSV is the photo CENTRE. Omega = pitch, Kappa = roll, Phi1/Phi2 = yaw
(Phi1 is the more trusted one). The yaw CONVENTION is not documented, so `visloc_eval.calibrate`
works it out from the data instead of assuming it.

Everything is converted to a local East-North metre frame so it plugs straight into the
existing SAN code (`ReferenceMap`, `SceneLocalizer`).
"""
from __future__ import annotations

import csv
import glob
import hashlib
import os
import zipfile
from dataclasses import dataclass
from datetime import datetime

import cv2
import numpy as np

from .geo import LocalFrame
from .san import ReferenceMap


@dataclass
class Site:
    site_id: str
    frame: LocalFrame
    ref: ReferenceMap            # north-up satellite map, square pixels (metres) in the ENU frame
    paths: list                  # drone photo paths
    pos: np.ndarray              # (N,2) photo-centre positions, ENU metres
    height: np.ndarray           # (N,) metres, as recorded in the CSV
    phi1: np.ndarray             # (N,) degrees
    phi2: np.ndarray             # (N,) degrees
    course: np.ndarray           # (N,) degrees clockwise from north, from the track itself
    t: np.ndarray                # (N,) seconds since the first photo
    ground: np.ndarray | None = None   # (N,) terrain elevation under each photo [m], from a DEM
    agl_mode: str = "dem"              # 'dem': height - terrain (floored) | 'const': one robust median for all photos
    pitch: np.ndarray | None = None    # (N,) Omega, degrees (README: pitch)
    roll: np.ndarray | None = None     # (N,) Kappa, degrees (README: roll)

    def __len__(self):
        return len(self.paths)

    def agl(self) -> np.ndarray:
        """Height above ground. The CSV 'height' looks like altitude above SEA LEVEL (e.g. 2300 m
        at the Yunnan site), which is NOT what sets the photo scale. Without a DEM this falls back
        to the raw value (fine near sea level, wrong on high ground)."""
        if self.ground is None:
            return self.height
        # clamp: against the DEM some photos (e.g. at Zhuxi) come out at ~0 or even negative height above ground, which
        # cannot be real; a floor keeps the photo-scale guess finite (the calibration measures the true scale anyway)
        raw = self.height - self.ground
        if self.agl_mode == "const":
            # use when height-above-ground from the DEM is erratic (e.g. Zhuxi): one typical value for every photo
            good = raw[raw > 30.0]
            return np.full_like(raw, float(np.median(good)) if good.size else float(np.median(self.height)))
        return np.maximum(raw, 30.0)

    def tilt_disp(self, i: int, heading_deg: float) -> np.ndarray:
        """Ground-point displacement caused by camera tilt for photo i (zeros if the CSV has no attitude)."""
        if self.pitch is None or self.roll is None:
            return np.zeros(2)
        return tilt_displacement_en(self.agl()[i], self.pitch[i], self.roll[i], heading_deg)


def tilt_displacement_en(height, omega_deg, kappa_deg, heading_deg):
    """(east, north) displacement of the ground point at the photo centre relative to the RECORDED position.

    Measured on UAV-VisLoc sites 01 and 03 (r up to 0.9, slopes +-1.0): the recorded lat/lon behaves like the
    drone's own position, and the photo centre is displaced by  height x tan(tilt)  in the direction the camera
    leans, with
        forward = +H tan(Kappa),    right = -H tan(Omega)
    (the README calls Omega pitch and Kappa roll; the data says the opposite roles). heading is the photo's
    'up' direction, degrees clockwise from north.
    """
    h = np.asarray(height, dtype=float)
    fwd = h * np.tan(np.radians(np.nan_to_num(np.asarray(kappa_deg, dtype=float))))
    right = -h * np.tan(np.radians(np.nan_to_num(np.asarray(omega_deg, dtype=float))))
    psi = np.radians(np.asarray(heading_deg, dtype=float))
    return np.stack([fwd * np.sin(psi) + right * np.cos(psi), fwd * np.cos(psi) - right * np.sin(psi)], axis=-1)


def choose_agl_mode(raw_agl: np.ndarray) -> str:
    """'const' when height-above-ground from the DEM is erratic (a real drone flies at roughly constant height above
    ground; e.g. Zhuxi gives -6 .. 343 m), otherwise 'dem'."""
    raw = np.asarray(raw_agl, dtype=float)
    med = float(np.median(raw))
    erratic = (raw < 50.0).mean() > 0.02 or med <= 50.0 or float(np.std(raw)) / med > 0.3
    return "const" if erratic else "dem"


def attach_dem(site: Site, dem) -> Site:
    """Fill `site.ground` from a DEM (photos outside the DEM keep the median of the others)."""
    g = dem.height(site.pos[:, 0], site.pos[:, 1])
    if not np.isfinite(g).any():
        raise ValueError("DEM does not cover this site")
    g = np.where(np.isfinite(g), g, np.nanmedian(g))
    site.ground = g
    return site


def find_site_files(root: str, site_id: str):
    d = os.path.join(root, site_id)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"site folder not found: {d}")
    csv_path = os.path.join(d, f"{site_id}.csv")
    if not os.path.exists(csv_path):
        cands = glob.glob(os.path.join(d, "*.csv"))
        if not cands:
            raise FileNotFoundError(f"no CSV in {d}")
        csv_path = cands[0]
    tifs = sorted(glob.glob(os.path.join(d, "*.tif*")))
    if not tifs:
        raise FileNotFoundError(f"no satellite .tif in {d}")
    # Keep the original string return for single-tile sites; multiple adjacent
    # tiles are mosaicked by load_satellite_enu.
    tif_paths = tifs[0] if len(tifs) == 1 else tifs
    return csv_path, tif_paths, os.path.join(d, "drone")


def read_site_csv(path: str):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    need = {"filename", "date", "lat", "lon", "height"}   # Phi1/Phi2 are missing in some sites (e.g. 07)
    missing = need - set(rows[0].keys())
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}; found {list(rows[0].keys())}")
    t0 = None
    t = []
    for r in rows:
        ts = datetime.fromisoformat(r["date"].strip()).timestamp()
        t0 = ts if t0 is None else t0
        t.append(ts - t0)
    col = lambda k: np.array([float(r[k]) if r.get(k, "") not in ("", None) else np.nan for r in rows])  # noqa: E731
    return dict(filename=[r["filename"].strip() for r in rows], lat=col("lat"), lon=col("lon"),
                height=col("height"), phi1=col("Phi1"), phi2=col("Phi2"), t=np.array(t),
                omega=col("Omega"), kappa=col("Kappa"))
    # note: col() returns all-NaN arrays for columns that do not exist


def load_satellite_enu(tif_path: str | list[str], frame: LocalFrame, gsd: float, bounds=None) -> ReferenceMap:
    """Read a georeferenced (lat/lon) satellite GeoTIFF as a north-up grayscale map with
    SQUARE pixels of `gsd` metres in the local ENU frame.

    The big TIFs (up to a few GB) are read decimated, never in full. The map's own geotransform
    is used, so non-square pixels in metres (a degree of longitude is shorter than a degree of
    latitude) are handled correctly.
    """
    if isinstance(tif_path, (list, tuple)):
        if len(tif_path) == 1:
            tif_path = tif_path[0]
        else:
            return _load_satellite_mosaic_enu(list(tif_path), frame, gsd)

    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(tif_path) as ds:
        if ds.crs is None or not ds.crs.is_geographic:
            raise NotImplementedError(f"{tif_path}: expected a lat/lon (EPSG:4326) GeoTIFF, got {ds.crs}")
        left, bottom, right, top = ds.bounds
        e_min, n_min = frame.to_enu(bottom, left)
        e_max, n_max = frame.to_enu(top, right)
        src_px_x = (e_max - e_min) / ds.width
        src_px_y = (n_max - n_min) / ds.height
        # decimate to ~1.5x finer than the target, then resample exactly
        f = max(1, int(gsd / max(src_px_x, src_px_y) / 1.5))
        h, w = max(1, ds.height // f), max(1, ds.width // f)
        data = ds.read(out_shape=(ds.count, h, w), resampling=Resampling.average)
    if data.shape[0] >= 3:
        gray = (0.114 * data[2] + 0.587 * data[1] + 0.299 * data[0])
    else:
        gray = data[0].astype(np.float32)
    gray = np.clip(gray, 0, 255).astype(np.uint8)

    cols = int(np.floor((e_max - e_min) / gsd))
    rows = int(np.floor((n_max - n_min) / gsd))
    # destination pixel (c, r) centre -> east = e_min + (c+.5)gsd, north = n_max - (r+.5)gsd
    # source pixel coordinate (continuous, centre-indexed) is linear in east/north:
    sx = (gsd / (e_max - e_min)) * w
    sy = (gsd / (n_max - n_min)) * h
    tx = 0.5 * sx - 0.5
    ty = 0.5 * sy - 0.5
    M = np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float64)
    out = cv2.warpAffine(gray, M, (cols, rows), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return ReferenceMap(out, e_min + 0.5 * gsd, n_max - 0.5 * gsd, gsd)


def _load_satellite_mosaic_enu(paths: list[str], frame: LocalFrame, gsd: float) -> ReferenceMap:
    """Resample several geographic satellite tiles directly into one ENU mosaic.

    Tiles are read decimated to the requested map resolution, avoiding a full-resolution
    multi-gigabyte intermediate mosaic. Gaps remain zero-valued; the caller can inspect
    the returned map bounds against the photo track before localization.
    """
    import rasterio
    from rasterio.enums import Resampling

    tiles = []
    for path in paths:
        with rasterio.open(path) as ds:
            if ds.crs is None or not ds.crs.is_geographic:
                raise NotImplementedError(f"{path}: expected a geographic (lat/lon) GeoTIFF, got {ds.crs}")
            left, bottom, right, top = ds.bounds
            corner_lat = np.array([bottom, bottom, top, top], dtype=float)
            corner_lon = np.array([left, right, left, right], dtype=float)
            e, n = frame.to_enu(corner_lat, corner_lon)
            e_min, e_max = float(np.min(e)), float(np.max(e))
            n_min, n_max = float(np.min(n)), float(np.max(n))
            if e_max <= e_min or n_max <= n_min:
                continue
            tiles.append((path, e_min, n_min, e_max, n_max, ds.width, ds.height,
                          ds.count, ds.transform))

    if not tiles:
        raise ValueError("satellite mosaic has no valid geographic tiles")

    e_min = min(t[1] for t in tiles)
    n_min = min(t[2] for t in tiles)
    e_max = max(t[3] for t in tiles)
    n_max = max(t[4] for t in tiles)
    cols = int(np.floor((e_max - e_min) / gsd))
    rows = int(np.floor((n_max - n_min) / gsd))
    if rows < 1 or cols < 1:
        raise ValueError("satellite mosaic has empty extent after resampling")

    mosaic = np.zeros((rows, cols), dtype=np.uint8)
    for path, te_min, tn_min, te_max, tn_max, src_w, src_h, count, transform in tiles:
        tile_col0 = max(0, int(np.floor((te_min - e_min) / gsd)))
        tile_row0 = max(0, int(np.floor((n_max - tn_max) / gsd)))
        tile_col1 = min(cols, int(np.ceil((te_max - e_min) / gsd)))
        tile_row1 = min(rows, int(np.ceil((n_max - tn_min) / gsd)))
        tile_cols, tile_rows = tile_col1 - tile_col0, tile_row1 - tile_row0
        if tile_cols <= 0 or tile_rows <= 0:
            continue

        # Read each source tile only when needed and decimate to approximately the
        # target map resolution. Avoid constructing a full-resolution multi-GB mosaic.
        tile_center_lat = frame.lat0
        src_px_x = abs(transform.a) * 111_320.0 * np.cos(np.radians(tile_center_lat))
        src_px_y = abs(transform.e) * 111_320.0
        factor = max(1, int(np.ceil(gsd / max(src_px_x, src_px_y))))
        out_h, out_w = max(1, src_h // factor), max(1, src_w // factor)
        with rasterio.open(path) as ds:
            data = ds.read(out_shape=(count, out_h, out_w), resampling=Resampling.average)
        if data.shape[0] >= 3:
            gray = (0.114 * data[2].astype(np.float32) +
                    0.587 * data[1].astype(np.float32) +
                    0.299 * data[0].astype(np.float32))
        else:
            gray = data[0]
        gray = np.clip(gray, 0, 255).astype(np.uint8)
        h, w = gray.shape

        # Map source pixel centres to ReferenceMap's ENU pixel-centre coordinates.
        sx, sy = (te_max - te_min) / w / gsd, (tn_max - tn_min) / h / gsd
        tx = (te_min - e_min) / gsd - tile_col0 + 0.5 * sx - 0.5
        ty = (n_max - tn_max) / gsd - tile_row0 + 0.5 * sy - 0.5
        affine = np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float64)
        warped = cv2.warpAffine(gray, affine, (tile_cols, tile_rows), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        coverage = cv2.warpAffine(np.full((h, w), 255, dtype=np.uint8), affine,
                                  (tile_cols, tile_rows),
                                  flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=0) > 0
        region = mosaic[tile_row0:tile_row1, tile_col0:tile_col1]
        region[coverage] = warped[coverage]

    return ReferenceMap(mosaic, e_min + 0.5 * gsd, n_max - 0.5 * gsd, gsd)


def load_site(root: str, site_id: str, map_gsd: float = 1.0, cache_dir: str | None = None,
              reference_map: str | list[str] | None = None) -> Site:
    """cache_dir: keep the resampled map there (reading + resampling a multi-GB TIF takes minutes)."""
    csv_path, site_tif_path, drone_dir = find_site_files(root, site_id)
    tif_path = reference_map if reference_map is not None else site_tif_path
    if reference_map is not None:
        ref_paths = [reference_map] if isinstance(reference_map, str) else list(reference_map)
        missing = [path for path in ref_paths if not os.path.isfile(path)]
        if missing:
            raise FileNotFoundError(f"custom reference map file(s) not found: {missing}")
    d = read_site_csv(csv_path)
    # frame centred on the photos' centroid
    frame = LocalFrame(float(np.mean(d["lat"])), float(np.mean(d["lon"])))
    e, n = frame.to_enu(d["lat"], d["lon"])
    pos = np.stack([e, n], axis=1)
    ref = None
    cache = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        mosaic_tag = "_mosaic" if isinstance(tif_path, (list, tuple)) else ""
        if reference_map is not None:
            custom_paths = [reference_map] if isinstance(reference_map, str) else list(reference_map)
            signature_items = []
            for path in custom_paths:
                try:
                    st = os.stat(path)
                    signature_items.append(f"{os.path.abspath(path)}:{st.st_size}:{st.st_mtime_ns}")
                except OSError:
                    signature_items.append(os.path.abspath(path))
            digest = hashlib.sha1("|".join(signature_items).encode("utf-8")).hexdigest()[:10]
            mosaic_tag += f"_custom_{digest}"
        cache = os.path.join(cache_dir, f"site{site_id}_gsd{map_gsd}{mosaic_tag}.npz")
        if os.path.exists(cache):
            try:
                with np.load(cache) as z:
                    cache_matches = (abs(float(z["lat0"]) - frame.lat0) < 1e-9 and
                                     abs(float(z["lon0"]) - frame.lon0) < 1e-9 and
                                     abs(float(z["gsd"]) - map_gsd) < 1e-9)
                    if cache_matches:
                        image = z["img"]
                        if image.ndim == 2 and image.size > 0:
                            ref = ReferenceMap(image, float(z["e0"]), float(z["n0"]), float(z["gsd"]))
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                print(f"WARNING: ignoring invalid map cache {cache}: {exc}")
    if ref is None:
        ref = load_satellite_enu(tif_path, frame, map_gsd)
        if cache:
            temp_cache = f"{cache}.{os.getpid()}.tmp.npz"
            try:
                np.savez(temp_cache, img=ref.image, e0=ref.e0, n0=ref.n0, gsd=ref.gsd,
                         lat0=frame.lat0, lon0=frame.lon0)
                os.replace(temp_cache, cache)
            finally:
                if os.path.exists(temp_cache):
                    os.remove(temp_cache)
    # course from the track (central differences, tolerant of the ends)
    dp = np.gradient(pos, axis=0)
    course = (np.degrees(np.arctan2(dp[:, 0], dp[:, 1])) + 360.0) % 360.0
    paths = [os.path.join(drone_dir, fn) for fn in d["filename"]]
    return Site(site_id, frame, ref, paths, pos, d["height"], d["phi1"], d["phi2"], course, d["t"],
                pitch=d["omega"], roll=d["kappa"])


def read_drone_gray(path: str, reduce: int = 4) -> np.ndarray:
    """Drone photo as grayscale, decoded at 1/reduce size (fast; JPEG supports 2, 4, 8)."""
    flag = {1: cv2.IMREAD_GRAYSCALE, 2: cv2.IMREAD_REDUCED_GRAYSCALE_2,
            4: cv2.IMREAD_REDUCED_GRAYSCALE_4, 8: cv2.IMREAD_REDUCED_GRAYSCALE_8}[reduce]
    img = cv2.imread(path, flag)
    if img is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return img
