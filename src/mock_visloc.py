"""Build a small FAKE site in the exact UAV-VisLoc folder layout, for tests and for trying the
scripts without the real 16 GB download.

The fake site deliberately uses an UNKNOWN-to-the-loader yaw convention (a sign flip plus an
offset in Phi1) and an unknown GSD, so the calibration step has something real to discover.
The photos come from a different-date version of the map, like the real dataset.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from .geo import LocalFrame
from .synth import appearance_variant, render_frame, synthetic_satellite_map
from .visloc import load_satellite_enu, tilt_displacement_en


def make_mock_site(root: str, site_id: str = "01", n_photos: int = 24, seed: int = 0,
                   yaw_sign: int = -1, yaw_offset_deg: float = 30.0, k_true: float = 5e-4,
                   height_m: float = 300.0, photo_size=(1600, 1200), extent_m: float = 1200.0,
                   gps_offset_m=(0.0, 0.0), tilt_std_deg: float = 0.0, gps_lag_fr=(0.0, 0.0),
                   flight: bool = False, speed: float = 15.0):
    import rasterio
    from rasterio.transform import from_bounds

    rng = np.random.default_rng(seed)
    lat0, lon0 = 29.74, 115.98
    frame = LocalFrame(lat0, lon0)
    half = extent_m / 2.0
    lat_lo, lon_lo = frame.to_latlon(-half, -half)
    lat_hi, lon_hi = frame.to_latlon(half, half)
    W, H = 2400, 2000                                    # non-square pixels in metres on purpose
    base = cv2.resize(synthetic_satellite_map(W, seed=seed + 5), (W, H))
    site_dir = os.path.join(root, site_id)
    os.makedirs(os.path.join(site_dir, "drone"), exist_ok=True)
    tif = os.path.join(site_dir, f"satellite{site_id}.tif")
    with rasterio.open(tif, "w", driver="GTiff", height=H, width=W, count=3, dtype="uint8", crs="EPSG:4326",
                       transform=from_bounds(lon_lo, lat_lo, lon_hi, lat_hi, W, H)) as ds:
        for b in (1, 2, 3):
            ds.write(base, b)

    ref = load_satellite_enu(tif, frame, 1.0)
    seen = type(ref)(appearance_variant(ref.image, seed=seed + 9), ref.e0, ref.n0, ref.gsd)
    gsd_full = k_true * height_m
    rows = []
    truth_heading = []
    if flight:                                    # photos along a lawnmower track, one every 3 s, image up = course
        from .sim import fly_waypoints
        a_ = 0.3 * extent_m
        wps = [(-a_, -a_), (a_, -a_), (a_, -a_ / 3), (-a_, -a_ / 3), (-a_, a_ / 3), (a_, a_ / 3), (a_, a_), (-a_, a_)]
        ftruth = fly_waypoints(wps, speed=speed, dt=1.0, duration=3.0 * n_photos + 3)
    for i in range(1, n_photos + 1):
        if flight:
            e, n = ftruth.p[3 * i]
            psi = float(ftruth.heading[3 * i]) % (2 * np.pi)
        else:
            e, n = rng.uniform(-0.3 * extent_m, 0.3 * extent_m, 2)
            psi = rng.uniform(0, 2 * np.pi)
        img = render_frame(seen, e, n, psi, gsd_full, photo_size, noise_std=3.0, blur_sigma=0.8, rng=rng)
        name = f"{site_id}_{i:04d}.JPG"
        cv2.imwrite(os.path.join(site_dir, "drone", name), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        omega, kappa = rng.normal(0, tilt_std_deg, 2) if tilt_std_deg > 0 else (0.0, 0.0)
        # recorded position = the DRONE (ground point at the photo centre minus the tilt displacement) + GPS offset
        tl = tilt_displacement_en(height_m, omega, kappa, np.degrees(psi))
        # offset fixed in the PHOTO frame (like a GPS time lag x speed): it turns with the flight direction
        lag = gps_lag_fr[0] * np.array([np.sin(psi), np.cos(psi)]) + gps_lag_fr[1] * np.array([np.cos(psi), -np.sin(psi)])
        lat, lon = frame.to_latlon(e - tl[0] + gps_offset_m[0] - lag[0], n - tl[1] + gps_offset_m[1] - lag[1])
        psi_deg = np.degrees(psi)
        phi1 = ((psi_deg - yaw_offset_deg) / yaw_sign + 180.0) % 360.0 - 180.0
        phi2 = phi1 + 15.0 + rng.normal(0, 2.0)
        rows.append(f"{i},{name},2018-09-17T12:{44 + i // 20:02d}:{(3 * i) % 60:02d},{lat:.8f},{lon:.8f},"
                    f"{height_m + rng.normal(0, 0.5):.2f},{omega:.4f},{kappa:.4f},{phi1:.6f},{phi2:.6f}")
        truth_heading.append(psi_deg % 360.0)
    with open(os.path.join(site_dir, f"{site_id}.csv"), "w", encoding="utf-8") as f:
        f.write("num,filename,date,lat,lon,height,Omega,Kappa,Phi1,Phi2\n" + "\n".join(rows) + "\n")
    return dict(frame=frame, k_true=k_true, yaw_sign=yaw_sign, yaw_offset=yaw_offset_deg,
                heading=np.array(truth_heading), tif=tif, bounds=(lon_lo, lat_lo, lon_hi, lat_hi))
