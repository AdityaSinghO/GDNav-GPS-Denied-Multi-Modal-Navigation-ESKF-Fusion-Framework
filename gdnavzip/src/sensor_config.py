"""Sensor-configuration model for a nadir-looking Scene Aided Navigation camera.

Pure geometry and kinematics - no imaging data needed. Given a camera and a flight condition it answers:
  how big is a pixel on the ground (GSD) and how large is the footprint?
  how far does the image smear during the exposure?
  how much do consecutive frames overlap?
  how far can the INS drift between fixes, i.e. how big a search window must the matcher cover?
  how does the photo's resolution compare with the reference map's?
and checks the result against design limits. The limits are parameters: `SanLimits` holds defaults that are
replaced by the thresholds MEASURED in `scripts/sensor_config_study.py` on real UAV-VisLoc photos.

The model is parametric in speed and altitude, so other air vehicles are a matter of entering their flight
envelope; it assumes a nadir camera with image 'up' along the flight direction and a flat scene.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

G = 9.81


@dataclass
class CameraSpec:
    name: str
    width_px: int
    height_px: int
    fov_h_deg: float          # horizontal field of view (across track)
    frame_rate_hz: float
    exposure_s: float         # per-frame exposure time
    band: str = "EO"          # 'EO' (visible) or 'IR' - informational; the IR rows are model-only


@dataclass
class VehicleSpec:
    name: str
    speed_mps: float
    agl_m: float              # height above ground


@dataclass
class SanLimits:
    """Design limits. Defaults are placeholders until replaced by measured values (see the study script)."""
    max_blur_m: float = 1.0             # smear during exposure, metres on the ground (what the matcher sees at map scale)
    min_overlap: float = 0.5            # along-track overlap between consecutive frames
    max_gsd_ratio: float = 8.0          # photo GSD / matching-map GSD above which matching degrades (used if max_gsd_m is None)
    max_gsd_m: float | None = None      # coarsest photo GSD [m] that still matches (measured; absolute, independent of map)
    min_gsd_ratio: float = 0.5          # (photo GSD / map GSD) below which the extra detail is wasted (informational)
    min_footprint_m: float = 150.0      # smallest ground footprint that still holds enough scene
    max_search_radius_m: float = 300.0  # largest INS uncertainty the matcher can search (GPU-memory bound)
    notes: dict = field(default_factory=dict)


def geometry(cam: CameraSpec, veh: VehicleSpec) -> dict:
    """Ground geometry of a nadir camera over flat ground."""
    gsd = 2.0 * veh.agl_m * np.tan(np.radians(cam.fov_h_deg) / 2.0) / cam.width_px
    fw, fh = gsd * cam.width_px, gsd * cam.height_px
    blur_m = veh.speed_mps * cam.exposure_s
    blur = blur_m / gsd
    spacing = veh.speed_mps / cam.frame_rate_hz
    overlap = max(0.0, 1.0 - spacing / fh)
    return dict(gsd_m=float(gsd), footprint_across_m=float(fw), footprint_along_m=float(fh), blur_px=float(blur),
                blur_m=float(blur_m),
                frame_spacing_m=float(spacing), overlap_along=float(overlap),
                time_between_frames_s=float(1.0 / cam.frame_rate_hz))


def ins_drift_m(seconds: float, bias_mg: float, k_sigma: float = 3.0) -> float:
    """k-sigma position error of an INS with an uncorrected accelerometer bias, after `seconds` (0.5 b t^2)."""
    return float(k_sigma * 0.5 * bias_mg * 1e-3 * G * seconds ** 2)


def seconds_until_drift(radius_m: float, bias_mg: float, k_sigma: float = 3.0) -> float:
    """How long an INS can run uncorrected before its k-sigma error exceeds the matcher's search radius."""
    return float(np.sqrt(2.0 * radius_m / (k_sigma * bias_mg * 1e-3 * G)))


def check(cam: CameraSpec, veh: VehicleSpec, map_gsd_m: float, bias_mg: float = 5.0, limits: SanLimits | None = None) -> dict:
    """Geometry plus pass/fail against the design limits."""
    lim = limits or SanLimits()
    g = geometry(cam, veh)
    ratio = g["gsd_m"] / map_gsd_m
    max_gap = seconds_until_drift(lim.max_search_radius_m, bias_mg)
    out = dict(g, gsd_ratio=float(ratio), max_gap_between_fixes_s=max_gap)
    out["ok_blur"] = g["blur_m"] <= lim.max_blur_m
    out["ok_overlap"] = g["overlap_along"] >= lim.min_overlap
    out["ok_resolution"] = (g["gsd_m"] <= lim.max_gsd_m) if lim.max_gsd_m else (ratio <= lim.max_gsd_ratio)   # too coarse fails ...
    out["oversampled"] = ratio < lim.min_gsd_ratio              # ... finer than the map is only wasted detail (info)
    out["ok_footprint"] = min(g["footprint_across_m"], g["footprint_along_m"]) >= lim.min_footprint_m
    out["ok_rate"] = g["time_between_frames_s"] <= max_gap
    out["ok_all"] = all(out[k] for k in ("ok_blur", "ok_overlap", "ok_resolution", "ok_footprint", "ok_rate"))
    return out


def design_table(cameras, vehicles, map_gsd_m: float, bias_mg: float = 5.0, limits: SanLimits | None = None) -> list:
    """Rows (one per camera x vehicle) for a report table."""
    rows = []
    for veh in vehicles:
        for cam in cameras:
            r = check(cam, veh, map_gsd_m, bias_mg, limits)
            rows.append(dict(vehicle=veh.name, camera=cam.name, band=cam.band, speed_mps=veh.speed_mps,
                             agl_m=veh.agl_m, **r))
    return rows


# Reference cameras and UAV flight conditions used in the report (all are assumptions to be replaced by real specs).
REFERENCE_CAMERAS = [
    CameraSpec("EO 1280x960, 60 deg", 1280, 960, 60.0, 5.0, 1 / 1000),
    CameraSpec("EO 1920x1080, 60 deg", 1920, 1080, 60.0, 10.0, 1 / 1000),
    CameraSpec("EO 3976x2652, 60 deg (VisLoc class)", 3976, 2652, 60.0, 0.3, 1 / 1000),
    CameraSpec("IR 640x512, 30 deg", 640, 512, 30.0, 30.0, 1 / 500, band="IR"),
]
REFERENCE_UAVS = [
    VehicleSpec("Small tactical UAV (VisLoc-like)", 20.0, 400.0),
    VehicleSpec("Fast fixed-wing UAV, low", 35.0, 150.0),
    VehicleSpec("Medium-altitude UAV", 55.0, 800.0),
]


def limits_from_json(path: str, level: str = "strict") -> SanLimits:
    """SanLimits with the thresholds measured by scripts/sensor_config_study.py.

    level: 'strict' = last tested level that kept >= 80% of the baseline's successes, 'lenient' = >= 50%.
    Limits the study could not measure keep their placeholder defaults (listed in lim.notes['placeholders'])."""
    import json
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    src = d.get(level, d)                       # older files had the limits at the top level
    lim = SanLimits()
    measured = []
    for key in ("max_blur_m", "min_footprint_m", "max_gsd_ratio", "max_gsd_m"):
        if key in src:
            setattr(lim, key, float(src[key]))
            measured.append(key)
    lim.notes = {k: v for k, v in d.items() if k in ("note", "baseline_success", "map_gsd_m", "best_photo_downscale")}
    lim.notes["level"] = level
    lim.notes["placeholders"] = [k for k in ("max_blur_m", "min_footprint_m", "max_gsd_m") if k not in measured]
    return lim
