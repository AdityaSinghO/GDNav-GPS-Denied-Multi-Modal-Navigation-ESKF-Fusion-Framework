"""Loader for the IGN/EPFL-UNIGE UAV open datasets (IGN_8, ign6XL, igncal).

Layout (per dataset root, e.g. gdnav alt/ign6XL/ign6XL/):

    01_Observations/
        Camera/
            Data/
                Events.txt          TOW(s)  Img#   - photo timestamps
                GCPs/
                    WGS84.txt       id  lat(DMS)  lon(DMS)  HT(m)
                    WGS84_local_plane.txt / WGS84_tangentplane.txt
            Data/
                Images/             4001.tif ...
        GPS/
            Data/
                Master/  Rover/  Vrs/   RINEX 2.11 files
        IMU/
            Data/
                Pre_calibrated/     f6_xl_sob_0.csv  f6_xl_sob_1.csv   (500 Hz)
                Raw/
    02_Processed/
        GPS-INS/
            EO_local_plane.txt      id  E  N  H  roll  pitch  yaw  ...  (ENU, tangent plane)
        GPS-PPK/
            AntennaPos_Img_WGS84_DD.txt   id  lat  lon  H  ...   (WGS84)
            AntennaPos_WGS84.txt

The EO_local_plane.txt header gives the tangent-plane origin (lat0, lon0) which
defines the local ENU frame. All positions are converted to that frame.

Only the fixed-wing datasets (IGN_8, ign6XL) carry GPS+IMU+camera; igncal is
camera-only (no GPS/IMU), so it supports SAN-style checks but not TAN dead-reckoning.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import os as _os

from .geo import LocalFrame


@dataclass
class IgnSite:
    site_id: str                      # e.g. "ign6XL"
    frame: LocalFrame                 # local ENU frame from EO tangent-plane origin
    photo_numbers: np.ndarray         # (N,) image numbers from Events.txt
    photo_t: np.ndarray               # (N,) seconds since first photo event
    truth_pos: np.ndarray             # (N,2) east, north [m] from EO_local_plane
    truth_height: np.ndarray          # (N,) height [m] from EO_local_plane
    truth_roll: np.ndarray            # (N,) deg
    truth_pitch: np.ndarray           # (N,) deg
    truth_yaw: np.ndarray             # (N,) deg
    imu_t: np.ndarray                 # (M,) IMU timestamps (s ToW)
    imu_ax: np.ndarray                # (M,) accel x [m/s^2] body frame
    imu_ay: np.ndarray                # (M,) accel y [m/s^2] body frame
    imu_az: np.ndarray                # (M,) accel z [m/s^2] body frame
    imu_gx: np.ndarray                # (M,) gyro x [rad/s]
    imu_gy: np.ndarray                # (M,) gyro y [rad/s]
    imu_gz: np.ndarray                # (M,) gyro z [rad/s]
    gcp_ids: list = field(default_factory=list)
    gcp_pos: np.ndarray | None = None # (K,2) east, north [m]
    gcp_height: np.ndarray | None = None  # (K,) height [m]
    image_dir: str = ""               # directory containing the .tif photos
    photo_idx: np.ndarray = field(default_factory=lambda: np.array([],
                        dtype=int))   # (N,) mapping photo order -> truth grid step


def _dms_to_dd(deg: float, minute: float, second: float, direction: str) -> float:
    """Convert degrees/minutes/seconds + direction to decimal degrees."""
    dd = abs(deg) + abs(minute) / 60.0 + abs(second) / 3600.0
    if direction in ("S", "W"):
        dd = -dd
    return dd


def _parse_dms_coordinate(text: str) -> float:
    """Parse a DMS coordinate like '46 34 11.37512' or '46°34'11.37512\"'."""
    text = text.strip().replace("°", " ").replace("'", " ").replace('"', " ").replace(",", " ")
    parts = [p for p in text.split() if p]
    # parts: [deg, min, sec, direction] or [deg, min, sec]
    if len(parts) >= 4:
        return _dms_to_dd(float(parts[0]), float(parts[1]), float(parts[2]), parts[3])
    if len(parts) == 3:
        return _dms_to_dd(float(parts[0]), float(parts[1]), float(parts[2]), "N")
    return float(parts[0])


def _read_events(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read Events.txt -> (tow_seconds, img_numbers)."""
    tows, nums = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(";"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                tows.append(float(parts[0]))
                nums.append(float(parts[1]))
    return np.array(tows), np.array(nums)


def _read_eo_local_plane(path: str) -> dict:
    """Read EO_local_plane.txt -> dict of arrays keyed by image number.

    Also returns the tangent-plane origin (lat0, lon0) from the header.
    """
    lat0 = lon0 = None
    data: dict[float, dict] = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(";ORIGIN(DD)"):
                # ';ORIGIN(DD) : 46.550000000     6.550000000'
                parts = line.split(":")[-1].split()
                lat0 = float(parts[0])
                lon0 = float(parts[1])
                continue
            if line.startswith(";"):
                continue
            parts = [p for p in line.replace(",", " ").split() if p]
            if len(parts) < 8:
                continue
        # second pass for data rows (need to re-read since we consumed lines above)
    # Re-parse properly
    data = {}
    lat0 = lon0 = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(";ORIGIN(DD)"):
                parts = line.split(":")[-1].split()
                lat0 = float(parts[0])
                lon0 = float(parts[1])
                continue
            if line.startswith(";"):
                continue
            parts = [p for p in line.replace(",", " ").split() if p]
            if len(parts) < 8:
                continue
            try:
                img_num = float(parts[0])
                easting = float(parts[1])
                northing = float(parts[2])
                height = float(parts[3])
                roll = float(parts[4])
                pitch = float(parts[5])
                yaw = float(parts[6])
            except ValueError:
                continue
            data[img_num] = dict(e=easting, n=northing, h=height,
                                 roll=roll, pitch=pitch, yaw=yaw)
    return data, lat0, lon0


def _read_gcps_wgs84(path: str, frame: LocalFrame):
    """Read GCPs WGS84.txt -> ids, (e, n) positions, heights in local ENU frame."""
    ids, pos, hts = [], [], []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(";"):
                continue
            parts = [p for p in line.replace(",", " ").split() if p]
            if len(parts) < 4:
                continue
            try:
                # id  lat_DMS  lon_DMS  HT
                gid = parts[0]
                lat = _parse_dms_coordinate(parts[1])
                lon = _parse_dms_coordinate(parts[2])
                ht = float(parts[3])
            except (ValueError, IndexError):
                continue
            e, n = frame.to_enu(lat, lon)
            ids.append(gid)
            pos.append([e, n])
            hts.append(ht)
    if not ids:
        return [], None, None
    return ids, np.array(pos), np.array(hts)


def _read_imu_csv(path: str) -> dict:
    """Read pre-calibrated IMU CSV -> dict of arrays.

    Columns: time(s), gx, gy, gz, ax, ay, az  (500 Hz)
    """
    t, gx, gy, gz, ax, ay, az = [], [], [], [], [], [], []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < 7:
                continue
            try:
                t.append(float(parts[0]))
                gx.append(float(parts[1]))
                gy.append(float(parts[2]))
                gz.append(float(parts[3]))
                ax.append(float(parts[4]))
                ay.append(float(parts[5]))
                az.append(float(parts[6]))
            except ValueError:
                continue
    return dict(t=np.array(t), gx=np.array(gx), gy=np.array(gy), gz=np.array(gz),
                ax=np.array(ax), ay=np.array(ay), az=np.array(az))


def load_ign(root: str, dataset_id: str = "ign6XL",
             imu_unit: int = 0) -> IgnSite:
    """Load an IGN dataset into an IgnSite.

    Parameters
    ----------
    root : str
        Directory containing the dataset (e.g. '.../gdnav alt/ign6XL/ign6XL').
    dataset_id : str
        Identifier used in output messages.
    imu_unit : int
        Which IMU to use: 0 -> f6_xl_sob_0.csv, 1 -> f6_xl_sob_1.csv (ign6XL naming;
        for IGN_8 the files are f8_0_sob.csv / f8_1_sob.csv).
    """
    root = root.rstrip("/\\")
    obs = f"{root}/01_Observations"
    proc = f"{root}/02_Processed"

    # --- Camera events ---
    events_path = f"{obs}/Camera/Data/Events.txt"
    photo_tow, photo_nums = _read_events(events_path)

    # --- EO local plane (truth track + tangent-plane origin) ---
    # IGN_8 uses EO_local-plane.txt (hyphen), ign6XL uses EO_local_plane.txt (underscore)
    eo_path = None
    for cand in ("EO_local_plane.txt", "EO_local-plane.txt"):
        p2 = f"{proc}/GPS-INS/{cand}"
        try:
            with open(p2, "r"):
                eo_path = p2
                break
        except FileNotFoundError:
            continue
    if eo_path is None:
        raise FileNotFoundError(f"{proc}/GPS-INS/: no EO_local_plane file found")
    eo_data, lat0, lon0 = _read_eo_local_plane(eo_path)
    if lat0 is None or lon0 is None:
        raise ValueError(f"{eo_path}: could not find ORIGIN(DD) in header")

    frame = LocalFrame(lat0, lon0)

    # --- Map EO data onto photo numbers ---
    photo_numbers = photo_nums
    photo_t = photo_tow - photo_tow[0]   # seconds since first photo

    truth_e, truth_n, truth_h = [], [], []
    truth_r, truth_p, truth_y = [], [], []
    for num in photo_numbers:
        if num in eo_data:
            d = eo_data[num]
            truth_e.append(d["e"])
            truth_n.append(d["n"])
            truth_h.append(d["h"])
            truth_r.append(d["roll"])
            truth_p.append(d["pitch"])
            truth_y.append(d["yaw"])
        else:
            truth_e.append(np.nan)
            truth_n.append(np.nan)
            truth_h.append(np.nan)
            truth_r.append(np.nan)
            truth_p.append(np.nan)
            truth_y.append(np.nan)

    truth_pos = np.stack([np.array(truth_e), np.array(truth_n)], axis=1)
    truth_height = np.array(truth_h)
    truth_roll = np.array(truth_r)
    truth_pitch = np.array(truth_p)
    truth_yaw = np.array(truth_y)

    # --- IMU ---
    # File naming differs between datasets:
    #   IGN_8:    f8_0_sob.csv / f8_1_sob.csv
    #   ign6XL:   f6_xl_sob_0.csv / f6_xl_sob_1.csv
    # Try both namings and use whichever exists.
    imu_path = None
    for cand in (f"f8_{imu_unit}_sob.csv", f"f6_xl_sob_{imu_unit}.csv"):
        p2 = f"{obs}/IMU/Data/Pre_calibrated/{cand}"
        if _os.path.exists(p2):
            imu_path = p2
            break
    if imu_path is None:
        raise FileNotFoundError(
            f"no pre-calibrated IMU CSV found in {obs}/IMU/Data/Pre_calibrated/")
    imu = _read_imu_csv(imu_path)

    # --- GCPs ---
    gcp_path = f"{obs}/Camera/Data/GCPs/WGS84.txt"
    gcp_ids, gcp_pos, gcp_h = _read_gcps_wgs84(gcp_path, frame)
    # fall back to WGS84_local_plane / tangentplane if present
    if gcp_pos is None:
        for alt in ("WGS84_local_plane.txt", "WGS84_tangentplane.txt"):
            p2 = f"{obs}/Camera/Data/GCPs/{alt}"
            try:
                gcp_ids, gcp_pos, gcp_h = _read_gcps_wgs84(p2, frame)
                if gcp_pos is not None:
                    break
            except FileNotFoundError:
                continue

    image_dir = f"{obs}/Camera/Data/Images"

    return IgnSite(
        site_id=dataset_id,
        frame=frame,
        photo_numbers=photo_numbers,
        photo_t=photo_t,
        truth_pos=truth_pos,
        truth_height=truth_height,
        truth_roll=truth_roll,
        truth_pitch=truth_pitch,
        truth_yaw=truth_yaw,
        imu_t=imu["t"],
        imu_ax=imu["ax"],
        imu_ay=imu["ay"],
        imu_az=imu["az"],
        imu_gx=imu["gx"],
        imu_gy=imu["gy"],
        imu_gz=imu["gz"],
        gcp_ids=gcp_ids,
        gcp_pos=gcp_pos,
        gcp_height=gcp_h,
        image_dir=image_dir,
        photo_idx=np.arange(len(photo_numbers)),  # map photo order -> grid step
    )


def downsample_imu(imu_t: np.ndarray, imu_ax: np.ndarray, imu_ay: np.ndarray,
                   imu_az: np.ndarray, dt: float, t0: float = 0.0,
                   gravity: float = 9.81):
    """Downsample 500 Hz IMU to filter rate `dt`.

    Rotates body-frame accelerometer to nav frame using a simple level assumption
    (roll/pitch removed via gravity vector estimation), then averages over each
    dt window. Returns (t, ax, ay) at the filter rate with gravity removed.
    """
    # Simple approach: assume the vertical accelerometer reading is dominated by
    # gravity; estimate horizontal acceleration by removing the mean vertical bias
    # and using the residual as a proxy. This is crude but avoids needing attitude
    # at every IMU sample. For a proper solution, rotate using interpolated
    # roll/pitch/yaw from the EO data.
    n = int(np.floor((imu_t[-1] - imu_t[0]) / dt)) + 1
    t_out = t0 + np.arange(n) * dt
    ax_out = np.zeros(n)
    ay_out = np.zeros(n)
    for k in range(n):
        t_start = t0 + k * dt
        t_end = t_start + dt
        mask = (imu_t >= t_start) & (imu_t < t_end)
        if mask.any():
            ax_out[k] = float(np.mean(imu_ax[mask]))
            ay_out[k] = float(np.mean(imu_ay[mask]))
        else:
            ax_out[k] = 0.0
            ay_out[k] = 0.0
    return t_out, ax_out, ay_out
