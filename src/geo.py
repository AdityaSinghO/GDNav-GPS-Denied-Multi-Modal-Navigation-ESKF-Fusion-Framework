"""Geographic helpers.

All navigation in gdnav is done in a local East-North (ENU) frame in metres.
`LocalFrame` converts between WGS84 latitude/longitude and that frame using an
equirectangular approximation, which is accurate to well under 0.5% for areas
of a few tens of kilometres - fine for a UAV mission area.
"""
from __future__ import annotations

import numpy as np

R_EARTH = 6378137.0  # WGS84 equatorial radius, metres


class LocalFrame:
    """Local East-North frame centred on (lat0, lon0)."""

    def __init__(self, lat0: float, lon0: float):
        self.lat0 = float(lat0)
        self.lon0 = float(lon0)
        self._k_n = np.pi / 180.0 * R_EARTH  # metres per degree of latitude
        self._k_e = self._k_n * np.cos(np.radians(self.lat0))  # metres per degree of longitude

    def to_enu(self, lat, lon):
        """(lat, lon) in degrees -> (east, north) in metres."""
        e = (np.asarray(lon, dtype=float) - self.lon0) * self._k_e
        n = (np.asarray(lat, dtype=float) - self.lat0) * self._k_n
        return e, n

    def to_latlon(self, e, n):
        """(east, north) in metres -> (lat, lon) in degrees."""
        lat = self.lat0 + np.asarray(n, dtype=float) / self._k_n
        lon = self.lon0 + np.asarray(e, dtype=float) / self._k_e
        return lat, lon
