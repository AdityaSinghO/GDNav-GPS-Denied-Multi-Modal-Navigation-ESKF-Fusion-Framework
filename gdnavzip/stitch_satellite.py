"""Stitch ESRI World Imagery tiles into a gdnav ReferenceMap and save as .npz."""

import math
import os
import sys

import cv2
import numpy as np
from gdnav.geo import LocalFrame

# ---- Tile coordinates (zoom 16, Vufflens area) ----
# These 4 tiles cover roughly lat 46.55-46.58, lon 6.52-6.56
TILES = [
    (33958, 23164, "t3.png"),  # bottom-left in tile coords
    (33959, 23164, "t4.png"),  # bottom-right
    (33958, 23165, "t1.png"),  # top-left
    (33959, 23165, "t2.png"),  # top-right
]

# ---- Download tiles if missing ----
import urllib.request as urllib2
BASE = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile"

def download_tile(x, y, zoom=16):
    url = f"{BASE}/{zoom}/{y}/{x}"
    try:
        req = urllib2.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib2.urlopen(req, timeout=30) as resp:
            data = resp.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            print(f"WARNING: could not decode {url}", file=sys.stderr)
            return None
        return img
    except Exception as e:
        print(f"WARNING: failed {url}: {e}", file=sys.stderr)
        return None

for x, y, fname in TILES:
    if not os.path.exists(fname):
        img = download_tile(x, y)
        if img is not None:
            cv2.imwrite(fname, img)
            print(f"downloaded {fname}")
        else:
            print(f"SKIP: could not download tile {x},{y}", file=sys.stderr)

# ---- Stitch tiles ----
imgs = {}
for x, y, fname in TILES:
    imgs[(x, y)] = cv2.imread(fname, cv2.IMREAD_COLOR)

# Determine grid: x increases right, y increases down in tile coords,
# but in map coords y increases up. We need to flip the y row.
xs = [p[0] for p in TILES]
ys = [p[1] for p in TILES]
min_x, max_x = min(xs), max(xs)
min_y, max_y = min(ys), max(ys)

W = (max_x - min_x + 1) * 256
H = (max_y - min_y + 1) * 256
stitched = np.zeros((H, W, 3), dtype=np.uint8)

for (x, y), img in imgs.items():
    ox = (x - min_x) * 256
    oy = (y - min_y) * 256
    h, w = img.shape[:2]
    stitched[oy:oy + h, ox:ox + w] = img

# ---- Georeference ----
# Tile corner lat/lon from Web Mercator
n = 2 ** 16
lon0 = min_x / n * 360.0 - 180.0
# y=0 is north pole, y=n is south pole; need to invert
def y_to_lat(y):
    n = 2 ** 16
    return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))

lat_tl = y_to_lat(max_y)  # top-left of stitched area (higher y = more south)
lat_br = y_to_lat(min_y + 1)  # one row south
lon_br = (min_x + 1) / n * 360.0 - 180.0  # approximate

# But actually, for a small area, just use the centre tile's centre
centre_x = (min_x + max_x) / 2
centre_y = (min_y + max_y) / 2
centre_lat = y_to_lat(centre_y)
centre_lon = centre_x / n * 360.0 - 180.0

print(f"Stitched image: {stitched.shape[1]}x{stitched.shape[0]} px")
print(f"Centre: {centre_lat:.4f}N {centre_lon:.4f}E")

# Local frame and ENU conversion
frame = LocalFrame(centre_lat, centre_lon)
e0, n0 = frame.to_enu(centre_lat, centre_lon)  # top-left corner in ENU
print(f"ENU origin: e0={e0:.0f} m, n0={n0:.0f} m")

# Pixel GSD at zoom 16, lat 46.57
m_per_px = 156543.03392 * math.cos(math.radians(centre_lat)) / (2 ** 16)
print(f"GSD: {m_per_px:.2f} m/px")

# Convert origin to pixel centres
e0_px = e0 + 0.5 * m_per_px
n0_px = n0 - 0.5 * m_per_px

# Save as npz
out_path = "data/satellite_vufflens.npz"
gray = cv2.cvtColor(stitched, cv2.COLOR_BGR2GRAY)
np.savez(out_path,
         image=gray,
         e0=e0_px, n0=n0_px, gsd=m_per_px,
         lat0=frame.lat0, lon0=frame.lon0,
         lat_tl=centre_lat, lon_tl=centre_lon,
         lat_br=lat_br, lon_br=lon_br)
print(f"\nSaved ReferenceMap: {out_path}")
print(f"  image: {gray.shape[1]}x{gray.shape[0]} px, GSD={m_per_px:.2f} m/px")
print(f"  ENU origin: e0={e0_px:.1f} m, n0={n0_px:.1f} m")
print(f"  frame: lat0={frame.lat0:.6f}N, lon0={frame.lon0:.6f}E")