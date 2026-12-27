"""Download Copernicus GLO-30 DEM tiles covering given points or a bounding box.

No AWS account or AWS CLI needed - plain HTTPS from the public bucket.

    # tiles that contain two points (lat lon pairs)
    python scripts/fetch_dem.py --point 31.20 76.90 --point 31.50 77.10 --out data/dem

    # tiles that cover a bounding box: south west north east
    python scripts/fetch_dem.py --bbox 30.9 76.5 31.6 77.3 --out data/dem

    # just print the tile names and URLs (no download)
    python scripts/fetch_dem.py --point 31.2 76.9 --list

Tiles are 1x1 degree (~111 km) and are named by their SOUTH-WEST corner, e.g. the point
31.2N, 76.9E lies in Copernicus_DSM_COG_10_N31_00_E076_00_DEM.

Check https://registry.opendata.aws/copernicus-dem/ for the licence and citation text.
The download itself could not be tested from the development sandbox (no access to the
bucket) - if a tile 404s, it is either not in the public GLO-30 release or the name is off;
list the bucket to compare:  aws s3 ls --no-sign-request s3://copernicus-dem-30m/
"""
import argparse
import math
import os
import sys
import urllib.error
import urllib.request

BASE = "https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com"


def tile_name(lat: float, lon: float) -> str:
    """Name of the GLO-30 tile that contains (lat, lon)."""
    la, lo = math.floor(lat), math.floor(lon)
    ns = "N" if la >= 0 else "S"
    ew = "E" if lo >= 0 else "W"
    return f"Copernicus_DSM_COG_10_{ns}{abs(la):02d}_00_{ew}{abs(lo):03d}_00_DEM"


def tile_url(name: str) -> str:
    return f"{BASE}/{name}/{name}.tif"


def tiles_for_bbox(south: float, west: float, north: float, east: float):
    names = []
    for la in range(math.floor(south), math.floor(north) + 1):
        for lo in range(math.floor(west), math.floor(east) + 1):
            names.append(tile_name(la + 0.5, lo + 0.5))
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--point", nargs=2, type=float, action="append", metavar=("LAT", "LON"), default=[])
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("S", "W", "N", "E"))
    ap.add_argument("--out", default="data/dem")
    ap.add_argument("--list", action="store_true", help="print tile names and URLs only")
    args = ap.parse_args()

    names = [tile_name(la, lo) for la, lo in args.point]
    if args.bbox:
        names += tiles_for_bbox(*args.bbox)
    names = sorted(set(names))
    if not names:
        ap.error("give at least one --point or a --bbox")

    os.makedirs(args.out, exist_ok=True)
    for name in names:
        url, dest = tile_url(name), os.path.join(args.out, name + ".tif")
        if args.list:
            print(name, url)
            continue
        if os.path.exists(dest):
            print("exists, skipping:", dest)
            continue
        print("downloading", url)
        try:
            urllib.request.urlretrieve(url, dest + ".part")
            os.replace(dest + ".part", dest)
            print("  saved", dest, f"({os.path.getsize(dest) / 1e6:.1f} MB)")
        except urllib.error.HTTPError as e:
            print(f"  FAILED ({e.code}). Not in the public GLO-30 release, or the name differs. "
                  f"Compare with: aws s3 ls --no-sign-request s3://copernicus-dem-30m/", file=sys.stderr)
        except Exception as e:  # network problems etc.
            print("  FAILED:", e, file=sys.stderr)


if __name__ == "__main__":
    main()
