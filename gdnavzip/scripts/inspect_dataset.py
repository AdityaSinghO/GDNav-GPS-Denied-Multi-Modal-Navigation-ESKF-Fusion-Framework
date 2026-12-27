"""Print what is inside the UAV-VisLoc download, so the loader can be written to match it exactly.

Windows (PowerShell), from the repo root:
    python scripts/inspect_dataset.py "C:\\path\\to\\UAV_VisLoc_dataset"

It writes dataset_report.txt (UTF-8) in the current folder. Open it and paste its contents into the chat. It only READS files;
it never changes or copies anything. Needs: pip install rasterio opencv-python-headless
"""
import argparse
import collections
import glob
import os
import sys


def text_head(path, n=None):
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        lines = f.read().splitlines()
    return lines if n is None else lines[:n]


def fmt_size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="path to the UAV_VisLoc_dataset folder")
    ap.add_argument("--out", default="dataset_report.txt", help="report file (written as UTF-8)")
    args = ap.parse_args()
    root = args.root
    # Write the report straight to a UTF-8 file: avoids Windows console/redirect encoding errors
    sys.stdout = open(args.out, "w", encoding="utf-8", errors="replace")

    print("=== TOP LEVEL ===")
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        print(f"  {name}{'/' if os.path.isdir(p) else ''}", "" if os.path.isdir(p) else fmt_size(os.path.getsize(p)))

    for p in sorted(glob.glob(os.path.join(root, "README*"))):
        print(f"\n=== {os.path.basename(p)} (full text) ===")
        print("\n".join(text_head(p)))

    for p in sorted(glob.glob(os.path.join(root, "satellite_coordinates_range*"))):
        print(f"\n=== {os.path.basename(p)} (full text) ===")
        print("\n".join(text_head(p)))

    print("\n=== PER-SITE SUMMARY ===")
    sites = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    for s in sites:
        d = os.path.join(root, s)
        csvs = glob.glob(os.path.join(d, "*.csv"))
        tifs = glob.glob(os.path.join(d, "*.tif*"))
        drone = os.path.join(d, "drone")
        n_img = len(os.listdir(drone)) if os.path.isdir(drone) else 0
        rows = (len(text_head(csvs[0])) - 1) if csvs else 0
        print(f"  {s}: csv={[os.path.basename(c) for c in csvs]} rows={rows} | tif={[(os.path.basename(t), fmt_size(os.path.getsize(t))) for t in tifs]} | drone images={n_img}")

    first = os.path.join(root, sites[0])
    print(f"\n=== DETAIL FOR SITE {sites[0]} ===")
    csvs = glob.glob(os.path.join(first, "*.csv"))
    if csvs:
        print(f"--- {os.path.basename(csvs[0])}: header + first 5 rows ---")
        print("\n".join(text_head(csvs[0], 6)))
    drone = os.path.join(first, "drone")
    if os.path.isdir(drone):
        files = sorted(os.listdir(drone))
        print("--- drone folder ---")
        print("  file types:", dict(collections.Counter(os.path.splitext(f)[1].lower() for f in files)))
        print("  first 5 names:", files[:5])
        try:
            import cv2
            img = cv2.imread(os.path.join(drone, files[0]), cv2.IMREAD_UNCHANGED)
            print("  first image shape (rows, cols, channels):", None if img is None else img.shape)
        except Exception as e:  # noqa: BLE001
            print("  (could not read an image with OpenCV:", e, ")")
    for t in glob.glob(os.path.join(first, "*.tif*")):
        print(f"--- {os.path.basename(t)} ---")
        try:
            import rasterio
            with rasterio.open(t) as ds:
                print("  size (w x h):", ds.width, "x", ds.height, "| bands:", ds.count, "| dtype:", ds.dtypes[0])
                print("  crs:", ds.crs)
                print("  bounds:", ds.bounds)
                print("  transform:", ds.transform)
        except Exception as e:  # noqa: BLE001
            print("  (could not open with rasterio:", e, ")")


if __name__ == "__main__":
    out_path = None
    try:
        main()
    finally:
        if sys.stdout is not sys.__stdout__:
            out_path = sys.stdout.name
            sys.stdout.close()
            sys.stdout = sys.__stdout__
    print(f"Report written to {os.path.abspath(out_path)} - open it and paste the contents into the chat.")
