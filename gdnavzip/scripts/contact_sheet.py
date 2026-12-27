"""Thumbnails of localised vs not-localised photos per site, from results/all_sites_san.csv - to SEE which scenes work.

    python scripts/contact_sheet.py --root "C:\\...\\UAV_VisLoc_dataset" --csv results/all_sites_san.csv
Writes results/contact_site<NN>.jpg: top row = photos that were localised (with the error), bottom row = photos that
were not (with the reason). Use it to describe the scene types honestly (urban, farmland, water, forest, ...).
"""
import argparse
import csv
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np

from gdnav.visloc import find_site_files, read_drone_gray, read_site_csv


def thumb(path, label, h=190):
    img = read_drone_gray(path, 8)
    w = int(round(img.shape[1] * h / img.shape[0]))
    t = cv2.cvtColor(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    cv2.rectangle(t, (0, 0), (w, 16), (0, 0, 0), -1)
    cv2.putText(t, label, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def row(thumbs, width=1700):
    if not thumbs:
        return np.zeros((190, width, 3), np.uint8)
    r = np.hstack(thumbs)
    return r[:, :width] if r.shape[1] >= width else np.hstack([r, np.zeros((r.shape[0], width - r.shape[1], 3), np.uint8)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--csv", default="results/all_sites_san.csv")
    ap.add_argument("--per-row", type=int, default=9)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    rng = np.random.default_rng(0)
    for sid in sorted({r["site"] for r in rows}):
        csv_path, _, drone_dir = find_site_files(args.root, sid)
        names = read_site_csv(csv_path)["filename"]
        sel = [r for r in rows if r["site"] == sid]
        ok = [r for r in sel if r["ok"] == "1"]
        bad = [r for r in sel if r["ok"] == "0"]
        pick = lambda lst: [lst[i] for i in rng.permutation(len(lst))[: args.per_row]]  # noqa: E731
        top = [thumb(os.path.join(drone_dir, names[int(r["photo"])]), f"#{r['photo']} err {float(r['err']):.0f}m") for r in pick(ok)]
        bot = [thumb(os.path.join(drone_dir, names[int(r["photo"])]), f"#{r['photo']} {r['reason'][:22]}") for r in pick(bad)]
        sheet = np.vstack([row(top), row(bot)])
        out = os.path.join(args.out, f"contact_site{sid}.jpg")
        cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"site {sid}: {len(ok)} localised / {len(bad)} not -> {out}")


if __name__ == "__main__":
    main()
