"""Controlled degradations of a drone photo, to study how SAN depends on the camera.

Each function maps a real photo to what a worse (or different) camera would have produced:
  downscale     fewer pixels over the same ground  -> coarser GSD (cheaper sensor / higher altitude)
  centre_crop   narrower field of view, same GSD   -> smaller ground footprint
  motion_blur   exposure too long for the speed    -> smeared along the flight direction
  add_noise     sensor noise (low light, high gain)
  ir_proxy      a STAND-IN for infrared imagery (the dataset has no IR): inverted / low-contrast / smoothed
                variants. It is NOT real thermal imagery and only probes sensitivity to modality-like changes.
"""
from __future__ import annotations

import cv2
import numpy as np


def downscale(img: np.ndarray, factor: float) -> np.ndarray:
    """Shrink by `factor` (>1) with area averaging, as a coarser sensor would."""
    if factor <= 1.0:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (max(8, int(round(w / factor))), max(8, int(round(h / factor)))), interpolation=cv2.INTER_AREA)


def centre_crop(img: np.ndarray, fraction: float) -> np.ndarray:
    """Keep the central `fraction` (0-1] of each side: the optical centre (and thus the position) is unchanged."""
    if fraction >= 1.0:
        return img
    h, w = img.shape[:2]
    ch, cw = max(8, int(round(h * fraction))), max(8, int(round(w * fraction)))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return img[y0:y0 + ch, x0:x0 + cw]


def motion_blur(img: np.ndarray, length_px: float, angle_deg: float = 90.0) -> np.ndarray:
    """Linear blur of `length_px` pixels. angle 90 = along the image's vertical axis (the flight direction)."""
    n = int(round(length_px))
    if n <= 1:
        return img
    k = np.zeros((n, n), np.float32)
    c = (n - 1) / 2.0
    a = np.radians(angle_deg)
    for t in np.linspace(-c, c, 4 * n):
        x, y = int(round(c + t * np.cos(a))), int(round(c - t * np.sin(a)))
        k[min(max(y, 0), n - 1), min(max(x, 0), n - 1)] = 1.0
    k /= k.sum()
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def add_noise(img: np.ndarray, sigma: float, rng: np.random.Generator | None = None) -> np.ndarray:
    if sigma <= 0:
        return img
    rng = rng or np.random.default_rng(0)
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def ir_proxy(img: np.ndarray, kind: str = "invert") -> np.ndarray:
    """Stand-ins for infrared looks (see module docstring). kind: invert | lowcontrast | equalize_invert."""
    if kind == "invert":
        return 255 - img
    if kind == "lowcontrast":                     # thermal images are soft and flat
        f = cv2.GaussianBlur(img, (0, 0), 1.5).astype(np.float32)
        return np.clip(128 + 0.35 * (f - f.mean()), 0, 255).astype(np.uint8)
    if kind == "equalize_invert":
        return 255 - cv2.GaussianBlur(cv2.equalizeHist(img), (0, 0), 1.2)
    raise ValueError(f"unknown IR proxy kind: {kind}")
