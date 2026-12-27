"""Synthetic imagery for testing the SAN pipeline without any downloaded data.

`synthetic_satellite_map`  procedural 'aerial' texture (fields, roads, buildings, noise)
`appearance_variant`       a 'different date' copy of the map (lighting, contrast, changed patches)
`render_frame`             what a downward-looking drone camera would see at a given pose

This is only a stand-in: real results must come from real imagery (UAV-VisLoc etc.).
"""
from __future__ import annotations

import cv2
import numpy as np

from .san import ReferenceMap


def _value_noise(size: int, cell: int, rng: np.random.Generator) -> np.ndarray:
    g = rng.standard_normal((size // cell + 3, size // cell + 3)).astype(np.float32)
    return cv2.resize(g, (size + 2 * cell, size + 2 * cell), interpolation=cv2.INTER_CUBIC)[:size, :size]


def synthetic_satellite_map(size_px: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((size_px, size_px), np.float32)
    for cell, w in [(512, 1.0), (256, 0.9), (128, 0.8), (64, 0.7), (32, 0.6), (16, 0.5), (8, 0.4)]:
        if cell < size_px:
            n = _value_noise(size_px, cell, rng)
            img += w * n / (n.std() + 1e-6)
    img = 128 + 22 * img / (img.std() + 1e-6)
    img = np.clip(img, 0, 255).astype(np.uint8)
    # field / building rectangles
    for _ in range(int(size_px * size_px / 12000)):
        w, h = rng.integers(8, 90, size=2)
        x, y = rng.integers(0, size_px - 100, size=2)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)),
                      int(np.clip(rng.normal(128, 55), 10, 245)), -1)
    # roads
    for _ in range(max(6, size_px // 60)):
        pts = np.cumsum(rng.normal(0, 40, size=(8, 2)), axis=0) + rng.integers(0, size_px, size=2)
        cv2.polylines(img, [pts.astype(np.int32)], False, int(rng.choice([30, 225])),
                      int(rng.integers(2, 6)))
    img = np.clip(img.astype(np.float32) + rng.normal(0, 3, img.shape), 0, 255)
    return img.astype(np.uint8)


def appearance_variant(img: np.ndarray, seed: int = 1, gamma: float = 0.85, gain: float = 1.1,
                       illum_strength: float = 0.15, change_fraction: float = 0.02) -> np.ndarray:
    """Different-date version of the same ground: global tone change, uneven lighting
    and a few patches that look different (new buildings, ploughed fields...)."""
    rng = np.random.default_rng(seed)
    size = img.shape[0]
    f = (img.astype(np.float32) / 255.0) ** gamma * gain
    illum = 1.0 + illum_strength * _value_noise(size, max(size // 4, 8), rng)
    f = f * illum[: img.shape[0], : img.shape[1]]
    out = np.clip(f * 255.0, 0, 255).astype(np.uint8)
    n_patches = int(change_fraction * size * size / 2500)
    for _ in range(n_patches):
        w, h = rng.integers(20, 80, size=2)
        x, y = rng.integers(0, size - 90, size=2)
        cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), int(rng.integers(20, 235)), -1)
    return out


def render_frame(ref: ReferenceMap, e: float, n: float, heading: float, frame_gsd: float,
                 size=(640, 480), noise_std: float = 0.0, blur_sigma: float = 0.0,
                 rng: np.random.Generator | None = None) -> np.ndarray:
    """Nadir camera frame at (e, n), image 'up' = direction of `heading` (rad, clockwise from north).

    frame_gsd is metres per pixel of the camera image (depends on altitude and field of view).
    """
    W, H = size
    u = np.arange(W) - (W - 1) / 2.0
    v = np.arange(H) - (H - 1) / 2.0
    U, V = np.meshgrid(u, v)
    sp, cp = np.sin(heading), np.cos(heading)
    E = e + frame_gsd * (U * cp - V * sp)
    N = n + frame_gsd * (-U * sp - V * cp)
    col = ((E - ref.e0) / ref.gsd).astype(np.float32)
    row = ((ref.n0 - N) / ref.gsd).astype(np.float32)
    frame = cv2.remap(ref.image, col, row, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if blur_sigma > 0:
        frame = cv2.GaussianBlur(frame, (0, 0), blur_sigma)
    if noise_std > 0:
        rng = rng or np.random.default_rng(0)
        frame = np.clip(frame.astype(np.float32) + rng.normal(0, noise_std, frame.shape), 0, 255).astype(np.uint8)
    return frame
