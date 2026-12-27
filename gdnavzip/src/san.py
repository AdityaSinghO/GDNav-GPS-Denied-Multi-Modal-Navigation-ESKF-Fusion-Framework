"""Scene Aided Navigation (SAN).

Pipeline for one camera frame:
 1. normalise  - using the INS heading and the altitude-derived ground sampling distance (GSD),
                 warp the frame to a north-up image at the reference map's GSD
 2. crop       - cut a window out of the reference map around the INS-predicted position,
                 sized from the filter's position uncertainty (the 'search window')
 3. match      - local-feature matching between the normalised frame and the crop
 4. verify     - robust (RANSAC) similarity transform; reject it if it disagrees with
                 what INS/altitude say (scale and rotation should be ~1 and ~0)
 5. fix        - map the frame centre through the transform to a geographic position

The matcher is pluggable: `OpenCVMatcher` (SIFT, CPU, no extra install) is the baseline;
`LightGlueMatcher` (SuperPoint + LightGlue, needs torch + GPU ideally) is the learned one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np


# --------------------------------------------------------------------------- map
class ReferenceMap:
    """North-up georeferenced grayscale image. Pixel (col,row) <-> ENU metres:
        east = e0 + col*gsd,   north = n0 - row*gsd   (row 0 = north edge)."""

    def __init__(self, image: np.ndarray, e0: float, n0: float, gsd: float):
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.image = image
        self.e0, self.n0, self.gsd = float(e0), float(n0), float(gsd)

    def enu_to_pix(self, e, n):
        return (np.asarray(e) - self.e0) / self.gsd, (self.n0 - np.asarray(n)) / self.gsd

    def pix_to_enu(self, col, row):
        return self.e0 + np.asarray(col) * self.gsd, self.n0 - np.asarray(row) * self.gsd

    def crop(self, e: float, n: float, half_size_m: float):
        """Square window around (e, n). Returns (sub_image, (col0, row0))."""
        c, r = self.enu_to_pix(e, n)
        half = int(np.ceil(half_size_m / self.gsd))
        c0, r0 = max(0, int(round(c)) - half), max(0, int(round(r)) - half)
        c1, r1 = min(self.image.shape[1], int(round(c)) + half + 1), min(self.image.shape[0], int(round(r)) + half + 1)
        return self.image[r0:r1, c0:c1], (c0, r0)


# ------------------------------------------------------------------- normalising
def normalise_frame(frame: np.ndarray, heading: float, frame_gsd: float, map_gsd: float):
    """Warp a nadir frame to a north-up image at `map_gsd`.

    Returns (north_up_image, valid_mask, centre_xy) where centre_xy is the pixel the
    camera's optical centre ends up at.
    """
    if not frame_gsd > 0:
        raise ValueError(f"photo ground sampling distance must be positive, got {frame_gsd}")
    H, W = frame.shape[:2]
    s = frame_gsd / map_gsd
    if s < 1.0:
        # the drone photo is much sharper than the satellite map; shrinking it without low-pass filtering
        # aliases fine texture into noise that the satellite image does not contain
        frame = cv2.GaussianBlur(frame, (0, 0), min(0.5 / s, 4.0))
    c, sn = np.cos(heading), np.sin(heading)
    A = s * np.array([[c, -sn], [sn, c]])
    out = int(np.ceil(s * np.hypot(W, H))) | 1
    out_c = np.array([(out - 1) / 2.0, (out - 1) / 2.0])
    fc = np.array([(W - 1) / 2.0, (H - 1) / 2.0])
    M = np.hstack([A, (out_c - A @ fc)[:, None]])
    img = cv2.warpAffine(frame, M, (out, out), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpAffine(np.full((H, W), 255, np.uint8), M, (out, out), flags=cv2.INTER_NEAREST, borderValue=0)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    return img, mask, out_c


# ----------------------------------------------------------------------- matchers
class Matcher(Protocol):
    def match(self, img0: np.ndarray, img1: np.ndarray, mask0: np.ndarray | None = None):
        """Return (pts0, pts1): matched pixel coordinates, each (M,2) float32."""


class OpenCVMatcher:
    """SIFT + ratio test. CPU-only baseline."""

    def __init__(self, n_features: int = 3000, ratio: float = 0.8):
        self.sift = cv2.SIFT_create(nfeatures=n_features, contrastThreshold=0.02)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.ratio = ratio

    def match(self, img0, img1, mask0=None):
        k0, d0 = self.sift.detectAndCompute(img0, mask0)
        k1, d1 = self.sift.detectAndCompute(img1, None)
        if d0 is None or d1 is None or len(k0) < 2 or len(k1) < 2:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        good = [m for m, n in self.bf.knnMatch(d0, d1, k=2) if m.distance < self.ratio * n.distance]
        p0 = np.float32([k0[m.queryIdx].pt for m in good]).reshape(-1, 2)
        p1 = np.float32([k1[m.trainIdx].pt for m in good]).reshape(-1, 2)
        return p0, p1


class LightGlueMatcher:
    """SuperPoint + LightGlue (https://github.com/cvg/LightGlue).

    NOT exercised by the unit tests in this repo (needs torch and the lightglue package):
    install with `pip install gdnav[dl]`, then run the same SAN tests with this matcher.
    The validity mask is ignored here, so the black corners of the warped frame are visible
    to the extractor; crop to the inscribed rectangle if that hurts.
    """

    def __init__(self, max_keypoints: int = 4096, device: str | None = None):
        import torch
        from lightglue import LightGlue, SuperPoint

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.extractor = SuperPoint(max_num_keypoints=max_keypoints).eval().to(self.device)
        self.matcher = LightGlue(features="superpoint").eval().to(self.device)

    def _tensor(self, img):
        t = self.torch.from_numpy(img).float() / 255.0
        return t[None].repeat(3, 1, 1).to(self.device)  # (3,H,W): gray replicated, the documented input shape

    def match(self, img0, img1, mask0=None):
        from lightglue.utils import rbd

        if mask0 is not None and (mask0 > 0).any():
            # grey out the empty corners of the warped photo so they do not produce fake corner features
            img0 = img0.copy()
            img0[mask0 == 0] = int(img0[mask0 > 0].mean())
        with self.torch.no_grad():
            f0 = self.extractor.extract(self._tensor(img0))
            f1 = self.extractor.extract(self._tensor(img1))
            m01 = self.matcher({"image0": f0, "image1": f1})
            f0, f1, m01 = [rbd(x) for x in (f0, f1, m01)]
        m = m01["matches"]
        p0 = f0["keypoints"][m[:, 0]].cpu().numpy().astype(np.float32)
        p1 = f1["keypoints"][m[:, 1]].cpu().numpy().astype(np.float32)
        return p0, p1


# ---------------------------------------------------------------------- localiser
@dataclass
class SanFix:
    position: np.ndarray   # (east, north) [m]
    sigma: float           # heuristic 1-sigma [m]
    n_inliers: int
    inlier_ratio: float
    scale: float
    rotation_deg: float
    inlier_coverage: float = 0.0
    median_reproj_px: float = float("nan")


class SceneLocalizer:
    def __init__(self, ref: ReferenceMap, matcher: Matcher | None = None, min_inliers: int = 15,
                 max_scale_dev: float = 0.2, max_rot_deg: float = 25.0, ransac_px: float = 3.0,
                 min_inlier_ratio: float = 0.0, min_inlier_coverage: float = 0.0):
        self.ref = ref
        self.matcher = matcher or OpenCVMatcher()
        self.min_inliers = min_inliers
        self.max_scale_dev = max_scale_dev
        self.max_rot_deg = max_rot_deg
        self.ransac_px = ransac_px
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.min_inlier_coverage = float(min_inlier_coverage)
        self.last_reason = ""

    def localize(self, frame: np.ndarray, frame_gsd: float, heading: float,
                 ins_pos, search_radius_m: float) -> SanFix | None:
        """Estimate the position of the frame centre, or None if no trustworthy match."""
        q, mask, out_c = normalise_frame(frame, heading, frame_gsd, self.ref.gsd)
        half_diag_m = 0.5 * np.hypot(*q.shape[:2]) * self.ref.gsd
        crop, (c0, r0) = self.ref.crop(ins_pos[0], ins_pos[1], search_radius_m + half_diag_m)
        # q is a square canvas containing the rotated photo and empty corner pixels.
        # Requiring the map crop to be as large as that square wrongly rejects narrow
        # strip maps (e.g. UAV-VisLoc site 07). Check the actual rotated photo footprint.
        h, w = frame.shape[:2]
        c, s = abs(float(np.cos(heading))), abs(float(np.sin(heading)))
        required_w = (c * w + s * h) * frame_gsd / self.ref.gsd
        required_h = (s * w + c * h) * frame_gsd / self.ref.gsd
        if crop.shape[1] + 1 < required_w or crop.shape[0] + 1 < required_h:
            self.last_reason = "outside reference map"
            return None
        p_q, p_r = self.matcher.match(q, crop, mask)
        if len(p_q) < self.min_inliers:
            self.last_reason = f"too few matches ({len(p_q)})"
            return None
        M, inl = cv2.estimateAffinePartial2D(p_q, p_r, method=cv2.RANSAC,
                                             ransacReprojThreshold=self.ransac_px,
                                             maxIters=3000, confidence=0.999)
        if M is None:
            self.last_reason = "RANSAC failed"
            return None
        n_inl = int(inl.sum())
        inlier_ratio = n_inl / max(1, len(p_q))
        scale = float(np.hypot(M[0, 0], M[1, 0]))
        rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
        if n_inl < self.min_inliers:
            self.last_reason = f"too few inliers ({n_inl})"
            return None
        if inlier_ratio < self.min_inlier_ratio:
            self.last_reason = f"low inlier ratio ({inlier_ratio:.3f})"
            return None
        lo, hi = 1.0 / (1.0 + self.max_scale_dev), 1.0 + self.max_scale_dev   # symmetric in ratio, never allows ~0
        if not (lo <= scale <= hi) or abs(rot) > self.max_rot_deg:
            self.last_reason = f"inconsistent geometry (scale {scale:.2f}, rot {rot:.1f} deg)"
            return None
        inlier_mask = inl.ravel().astype(bool)
        inlier_q = p_q[inlier_mask]
        hull = cv2.convexHull(inlier_q.reshape(-1, 1, 2))
        inlier_coverage = float(cv2.contourArea(hull) / max(1, q.shape[0] * q.shape[1]))
        if inlier_coverage < self.min_inlier_coverage:
            self.last_reason = f"low inlier spatial coverage ({inlier_coverage:.4f})"
            return None
        predicted = p_q @ M[:, :2].T + M[:, 2]
        reproj = np.linalg.norm(predicted[inlier_mask] - p_r[inlier_mask], axis=1)
        median_reproj_px = float(np.median(reproj)) if reproj.size else float("inf")
        cx, cy = M @ np.array([out_c[0], out_c[1], 1.0])
        e, n = self.ref.pix_to_enu(c0 + cx, r0 + cy)
        sigma = self.ref.gsd * (1.5 + 10.0 / np.sqrt(n_inl))   # heuristic; calibrate with NIS
        self.last_reason = "ok"
        return SanFix(np.array([e, n]), float(sigma), n_inl, inlier_ratio, scale, rot,
                      inlier_coverage, median_reproj_px)
