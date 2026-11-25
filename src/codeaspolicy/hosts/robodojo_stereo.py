# Copyright 2026 CodeAsPolicy Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Calibrated multi-view stereo height maps and cavity (slot) registration, colour images only.

Pure geometry/vision functions wrapped by :class:`~codeaspolicy.robodojo.RobodojoRobot` as
``stereo_elevation`` and ``match_cavities``:

``elevation_plane_sweep``
    Plane-sweep stereo over a world-aligned ``(x, y)`` grid: projects every grid cell at every
    height ``z`` into >= 2 calibrated views, compares a specular-tolerant dense descriptor
    (local z-score, normalised gradients, soft census, chromaticity), and aggregates with
    4-direction semi-global matching.  Returns ``z(x, y)`` plus a ``known`` mask (cells seen
    unoccluded by >= 2 views).
``elevation_sgbm``
    OpenCV ``StereoSGBM`` on one rectified two-view horizontal-baseline pair, re-projected onto
    the same grid.
``match_cavities``
    Places N planar footprints (world ``xy`` points, e.g. from ``rays_at_z``) into the recesses
    of an elevation map via interior clearance + perimeter wall hugging and joint
    non-overlapping assignment.
"""

from __future__ import annotations

import itertools
import math
import time
from typing import Any, Sequence

import numpy as np

#: Hard caps on grid size and plane-sweep volume to bound memory/latency per call.
MAX_VOLUME = 6_000_000
MAX_CELLS = 250_000


# --------------------------------------------------------------------------------------
# grid
# --------------------------------------------------------------------------------------


def make_grid(region: Sequence[float], grid_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Cell-centre coordinates ``xs`` (columns) and ``ys`` (rows) of an ``(x0, x1, y0, y1)`` box."""

    x0, x1, y0, y1 = (float(v) for v in region)
    if not (math.isfinite(x0) and math.isfinite(x1) and math.isfinite(y0) and math.isfinite(y1)):
        raise ValueError(f"region must contain finite numbers, got {region!r}")
    if not (x1 > x0 and y1 > y0):
        raise ValueError(f"region must be (x_min, x_max, y_min, y_max) with max > min, got {region!r}")
    if not (0.0005 <= grid_m <= 0.02):
        raise ValueError(f"grid_m must be in [0.0005, 0.02] m, got {grid_m!r}")
    xs = np.arange(x0, x1 + 1e-9, grid_m)
    ys = np.arange(y0, y1 + 1e-9, grid_m)
    if xs.size < 2 or ys.size < 2:
        raise ValueError("region must span at least two cells along both x and y")
    if xs.size * ys.size > MAX_CELLS:
        raise ValueError(
            f"region/grid_m gives {xs.size * ys.size} cells (max {MAX_CELLS}); "
            "shrink the region or use a coarser grid_m"
        )
    return xs, ys


def _as_rgb_uint8(img: Any) -> np.ndarray:
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected RGB uint8 image (H, W, 3), got shape {arr.shape!r}")
    return arr


# --------------------------------------------------------------------------------------
# plane-sweep stereo
# --------------------------------------------------------------------------------------


def dense_features(rgb: np.ndarray) -> np.ndarray:
    """Specular-tolerant dense descriptor ``(H, W, C)`` float32 of an RGB uint8 image."""

    import cv2

    rgb = _as_rgb_uint8(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(
        np.clip(gray, 0, 255).astype(np.uint8)
    ).astype(np.float32)
    mean = cv2.GaussianBlur(clahe, (9, 9), 2.0)
    sq_mean = cv2.GaussianBlur(clahe * clahe, (9, 9), 2.0)
    std = np.sqrt(np.maximum(sq_mean - mean * mean, 9.0))
    zncc = np.clip((clahe - mean) / std, -3.0, 3.0) / 3.0
    gx = cv2.Sobel(clahe, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(clahe, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy + 16.0)
    census = []
    blurred = cv2.GaussianBlur(gray, (3, 3), 0.8)
    for rad in (2, 5):
        for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            diff = blurred - np.roll(np.roll(blurred, dr * rad, axis=0), dc * rad, axis=1)
            census.append(diff / (np.abs(diff) + 4.0) * 0.45)
    rgb_f = rgb.astype(np.float32)
    s = rgb_f.sum(axis=2) + 15.0
    return np.dstack([
        zncc * 0.7,
        gx / gmag * 0.9,
        gy / gmag * 0.9,
        np.clip(gmag / 60.0, 0.0, 1.5) * 0.6,
        (rgb_f[:, :, 1] - rgb_f[:, :, 0]) / s * 2.5,
        (rgb_f[:, :, 2] - rgb_f[:, :, 0]) / s * 2.5,
        *census,
    ]).astype(np.float32)


def sgm_4dir(cost: np.ndarray, p1: float = 0.04, p2: float = 0.22) -> np.ndarray:
    """4-direction semi-global aggregation of an ``(H, W, D)`` cost volume."""

    def scan(c: np.ndarray) -> np.ndarray:  # left -> right along axis 1
        out = np.empty_like(c)
        out[:, 0] = c[:, 0]
        for x in range(1, c.shape[1]):
            prev = out[:, x - 1]
            m = prev.min(axis=1, keepdims=True)
            minus = np.full_like(prev, 1e6)
            minus[:, 1:] = prev[:, :-1] + p1
            plus = np.full_like(prev, 1e6)
            plus[:, :-1] = prev[:, 1:] + p1
            out[:, x] = c[:, x] + np.minimum(np.minimum(prev, np.minimum(minus, plus)), m + p2) - m
        return out

    cost = cost.astype(np.float32)
    agg = scan(cost)
    agg += scan(cost[:, ::-1])[:, ::-1]
    t = np.ascontiguousarray(cost.transpose(1, 0, 2))
    agg += scan(t).transpose(1, 0, 2)
    agg += scan(t[:, ::-1])[:, ::-1].transpose(1, 0, 2)
    return agg


def _valid_weight(img: np.ndarray, robot_mask: np.ndarray | None) -> np.ndarray:
    import cv2

    w = np.ones(img.shape[:2], dtype=np.float32)
    if robot_mask is not None:
        w[cv2.dilate(robot_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0] = 0.0
    w[img.min(axis=2) > 225] = 0.15  # specular glare
    return w


def known_cells(
    z: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    views: Sequence[tuple],
    min_views: int = 2,
) -> np.ndarray:
    """Cells whose surface point at ``z`` is inside, and not robot-occluded in, ``min_views`` views."""

    import cv2

    xx, yy = np.meshgrid(xs, ys)
    pts = np.stack([xx, yy, z], axis=-1)
    count = np.zeros(z.shape, dtype=np.int32)
    for img, view, robot_mask in views:
        h, w = img.shape[:2]
        rows, cols, depth = view.project(pts)
        inside = (depth > 0.05) & (rows >= 0) & (rows < h - 1) & (cols >= 0) & (cols < w - 1)
        ok = inside
        if robot_mask is not None:
            rob = cv2.dilate(robot_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            ri = np.clip(rows.astype(int), 0, h - 1)
            ci = np.clip(cols.astype(int), 0, w - 1)
            ok = inside & ~rob[ri, ci]
        count += ok.astype(np.int32)
    return count >= min_views


def elevation_plane_sweep(
    views: Sequence[tuple[np.ndarray, Any, np.ndarray | None]],
    region: Sequence[float],
    *,
    z_range: tuple[float, float] = (0.765, 0.83),
    grid_m: float = 0.002,
    dz: float = 0.0015,
) -> dict[str, Any]:
    """Height map ``z(x, y)`` from >= 2 calibrated ``(rgb, View, robot_mask_or_None)`` views."""

    import cv2

    if len(views) < 2:
        raise ValueError("plane-sweep stereo needs at least two views")
    z0, z1 = float(z_range[0]), float(z_range[1])
    if not (math.isfinite(z0) and math.isfinite(z1) and z1 > z0):
        raise ValueError(f"z_range must be (low, high) with high > low, got {z_range!r}")
    if dz <= 0 or not math.isfinite(dz):
        raise ValueError(f"dz must be positive, got {dz!r}")
    t0 = time.perf_counter()
    xs, ys = make_grid(region, grid_m)
    xx, yy = np.meshgrid(xs, ys)
    zs = np.arange(z0, z1 + 1e-9, dz, dtype=np.float32)
    if zs.size < 2:
        raise ValueError(f"z_range span must be at least dz ({dz} m), got {z_range!r}")
    if xs.size * ys.size * zs.size > MAX_VOLUME:
        raise ValueError("region x z_range too large for one call; shrink region, z_range or grid_m")
    norm_views = [(_as_rgb_uint8(img), view, rob) for img, view, rob in views]
    feats = [dense_features(img) for img, _, _ in norm_views]
    weights = [_valid_weight(img, rob) for img, _, rob in norm_views]
    cost = np.zeros((ys.size, xs.size, zs.size), dtype=np.float32)
    for k, zv in enumerate(zs):
        pts = np.stack([xx, yy, np.full_like(xx, zv)], axis=-1)
        sampled, sw = [], []
        for (img, view, _), f, w in zip(norm_views, feats, weights):
            h, wd = img.shape[:2]
            rows, cols, depth = view.project(pts)
            mx, my = cols.astype(np.float32), rows.astype(np.float32)
            inside = (depth > 0.05) & (rows >= 2) & (rows < h - 3) & (cols >= 2) & (cols < wd - 3)
            sampled.append(
                cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            )
            sw.append(
                np.where(
                    inside,
                    cv2.remap(w, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0),
                    0.0,
                )
            )
        num = np.zeros(xx.shape, dtype=np.float32)
        den = np.zeros(xx.shape, dtype=np.float32)
        for i in range(len(norm_views)):
            for j in range(i + 1, len(norm_views)):
                wij = sw[i] * sw[j]
                num += wij * np.minimum(np.abs(sampled[i] - sampled[j]), 0.85).mean(axis=2)
                den += wij
        slice_cost = np.where(den > 0.05, num / np.maximum(den, 1e-5), 0.5).astype(np.float32)
        cost[:, :, k] = cv2.GaussianBlur(slice_cost, (5, 5), 1.0)
    agg = sgm_4dir(cost)
    best = np.argmin(agg, axis=2)
    z = zs[best].astype(np.float32)
    mid = (best > 0) & (best < zs.size - 1)
    r, c = np.nonzero(mid)
    b = best[r, c]
    cm, c0, cp = agg[r, c, b - 1], agg[r, c, b], agg[r, c, b + 1]
    den = 2.0 * (cm - 2.0 * c0 + cp)
    delta = np.where(np.abs(den) > 1e-6, (cm - cp) / np.where(np.abs(den) > 1e-6, den, 1.0), 0.0)
    z[r, c] += np.clip(delta, -0.5, 0.5) * dz
    z = cv2.medianBlur(z.astype(np.float32), 3)
    known = known_cells(z, xs, ys, norm_views, 2)
    if not known.any():
        raise ValueError("fewer than two unoccluded views cover the requested region")
    return {
        "z": z,
        "known": known,
        "xs": xs,
        "ys": ys,
        "method": "plane_sweep",
        "elapsed_s": time.perf_counter() - t0,
    }


# --------------------------------------------------------------------------------------
# OpenCV StereoSGBM
# --------------------------------------------------------------------------------------

_FLIP = np.diag([1.0, -1.0, -1.0])  # Isaac camera (-z forward, +y up) -> OpenCV (+z forward, +y down)


def _cv_extrinsic(view: Any) -> tuple[np.ndarray, np.ndarray]:
    r_cw = view.rot @ _FLIP
    return r_cw.T, -r_cw.T @ view.pos


def _intrinsics(view: Any) -> np.ndarray:
    return np.array([[view.fx, 0.0, view.cx], [0.0, view.fy, view.cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def elevation_sgbm(
    view_a: tuple[np.ndarray, Any, np.ndarray | None],
    view_b: tuple[np.ndarray, Any, np.ndarray | None],
    region: Sequence[float],
    *,
    z_range: tuple[float, float] = (0.765, 0.83),
    grid_m: float = 0.002,
    block: int = 5,
    _swapped: bool = False,
) -> dict[str, Any]:
    """Height map from one rectified OpenCV ``StereoSGBM`` pair (best with an 8-12 cm horizontal baseline)."""

    import cv2
    from scipy import ndimage

    z0, z1 = float(z_range[0]), float(z_range[1])
    if not (math.isfinite(z0) and math.isfinite(z1) and z1 > z0):
        raise ValueError(f"z_range must be (low, high) with high > low, got {z_range!r}")
    t0 = time.perf_counter()
    xs, ys = make_grid(region, grid_m)
    img_a, va, rob_a = _as_rgb_uint8(view_a[0]), view_a[1], view_a[2]
    img_b, vb, rob_b = _as_rgb_uint8(view_b[0]), view_b[1], view_b[2]
    if img_a.shape != img_b.shape:
        raise ValueError(f"StereoSGBM requires matching image shapes, got {img_a.shape} vs {img_b.shape}")
    k1, k2 = _intrinsics(va), _intrinsics(vb)
    r1w, t1 = _cv_extrinsic(va)
    r2w, t2 = _cv_extrinsic(vb)
    rel_r = np.asarray(r2w @ r1w.T, dtype=np.float64)
    rel_t = np.asarray(t2 - rel_r @ t1, dtype=np.float64).reshape(3, 1)
    dist = np.zeros((5, 1), dtype=np.float64)
    size_in = (img_a.shape[1], img_a.shape[0])
    _, _, _, p2_probe, _, _, _ = cv2.stereoRectify(
        k1, dist, k2, dist, size_in, rel_r, rel_t, alpha=1, flags=cv2.CALIB_ZERO_DISPARITY
    )
    if abs(p2_probe[1, 3]) > abs(p2_probe[0, 3]) or abs(p2_probe[0, 3]) < 1e-6:
        raise ValueError(
            "StereoSGBM requires a horizontal baseline (epipolar lines are not horizontal for this pair); "
            "use method='plane_sweep' or shift laterally"
        )
    if p2_probe[0, 3] > 0:  # b is left of a: swap once so disparities are positive
        if _swapped:
            raise ValueError("could not orient stereo pair for positive disparity; use method='plane_sweep'")
        return elevation_sgbm(
            (img_b, vb, rob_b),
            (img_a, va, rob_a),
            region,
            z_range=(z0, z1),
            grid_m=grid_m,
            block=block,
            _swapped=True,
        )
    size = (int(size_in[0] * 1.25), int(size_in[1] * 1.25))
    rr1, rr2, p1, p2, q, _, _ = cv2.stereoRectify(
        k1, dist, k2, dist, size_in, rel_r, rel_t, alpha=1, newImageSize=size, flags=cv2.CALIB_ZERO_DISPARITY
    )
    m1 = cv2.initUndistortRectifyMap(k1, dist, rr1, p1, size, cv2.CV_32FC1)
    m2 = cv2.initUndistortRectifyMap(k2, dist, rr2, p2, size, cv2.CV_32FC1)
    clahe = cv2.createCLAHE(3.0, (8, 8))
    ga = cv2.remap(clahe.apply(cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY)), *m1, cv2.INTER_LINEAR)
    gb = cv2.remap(clahe.apply(cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY)), *m2, cv2.INTER_LINEAR)
    free_a = np.ones(img_a.shape[:2], np.uint8)
    if rob_a is not None:
        free_a[cv2.dilate(rob_a.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0] = 0
    free_a = cv2.remap(free_a, *m1, cv2.INTER_NEAREST)
    free_b = np.ones(img_b.shape[:2], np.uint8)
    if rob_b is not None:
        free_b[cv2.dilate(rob_b.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0] = 0
    free_b = cv2.remap(free_b, *m2, cv2.INTER_NEAREST)

    f = float(p1[0, 0])
    baseline = float(-p2[0, 3] / p2[0, 0])
    if baseline <= 1e-5 or not math.isfinite(baseline):
        raise ValueError("degenerate stereo baseline for StereoSGBM")
    corners = np.array([[x, y, z] for x in (xs[0], xs[-1]) for y in (ys[0], ys[-1]) for z in (z0, z1)])
    depths = -((corners - va.pos) @ va.rot)[:, 2]
    if float(depths.max()) <= 0.05:
        raise ValueError("region lies behind camera")
    dmin = max(int(f * baseline / (float(depths.max()) + 0.05)) // 16 * 16, 0)
    dmax = f * baseline / max(float(depths.min()) - 0.05, 0.05)
    nd = min(max(int(math.ceil((dmax - dmin) / 16.0)) * 16, 16), 512)
    matcher = cv2.StereoSGBM_create(
        minDisparity=dmin,
        numDisparities=nd,
        blockSize=block,
        P1=8 * block * block,
        P2=32 * block * block,
        disp12MaxDiff=1,
        uniquenessRatio=5,
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_HH,
    )
    disp = matcher.compute(ga, gb).astype(np.float32) / 16.0
    valid = (disp > dmin) & (free_a > 0)
    if rob_b is not None and valid.any():
        rr_v, cc_v = np.nonzero(valid)
        cc_b = np.rint(cc_v - disp[rr_v, cc_v]).astype(int)
        in_b = (cc_b >= 0) & (cc_b < size[0])
        ok_b = np.zeros_like(in_b)
        ok_b[in_b] = free_b[rr_v[in_b], cc_b[in_b]] > 0
        valid[rr_v[~ok_b], cc_v[~ok_b]] = False
    if not valid.any():
        raise ValueError("StereoSGBM found no valid disparities inside the region")
    pts = cv2.reprojectImageTo3D(disp, q)[valid]
    world = (r1w.T @ (rr1.T @ pts.T)).T + va.pos
    gx = np.floor((world[:, 0] - xs[0]) / grid_m + 0.5).astype(int)
    gy = np.floor((world[:, 1] - ys[0]) / grid_m + 0.5).astype(int)
    keep = (
        (gx >= 0)
        & (gx < xs.size)
        & (gy >= 0)
        & (gy < ys.size)
        & (world[:, 2] > z0 - 0.03)
        & (world[:, 2] < z1 + 0.03)
    )
    zsum = np.zeros((ys.size, xs.size))
    zcnt = np.zeros((ys.size, xs.size))
    np.add.at(zsum, (gy[keep], gx[keep]), world[keep, 2])
    np.add.at(zcnt, (gy[keep], gx[keep]), 1)
    cover = zcnt > 0
    if not cover.any():
        raise ValueError("StereoSGBM found no valid disparities inside the region")
    z = np.where(cover, zsum / np.maximum(zcnt, 1), 0.0).astype(np.float32)
    _, (iy, ix) = ndimage.distance_transform_edt(~cover, return_indices=True)
    z = cv2.medianBlur(z[iy, ix].astype(np.float32), 5)
    known = known_cells(z, xs, ys, ((img_a, va, rob_a), (img_b, vb, rob_b)), 2) & (
        cv2.dilate(cover.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    )
    return {
        "z": z,
        "known": known,
        "xs": xs,
        "ys": ys,
        "method": "sgbm",
        "baseline_m": baseline,
        "elapsed_s": time.perf_counter() - t0,
    }


# --------------------------------------------------------------------------------------
# cavity registration
# --------------------------------------------------------------------------------------


def _kernel(xy: np.ndarray, yaw_deg: float, grid_m: float, pad: int) -> np.ndarray:
    import cv2

    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    q = xy @ np.array([[c, s], [-s, c]])
    rad = int(math.ceil(np.abs(q).max() / grid_m)) + pad
    k = np.zeros((2 * rad + 1, 2 * rad + 1), np.uint8)
    u = np.floor(q[:, 0] / grid_m + 0.5).astype(int) + rad
    v = np.floor(q[:, 1] / grid_m + 0.5).astype(int) + rad
    k[v, u] = 1
    return cv2.morphologyEx(k, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def _corr(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    import cv2

    r = k.shape[0] // 2
    padded = cv2.copyMakeBorder(img.astype(np.float32), r, r, r, r, cv2.BORDER_CONSTANT, value=0)
    out = cv2.filter2D(padded, cv2.CV_32F, k.astype(np.float32), borderType=cv2.BORDER_CONSTANT)
    return out[r:-r, r:-r]


def _place(shape: tuple[int, int], k: np.ndarray, r: int, c: int) -> np.ndarray:
    rad = k.shape[0] // 2
    big = np.zeros((shape[0] + 2 * rad, shape[1] + 2 * rad), np.uint8)
    big[r : r + 2 * rad + 1, c : c + 2 * rad + 1] = k
    return big[rad : rad + shape[0], rad : rad + shape[1]]


def split_height(z: np.ndarray, valid: np.ndarray) -> float:
    """Height midway between recess floors (10th percentile) and rims/walls (95th percentile)."""

    vals = z[valid]
    if vals.size < 10:
        raise ValueError("too few known cells to estimate floor/wall heights")
    return float(0.5 * (np.percentile(vals, 10) + np.percentile(vals, 95)))


def match_cavities(
    z: np.ndarray,
    known: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    footprints: dict[str, np.ndarray],
    *,
    split_z: float | None = None,
    yaw_center_deg: float | dict[str, float] = 0.0,
    yaw_window_deg: float = 180.0,
    yaw_step_deg: float = 5.0,
    collar_m: tuple[float, float] = (0.004, 0.012),
    min_clearance: float = 0.95,
    top_k: int = 10,
    max_overlap: float = 0.03,
) -> dict[str, Any]:
    """Jointly place footprints (``name -> (N, 2)`` world xy, centred on their centroid) in recesses.

    Returns ``{"split_z", "fits": {name: {...}}, "joint_score", "runner_up_score", "margin"}``;
    each fit has ``x, y, yaw_deg`` (CCW rotation applied to the footprint), ``floor_z``, ``score``,
    ``clearance``, ``wall_hug`` and ``alternatives`` (other high-scoring ``(x, y, yaw_deg, score)``).
    """

    import cv2
    from scipy import ndimage

    if not footprints:
        raise ValueError("footprints must name at least one object")
    if len(footprints) > 6:
        raise ValueError("at most 6 footprints per call")
    if xs.size < 2 or ys.size < 2:
        raise ValueError("elevation grid must be at least 2x2")
    if yaw_step_deg <= 0 or not math.isfinite(yaw_step_deg):
        raise ValueError(f"yaw_step_deg must be positive, got {yaw_step_deg!r}")
    if yaw_window_deg < 0 or not math.isfinite(yaw_window_deg):
        raise ValueError(f"yaw_window_deg must be non-negative, got {yaw_window_deg!r}")
    footprints = dict(footprints)
    grid_m = float(xs[1] - xs[0])
    if grid_m <= 0:
        raise ValueError("xs must be strictly increasing")
    shape = z.shape
    valid = known.astype(bool)
    split = split_height(z, valid) if split_z is None else float(split_z)
    cav = ((z <= split - 0.001) & valid).astype(np.float32)
    wall = ((z >= split + 0.001) & valid).astype(np.float32)
    inner = 2 * int(round(collar_m[0] / grid_m)) + 1
    outer = 2 * int(round(collar_m[1] / grid_m)) + 1
    pad = outer // 2 + 2

    def kernels(xy: np.ndarray, yaw: float) -> tuple[np.ndarray, np.ndarray]:
        kf = _kernel(xy, yaw, grid_m, pad)
        ring = (
            cv2.dilate(kf, np.ones((outer, outer), np.uint8))
            - cv2.dilate(kf, np.ones((inner, inner), np.uint8))
        ) > 0
        return kf, ring.astype(np.uint8)

    def score_map(xy: np.ndarray, yaw: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        kf, ring = kernels(xy, yaw)
        clear = _corr(cav, kf) / max(int(kf.sum()), 1)
        hug = _corr(wall, ring) / max(int(ring.sum()), 1)
        return clear + 0.8 * hug - 4.0 * np.maximum(0.0, min_clearance - clear), clear, hug

    names = list(footprints)
    k_cap = max(3, min(int(top_k), int(2e5 ** (1.0 / len(names)))))
    cands: dict[str, list[tuple[float, int, int, float]]] = {}
    for name in names:
        xy = np.asarray(footprints[name], dtype=np.float64)[:, :2]
        if xy.shape[0] < 3:
            raise ValueError(f"footprint {name!r} needs at least 3 points")
        xy = xy - xy.mean(axis=0)
        footprints[name] = xy
        centre = yaw_center_deg.get(name, 0.0) if isinstance(yaw_center_deg, dict) else float(yaw_center_deg)
        if yaw_window_deg >= 180.0:
            yaws = np.arange(-180.0, 180.0, yaw_step_deg)
        elif yaw_window_deg == 0.0:
            yaws = np.array([centre], dtype=np.float64)
        else:
            yaws = centre + np.arange(-yaw_window_deg, yaw_window_deg + 1e-9, yaw_step_deg)
        found = []
        for yaw in yaws:
            sc, _, _ = score_map(xy, float(yaw))
            peaks = np.argwhere((sc == ndimage.maximum_filter(sc, size=9)) & valid & (sc > -0.5))
            found.extend((float(sc[r, c]), int(r), int(c), float(yaw)) for r, c in peaks)
        found.sort(reverse=True)
        kept: list[tuple[float, int, int, float]] = []
        for s, r, c, yaw in found:
            if all(
                math.hypot(r - r2, c - c2) * grid_m > 0.02
                or abs((yaw - y2 + 180.0) % 360.0 - 180.0) > 20.0
                for _, r2, c2, y2 in kept
            ):
                kept.append((s, r, c, yaw))
            if len(kept) >= k_cap:
                break
        if not kept:
            raise ValueError(f"no placement found for {name!r}: is the region over the container?")
        cands[name] = kept

    masks = {
        n: [_place(shape, kernels(footprints[n], y)[0], r, c) for _, r, c, y in cands[n]]
        for n in names
    }
    sizes = {n: [int(m.sum()) for m in masks[n]] for n in names}
    scored: list[tuple[float, tuple[int, ...]]] = []
    for combo in itertools.product(*[range(len(cands[n])) for n in names]):
        total = sum(cands[n][i][0] for n, i in zip(names, combo))
        if len(scored) >= 2 and total <= scored[-1][0]:
            continue
        ok = True
        for a, b in itertools.combinations(range(len(names)), 2):
            ma, mb = masks[names[a]][combo[a]], masks[names[b]][combo[b]]
            lim = max_overlap * min(sizes[names[a]][combo[a]], sizes[names[b]][combo[b]])
            if int((ma & mb).sum()) > lim:
                ok = False
                break
        if ok:
            scored.append((total, combo))
            scored.sort(reverse=True)
            scored = scored[:2]
    if not scored:
        scored = [(sum(cands[n][0][0] for n in names), tuple(0 for _ in names))]
    best_total, best = scored[0]
    runner = scored[1][0] if len(scored) > 1 else None

    fits: dict[str, Any] = {}
    for n, i in zip(names, best):
        _, r0, c0, y0 = cands[n][i]
        refine_span = min(yaw_step_deg, yaw_window_deg) if yaw_window_deg > 0 else 0.0
        refine_yaws = (
            np.arange(y0 - refine_span, y0 + refine_span + 1e-9, 1.0)
            if refine_span > 0
            else np.array([y0], dtype=np.float64)
        )
        top = (-1e9, r0, c0, y0, 0.0, 0.0)
        for yaw in refine_yaws:
            sc, cl, hg = score_map(footprints[n], float(yaw))
            r_lo, c_lo = max(r0 - 3, 0), max(c0 - 3, 0)
            win = sc[r_lo : r0 + 4, c_lo : c0 + 4]
            rr, cc = np.unravel_index(int(np.argmax(win)), win.shape)
            if win[rr, cc] > top[0]:
                top = (
                    float(win[rr, cc]),
                    r_lo + rr,
                    c_lo + cc,
                    float(yaw),
                    float(cl[r_lo + rr, c_lo + cc]),
                    float(hg[r_lo + rr, c_lo + cc]),
                )
        s, r, c, yaw, cl, hg = top
        placed = _place(shape, kernels(footprints[n], yaw)[0], r, c) > 0
        f_vals = z[placed & valid]
        if f_vals.size == 0:
            f_vals = z[placed]
        floor_z = float(np.median(f_vals)) if f_vals.size else float(z[r, c])
        fits[n] = {
            "x": float(xs[c]),
            "y": float(ys[r]),
            "yaw_deg": float((yaw + 180.0) % 360.0 - 180.0),
            "floor_z": floor_z,
            "score": s,
            "clearance": cl,
            "wall_hug": hg,
            "alternatives": [
                (float(xs[cc_]), float(ys[rr_]), float((yy_ + 180.0) % 360.0 - 180.0), float(ss_))
                for j, (ss_, rr_, cc_, yy_) in enumerate(cands[n])
                if j != i
            ][:4],
        }
    return {
        "split_z": split,
        "fits": fits,
        "joint_score": float(best_total),
        "runner_up_score": None if runner is None else float(runner),
        "margin": None if runner is None else float(best_total - runner),
    }


__all__ = [
    "dense_features",
    "elevation_plane_sweep",
    "elevation_sgbm",
    "known_cells",
    "make_grid",
    "match_cavities",
    "sgm_4dir",
    "split_height",
]
