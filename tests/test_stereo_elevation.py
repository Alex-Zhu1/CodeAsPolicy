"""Tests for calibrated multi-view stereo elevation maps and joint cavity registration."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest
from PIL import Image

from codeaspolicy import ToolError, monitor as monitor_mod
from codeaspolicy.action_contract import ActionContract
from codeaspolicy.hosts import robodojo_kinematics as kin
from codeaspolicy.hosts import robodojo_sight as sight
from codeaspolicy.robodojo import CavityFit, CavityMatch, ElevationMap
from codeaspolicy.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from tests.test_perception_api import CapturedBackend


class _StereoBackend(CapturedBackend):
    """Snapshot-capable RGB-only backend serving synthetic rendered views per step."""

    def __init__(self) -> None:
        super().__init__()
        self._images: dict[tuple[int, str], bytes] = {}
        self.steps[0]["state"]["cameras"] = {}

    def record_wrist_pose(
        self,
        arm: str,
        ee_pose: list[float],
        joints: list[float],
        images: dict[str, np.ndarray],
    ) -> int:
        self.refresh_observation()
        step = len(self.steps) - 1
        st = self.steps[step]["state"]
        st["cameras"] = {}
        for sub in (st["state"], st["image_state"]):
            sub[f"{arm}_ee_pose"] = list(ee_pose)
            sub[f"{arm}_arm_joint_state"] = list(joints)
        for cam, arr in images.items():
            buf = io.BytesIO()
            Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(buf, format="PNG")
            self._images[(step, f"{cam}.png")] = buf.getvalue()
        return step

    def artifact(self, name: str, step: int = -1) -> bytes:
        idx = step if step >= 0 else len(self.steps) + step
        if (idx, name) in self._images:
            return self._images[(idx, name)]
        return super().artifact(name, step=step)


def _l_shape_points() -> np.ndarray:
    """Asymmetric L-shaped footprint centred on its centroid (~6.6 x 4.4 cm)."""
    xs = np.arange(-0.032, 0.035, 0.002)
    ys = np.arange(-0.022, 0.023, 0.002)
    gx, gy = np.meshgrid(xs, ys)
    lx, ly = gx.ravel(), gy.ravel()
    keep = ((lx >= -0.032) & (lx <= -0.012) & (ly >= -0.022) & (ly <= 0.022)) | (
        (lx >= -0.012) & (lx <= 0.032) & (ly >= -0.022) & (ly <= -0.004)
    )
    pts = np.c_[lx[keep], ly[keep]]
    return pts - pts.mean(axis=0)


def _t_shape_points() -> np.ndarray:
    """Asymmetric T-shaped footprint centred on its centroid (~6.2 x 6.0 cm)."""
    xs = np.arange(-0.030, 0.033, 0.002)
    ys = np.arange(-0.030, 0.031, 0.002)
    gx, gy = np.meshgrid(xs, ys)
    lx, ly = gx.ravel(), gy.ravel()
    keep = ((lx >= -0.030) & (lx <= -0.012) & (np.abs(ly) <= 0.030)) | (
        (lx >= -0.012) & (lx <= 0.030) & (np.abs(ly) <= 0.009)
    )
    pts = np.c_[lx[keep], ly[keep]]
    return pts - pts.mean(axis=0)


def _square_points() -> np.ndarray:
    """Compact square pocket footprint (~4.0 x 4.0 cm)."""
    xs = np.arange(-0.020, 0.021, 0.002)
    ys = np.arange(-0.020, 0.021, 0.002)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.c_[gx.ravel(), gy.ravel()]
    return pts - pts.mean(axis=0)


def _rotate_xy(xy: np.ndarray, yaw_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return xy @ np.array([[c, s], [-s, c]])


def _build_synthetic_tray():
    """Textured monochrome recessed tray (floor=0.774 m, walls=0.806 m) with 3 distinct slots."""
    region = (-0.08, 0.16, -0.12, 0.10)
    grid_m = 0.002
    xs = np.arange(region[0], region[1] + 1e-9, grid_m)
    ys = np.arange(region[2], region[3] + 1e-9, grid_m)
    xx, yy = np.meshgrid(xs, ys)
    z_true = np.full(xx.shape, 0.806, dtype=np.float32)

    slots = {
        "L_part": (_l_shape_points(), (-0.024, 0.026), 18.0),
        "T_part": (_t_shape_points(), (0.048, -0.040), -32.0),
        "sq_part": (_square_points(), (0.108, 0.038), 0.0),
    }

    # Carve each cavity slightly wider (+3 mm) than the part footprint (realistic mold clearance).
    import cv2

    for _, (xy, (cx, cy), yaw) in slots.items():
        pts = _rotate_xy(xy, yaw) + np.array([cx, cy])
        mask = np.zeros(xx.shape, dtype=np.uint8)
        u = np.floor((pts[:, 0] - xs[0]) / grid_m + 0.5).astype(int)
        v = np.floor((pts[:, 1] - ys[0]) / grid_m + 0.5).astype(int)
        ok = (u >= 0) & (u < xs.size) & (v >= 0) & (v < ys.size)
        mask[v[ok], u[ok]] = 1
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        z_true[mask > 0] = 0.774

    # Add a narrow cross-channel linking two cavities (verifies connected-component split is not needed).
    z_true[(np.abs(yy - 0.015) <= 0.006) & (xx >= -0.010) & (xx <= 0.095)] = 0.774

    # Monochrome teal tray with fine molded grain texture (high spatial frequency for stereo).
    rng = np.random.default_rng(42)
    grain = rng.normal(0.0, 26.0, size=(ys.size, xs.size)).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (3, 3), 0.7)
    tex = np.zeros((ys.size, xs.size, 3), dtype=np.float32)
    tex[:, :, 0] = 72.0 + grain * 0.8
    tex[:, :, 1] = 108.0 + grain * 1.0
    tex[:, :, 2] = 114.0 + grain * 1.0
    # Slight realistic shading difference between walls and floor (subtle, same hue).
    tex[z_true < 0.785] -= 8.0
    tex_u8 = np.clip(tex, 15, 240).astype(np.uint8)
    return region, xs, ys, z_true, tex_u8, slots


def _render_tray_view(
    view: sight.View,
    xs: np.ndarray,
    ys: np.ndarray,
    z_true: np.ndarray,
    tex_u8: np.ndarray,
) -> np.ndarray:
    """Ray-cast a textured 2.5D height field (z_true, tex_u8) into calibrated pinhole ``view``."""
    h, w = view.shape
    rr, cc = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    rays = view.rays(rr, cc)  # (H, W, 3) world direction per unit depth
    o = view.pos
    dz = rays[:, :, 2]
    # Table background with warm wood grain outside the tray.
    rng = np.random.default_rng(7)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = 128
    img[:, :, 1] = 74
    img[:, :, 2] = 48
    img = np.clip(img.astype(np.int16) + rng.integers(-12, 13, size=(h, w, 1)), 0, 255).astype(np.uint8)

    grid_m = float(xs[1] - xs[0])
    x0, y0 = float(xs[0]), float(ys[0])
    gh, gw = z_true.shape

    # March top-down from highest surface to floor so elevated walls properly occlude floors behind them.
    hit = np.zeros((h, w), dtype=bool)
    for z_lvl in np.linspace(0.808, 0.772, 19):
        t = (z_lvl - o[2]) / np.where(np.abs(dz) > 1e-6, dz, -1e-6)
        px = o[0] + t * rays[:, :, 0]
        py = o[1] + t * rays[:, :, 1]
        c_idx = np.floor((px - x0) / grid_m + 0.5).astype(int)
        r_idx = np.floor((py - y0) / grid_m + 0.5).astype(int)
        in_g = (~hit) & (t > 0.05) & (c_idx >= 0) & (c_idx < gw) & (r_idx >= 0) & (r_idx < gh)
        if not in_g.any():
            continue
        ri = r_idx[in_g]
        ci = c_idx[in_g]
        surf_hit = z_true[ri, ci] >= (z_lvl - 0.001)
        if surf_hit.any():
            yr, xc = np.nonzero(in_g)
            yr_h, xc_h = yr[surf_hit], xc[surf_hit]
            img[yr_h, xc_h] = tex_u8[ri[surf_hit], ci[surf_hit]]
            hit[yr_h, xc_h] = True
    return img


def _solve_overhead_wrist(
    robo: RobodojoOfficialColourRobot, arm: str, x: float, y: float = -0.08, z: float = 1.04
) -> tuple[list[float], list[float], sight.View]:
    """Solve reachable ARX-X5 IK for a near-nadir overhead wrist scan pose."""
    rad = math.radians(45.0)
    # close_dir=(-1, 0, 0) keeps +z_link6 pointing upward so the wrist mount pitches 30 deg further down (~75 deg nadir).
    pose = robo.pose_from_axes((x, y, z), (0.0, math.cos(rad), -math.sin(rad)), (-1.0, 0.0, 0.0))
    sol = robo.ik(arm, pose, jaw_symmetry=False)
    assert sol.ok and sol.joints is not None, f"overhead IK failed at ({x}, {y}, {z}): {sol.error}"
    t_ee = kin.fk(arm, sol.joints)
    ee_pose = [*t_ee[:3, 3].tolist(), *kin.quat_wxyz(t_ee[:3, :3])]
    return ee_pose, list(sol.joints), sight.wrist_view(ee_pose)


def test_stereo_elevation_plane_sweep_sgbm_and_match_cavities_end_to_end():
    region, xs, ys, z_true, tex_u8, slots = _build_synthetic_tray()
    backend = _StereoBackend()
    robo = RobodojoOfficialColourRobot(backend, primitives="no-sam")

    # Capture 4 overhead wrist snapshots spaced 5 cm apart along x.
    snaps = []
    for x_pos in (-0.04, 0.01, 0.06, 0.11):
        ee_pose, joints, view = _solve_overhead_wrist(robo, "right", x_pos)
        img = _render_tray_view(view, xs, ys, z_true, tex_u8)
        backend.record_wrist_pose("right", ee_pose, joints, {"cam_right_wrist": img})
        snaps.append(robo.snapshot())

    # 1. Multi-view plane-sweep stereo accepts mixed snapshot dicts, obs_id strings, and (cam, snap) tuples.
    mixed_views = [
        snaps[0],
        snaps[1]["observation_id"],
        ("cam_right_wrist", snaps[2]),
        ("cam_right_wrist", snaps[3]["observation_id"]),
    ]
    em = robo.stereo_elevation(
        mixed_views,
        region,
        camera="cam_right_wrist",
        z_range=(0.768, 0.816),
        grid_m=0.002,
        method="plane_sweep",
        exclude_robot=False,
    )
    assert isinstance(em, ElevationMap)
    assert em.method == "plane_sweep"
    assert em.shape == z_true.shape
    assert em.known.mean() > 0.90
    err_mm = np.abs(em.z - z_true)[em.known] * 1000.0
    assert float(np.median(err_mm)) < 2.5
    assert float(err_mm.mean()) < 4.5

    gt_recess = (z_true < 0.785) & em.known
    pred_recess = em.below(0.785)
    iou = float((pred_recess & gt_recess).sum()) / float((pred_recess | gt_recess).sum())
    assert iou > 0.70
    assert em.above(0.795).any()
    # Grid helpers & repr
    r0, c0 = em.cell(0.048, -0.040)
    wx, wy = em.xy(r0, c0)
    assert math.hypot(wx - 0.048, wy - (-0.040)) <= 0.002
    z_at_slot = em.at(0.048, -0.040)
    assert z_at_slot is not None and z_at_slot < 0.785
    assert "ElevationMap(" in repr(em) and "plane_sweep" in repr(em)

    # Ledger compactness: never dumps 2D arrays into ledger summary or kwargs.
    rec_el = [r for r in robo._ledger.records if r.tool == "stereo_elevation"][-1]
    assert "z" not in rec_el.summary and "known" not in rec_el.summary
    assert robo.perception_is_current(em) is True
    assert robo.require_current(em) is em

    # Provenance binds to the newest snapshot even when views are supplied in reverse chronological order.
    em_rev = robo.stereo_elevation(
        [snaps[3], snaps[1]],
        region,
        camera="cam_right_wrist",
        z_range=(0.768, 0.816),
        exclude_robot=False,
    )
    assert em_rev.provenance["observation_id"] == snaps[3]["observation_id"]
    assert robo.perception_is_current(em_rev) is True

    # exclude_robot=True masks wrist gripper pixels cleanly without crashing or dropping tray coverage.
    em_rob = robo.stereo_elevation(
        snaps,
        region,
        camera="cam_right_wrist",
        z_range=(0.768, 0.816),
        exclude_robot=True,
    )
    assert em_rob.known.mean() > 0.75

    # 2. OpenCV StereoSGBM works on a 10 cm horizontal pair in either view order (auto-swap).
    em_sgbm = robo.stereo_elevation(
        [snaps[3], snaps[1]],  # reversed right-then-left order tests automatic swap
        region,
        camera="cam_right_wrist",
        z_range=(0.768, 0.816),
        method="sgbm",
        exclude_robot=False,
    )
    assert em_sgbm.method == "sgbm"
    assert em_sgbm.known.mean() > 0.75
    sgbm_err_mm = np.abs(em_sgbm.z - z_true)[em_sgbm.known] * 1000.0
    assert float(np.median(sgbm_err_mm)) < 3.0

    # 3. Joint cavity registration from arbitrary rotated source footprints (mix of PlaneCloud + numpy arrays).
    source_yaws = {"L_part": -95.0, "T_part": 110.0, "sq_part": 25.0}
    source_centers = {"L_part": (-0.28, -0.05), "T_part": (0.28, -0.06), "sq_part": (0.24, 0.04)}
    head_v = sight.head_view()
    footprints = {}
    for name, (xy_local, _, _) in slots.items():
        pts2 = _rotate_xy(xy_local, source_yaws[name]) + np.array(source_centers[name])
        if name == "L_part":
            # Project into cam_head and unproject back via robo.rays_at_z -> PlaneCloud!
            r_px, c_px, _ = head_v.project(np.c_[pts2, np.full(len(pts2), 0.778)])
            footprints[name] = robo.rays_at_z(
                np.c_[r_px, c_px], z=0.778, camera="cam_head", observation_id=snaps[3]["observation_id"]
            )
        elif name == "T_part":
            footprints[name] = np.c_[pts2, np.full(len(pts2), 0.778)]
        else:
            footprints[name] = pts2

    match = robo.match_cavities(em, footprints)
    assert isinstance(match, CavityMatch)
    assert set(match.fits) == set(slots)
    for name, (_, (gx, gy), gyaw) in slots.items():
        fit = match[name]
        assert isinstance(fit, CavityFit)
        assert math.isfinite(fit.source_center_xyz[2])
        assert math.hypot(fit.center_xyz[0] - gx, fit.center_xyz[1] - gy) < 0.006
        if name != "sq_part":  # square has 90-deg symmetry
            expected_dyaw = ((gyaw - source_yaws[name] + 180.0) % 360.0) - 180.0
            ang_err = abs(((fit.delta_yaw_deg - expected_dyaw + 180.0) % 360.0) - 180.0)
            assert ang_err < 5.0
        # Verify map_point transforms an off-centre handle point accurately while keeping z.
        if name == "L_part":
            local_tip = np.array([0.025, -0.010])
            src_tip_xy = _rotate_xy(local_tip[None, :], source_yaws[name])[0] + np.array(source_centers[name])
            dst_tip_xy = _rotate_xy(local_tip[None, :], gyaw)[0] + np.array([gx, gy])
            mapped = fit.map_point((src_tip_xy[0], src_tip_xy[1], 0.781))
            assert mapped[2] == pytest.approx(0.781)
            assert math.hypot(mapped[0] - dst_tip_xy[0], mapped[1] - dst_tip_xy[1]) < 0.006

    # Verify yaw_window_deg=0 + per-object yaw_center_deg dict works cleanly.
    expected_centers = {
        name: ((gyaw - source_yaws[name] + 180.0) % 360.0) - 180.0
        for name, (_, _, gyaw) in slots.items()
    }
    match_narrow = robo.match_cavities(
        em, footprints, yaw_center_deg=expected_centers, yaw_window_deg=0.0
    )
    assert math.hypot(match_narrow["L_part"].center_xyz[0] - (-0.024), match_narrow["L_part"].center_xyz[1] - 0.026) < 0.006

    # Provenance, monitor.from_pose, ActionContract & staleness after motion.
    assert robo.perception_is_current(match) is True
    assert robo.require_current(match) is match
    elem = monitor_mod.from_pose("slot_L", match["L_part"])
    assert elem.is_current(robo) is True
    contract = ActionContract(robo)
    configured = contract.configure({"constraints": {"keep_out": [match["L_part"]]}})
    assert len(configured["constraints"]["keep_out"]) == 1

    robo.set_gripper("right", robo.OPEN)
    assert robo.perception_is_current(em) is False
    assert robo.perception_is_current(match) is False
    with pytest.raises(ToolError, match="stale"):
        robo.require_current(em)


def test_stereo_elevation_and_match_cavities_validation_and_errors():
    region, xs, ys, z_true, tex_u8, _ = _build_synthetic_tray()
    backend = _StereoBackend()
    robo = RobodojoOfficialColourRobot(backend, primitives="no-sam")

    # Record two identical poses (< 2 cm baseline) and one shifted purely in y (vertical baseline).
    ee0, q0, v0 = _solve_overhead_wrist(robo, "right", 0.04, y=-0.08)
    img0 = _render_tray_view(v0, xs, ys, z_true, tex_u8)
    backend.record_wrist_pose("right", ee0, q0, {"cam_right_wrist": img0})
    s0 = robo.snapshot()
    backend.record_wrist_pose("right", ee0, q0, {"cam_right_wrist": img0})
    s_same = robo.snapshot()

    ee_y, q_y, v_y = _solve_overhead_wrist(robo, "right", 0.04, y=-0.16)
    img_y = _render_tray_view(v_y, xs, ys, z_true, tex_u8)
    backend.record_wrist_pose("right", ee_y, q_y, {"cam_right_wrist": img_y})
    s_y = robo.snapshot()

    with pytest.raises(ValueError, match="at least two"):
        robo.stereo_elevation([s0], region)
    with pytest.raises(ValueError, match="distinct"):
        robo.stereo_elevation([s0, s0], region)
    with pytest.raises(ValueError, match="exactly two"):
        robo.stereo_elevation([s0, s_same, s_y], region, method="sgbm")
    with pytest.raises(ValueError, match="method"):
        robo.stereo_elevation([s0, s_y], region, method="bad")
    with pytest.raises(ValueError, match="z_range"):
        robo.stereo_elevation([s0, s_y], region, z_range=(0.82, 0.78))
    with pytest.raises(ToolError, match="baseline"):
        robo.stereo_elevation([s0, s_same], region)
    with pytest.raises(ToolError, match="horizontal baseline"):
        robo.stereo_elevation([s0, s_y], region, method="sgbm", exclude_robot=False)
    # Plane-sweep handles arbitrary baseline directions (including pure Δy)!
    em_y = robo.stereo_elevation([s0, s_y], region, method="plane_sweep", z_range=(0.768, 0.816), exclude_robot=False)
    assert em_y.known.mean() > 0.75

    with pytest.raises(ValueError, match="outside the elevation map"):
        em_y.at(2.0, 2.0)
    with pytest.raises(ValueError, match="stereo_elevation"):
        robo.match_cavities("not_an_elevation_map", {"a": np.zeros((4, 2))})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="footprints"):
        robo.match_cavities(em_y, {})
    with pytest.raises(ValueError, match="ambiguity_margin"):
        robo.match_cavities(em_y, {"a": _square_points()}, ambiguity_margin=-0.1)
