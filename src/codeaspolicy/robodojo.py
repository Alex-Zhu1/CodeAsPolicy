# Copyright 2026 CodeAsPolicy Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RoboDojo robot API for code policies.

Perception (``segment``, ``back_project``) and the frozen Pi0.5 policy
(``pi0_pick``) are RPent's RoboDojo tools (``robots/robodojo/tools.py``) with
RPent's argument names and defaults.  Motion and grasping are this library's
own (``hosts/robodojo_tools.py``, registered on RPent's toolkit at boot, so they
are executed and recorded like RPent's tools): RPent's toolset moves an arm by
position only and its IK lets the wrist drift, which leaves a program unable to
orient the fingers for a grasp or to bring an arm back to its starting pose,
and RoboDojo counts 45 of its 54 tasks as solved only with both arms back.
``move_to`` solves a full-pose IK in the host (``hosts/robodojo_kinematics.py``,
the benchmark's URDF fitted to the reported poses exactly) and moves the grasp
point along a straight line; ``set_gripper`` (a full stroke that reports what
it holds), ``locate`` (an object's 3D extent from its mask and the depth image)
and ``home`` complete the set.  Only what a program cannot compose from the
others is a primitive: a button press is a ``move_to`` past the surface, a
twist is a ``move_to`` with another ``roll``.  The calling convention is
the library's: a policy is an ordinary Python program that calls these methods
and branches on their typed return values.

RoboDojo is the one robot whose success flag RPent keeps from its planner:
official success is read by the runner after the planner has finished, and no
tool result carries it.  This class keeps that regime, so the code arm sees
what the tool-calling arm sees: it has no ``done`` (``ABSENT_MEMBERS``; the
attribute raises rather than answering a constant False that a
``while not robo.done`` loop would spin on), its ``State`` has no
``terminated`` and no result has a success-of-the-task field.  The host reads
the verdict from the backend when the episode is over.

The docstrings in this module are the model-facing documentation: the prompt
is generated from them (see :mod:`codeaspolicy.prompt`), so keep them accurate.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, ClassVar

from ._backend import ToolError
from ._robot import RobotBase
from .coordination import CoordinationMixin, Pose
from .intent import IntentMixin
from .motion import MotionProfile, MotionWindow, resolve_motion
from .object_evidence import ObjectEvidenceMixin
from .perception import PerceptionResult
from .robots import RobotAdapter

#: Native actions one Pi0.5 chunk can execute (the policy's prediction horizon).
VLA_CHUNK_ACTIONS = 50
#: ``move_to`` has arrived when the grasp point is this close (metres) ...
MOVE_TOL_M = 0.01
#: ... and the gripper is turned less than this from the asked orientation (degrees).
MOVE_TOL_DEG = 5.0
#: The grasp point, between the finger pads, on the pointing axis: metres from the
#: end-effector link (RoboDojo's ``gripper_bias``).
TCP_OFFSET = 0.145
#: Native actions one ``home`` can execute before it returns.
HOME_MAX_ACTIONS = 25
#: ``home`` stops once every joint is this close to its starting angle (radians).
HOME_TOL_RAD = 0.01


# ---------------------------------------------------------------------------
# Result types (returned to the policy; all fields are plain Python values)
# ---------------------------------------------------------------------------


class NotExecuted(ToolError):
    """Target pose or path was rejected before moving (0 steps used; inspect alternatives)."""

    def __init__(self, message: str, *, tool: str = "goto"):
        super().__init__(tool, message)


class Blocked(ToolError):
    """Non-contact motion stalled/stopped short, or gripper failed to open clear."""

    def __init__(self, message: str, *, tool: str = "goto"):
        super().__init__(tool, message)


class Dropped(ToolError):
    """Held object slipped from the gripper during transport (trajectory stopped early)."""

    def __init__(self, message: str, *, tool: str = "goto"):
        super().__init__(tool, message)


def _fmt_xyz(xyz: Sequence[float]) -> str:
    return "(" + ", ".join(f"{float(v):.3f}" for v in xyz) + ")"


@dataclass(frozen=True)
class ArmState:
    """Arm snapshot: ``tcp_pos`` [x,y,z] m (0.145 m ahead of ``eef_pos``); ``pitch``/``yaw``/``roll`` deg (pitch 90 down -> yaw sets jaw line); ``gripper`` 1.0 open / 0.0 closed; ``joints`` 6 rad."""

    tcp_pos: tuple[float, float, float]
    pitch: float
    yaw: float
    roll: float
    eef_pos: tuple[float, float, float]
    eef_quat: tuple[float, float, float, float]
    gripper: float
    joints: tuple[float, ...]

    def __repr__(self) -> str:
        return (
            f"ArmState(tcp={_fmt_xyz(self.tcp_pos)}, "
            f"pitch={self.pitch:.1f}, yaw={self.yaw:.1f}, roll={self.roll:.1f}, "
            f"gripper={self.gripper:.2f})"
        )


@dataclass(frozen=True)
class State:
    """Snapshot of both arms at one recorded step (0 = initial, ``state.arm(name)`` selects one)."""

    step: int
    task: str
    left: ArmState
    right: ArmState
    truncated: bool
    observation_id: str | None = None
    remaining_steps: int | None = None

    def arm(self, name: str) -> ArmState:
        if name == "left":
            return self.left
        if name == "right":
            return self.right
        raise ValueError("arm must be 'left' or 'right'")

    def __repr__(self) -> str:
        left_s = (
            f"left={_fmt_xyz(self.left.tcp_pos)} "
            f"p={self.left.pitch:.0f} y={self.left.yaw:.0f} r={self.left.roll:.0f} "
            f"open={self.left.gripper:.2f}"
        )
        right_s = (
            f"right={_fmt_xyz(self.right.tcp_pos)} "
            f"p={self.right.pitch:.0f} y={self.right.yaw:.0f} r={self.right.roll:.0f} "
            f"open={self.right.gripper:.2f}"
        )
        rem = f"  [{self.remaining_steps} steps left]" if self.remaining_steps is not None else ""
        return f"State(step={self.step}, {left_s}, {right_s}){rem}"


@dataclass(frozen=True)
class Move:
    """Outcome of ``goto`` / ``move_to`` (motion status, not task success).

    reached: within 0.01 m / 5 deg without tracking interruption or drop.
    status: completed | rejected (0 steps) | partial | planned (dry_run).
    """

    arm: str
    target_xyz: tuple[float, float, float]
    start_xyz: tuple[float, float, float]
    final_xyz: tuple[float, float, float]
    dist_to_target_m: float
    orientation_error_deg: float
    pitch: float
    yaw: float
    roll: float
    reached: bool
    path: str | None
    ik_error: str | None
    note: str | None
    blocked: bool
    steps_used: int
    truncated: bool
    trajectory: dict | None = None
    status: str = "rejected"
    planned_path: str | None = None
    stop_reason: str | None = None
    tracking: dict | None = None
    dropped: bool = False
    dry_run: bool = False
    lag_mm: float = 0.0
    remaining_steps: int | None = None

    @property
    def ok(self) -> bool:
        return self.reached and not self.blocked and not self.dropped

    def __repr__(self) -> str:
        pose = f"{_fmt_xyz(self.final_xyz)} pitch {self.pitch:.0f} yaw {self.yaw:.0f} roll {self.roll:.0f}"
        goal = _fmt_xyz(self.target_xyz)
        left = f"  [{self.remaining_steps} steps left]" if self.remaining_steps is not None else ""
        err_mm = self.dist_to_target_m * 1000.0 if math.isfinite(self.dist_to_target_m) else math.nan
        err_deg = self.orientation_error_deg if math.isfinite(self.orientation_error_deg) else 0.0
        if self.dry_run:
            verdict = (
                f"reachable, {self.steps_used} steps ({self.planned_path or 'auto'})"
                if self.status == "planned"
                else f"NOT reachable ({self.ik_error or self.stop_reason or 'rejected'})"
            )
            lines = [f"Move {self.arm} (dry run): {verdict}  target {goal}{left}"]
        elif self.steps_used == 0 and not self.reached:
            why = self.ik_error or self.note or self.stop_reason or "rejected"
            lines = [f"Move {self.arm}: NOT executed — target {goal} ({why}){left}"]
        elif self.dropped:
            lines = [f"Move {self.arm}: DROPPED — at {pose}  {self.steps_used} steps{left}"]
        elif self.reached and not self.blocked:
            lines = [
                f"Move {self.arm}: at {pose}  ±{err_mm:.0f} mm {err_deg:.0f}°  "
                f"{self.steps_used} steps ({self.path or 'auto'}){left}"
            ]
        else:
            tag = "BLOCKED" if (self.blocked or self.stop_reason == "tracking_error") else "short of target"
            lines = [
                f"Move {self.arm}: {tag} — at {pose}, {err_mm:.0f} mm / {err_deg:.0f}° "
                f"from {goal}  {self.steps_used} steps{left}"
            ]
        if self.note and not (self.steps_used == 0 and self.note in lines[0]):
            lines.append(f"  note: {self.note}")
        return "\n".join(lines)


@dataclass(frozen=True)
class Home:
    """Outcome of ``home``: ``reached`` when every joint is within 0.01 rad of start."""

    arm: str
    reached: bool
    max_joint_error_rad: float
    steps_used: int
    truncated: bool
    stop_reason: str | None = None
    note: str | None = None
    clearance_retreat_m: dict[str, float] = field(default_factory=dict)

    def __repr__(self) -> str:
        tag = "reached" if self.reached else f"incomplete ({self.stop_reason or 'short'})"
        base = (
            f"Home {self.arm}: {tag} (max_err={self.max_joint_error_rad:.3f} rad)  "
            f"{self.steps_used} steps"
        )
        return f"{base}\n  note: {self.note}" if self.note else base


@dataclass(frozen=True)
class Wait:
    """Outcome of ``wait``: holds pose for ``steps_used`` native actions (``still`` when ``until_scene_still`` settled)."""

    steps_used: int
    still: bool
    motion_detected: bool
    still_streak: int
    peak_pixel_diff: float
    stop_reason: str | None
    step: int | None
    step_limit: int | None
    remaining_steps: int | None
    truncated: bool

    def __repr__(self) -> str:
        left = f"  [{self.remaining_steps} steps left]" if self.remaining_steps is not None else ""
        return f"Wait: {self.steps_used} steps (still={self.still}){left}"


@dataclass(frozen=True)
class Gripper:
    """Outcome of ``gripper`` / ``set_gripper``.

    opening: 1.0 open, 0.0 closed. holding: opening > 0.01 after close (verify visually).
    width_m: estimated held width (m) after close, else None. ``arms`` holds per-arm dicts.
    """

    arm: str
    commanded: str
    opening: float
    holding: bool
    width_m: float | None
    steps_used: int
    step: int | None
    step_limit: int | None
    truncated: bool
    arms: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        rem = (
            f"  [{max(0, self.step_limit - self.step)} steps left]"
            if self.step is not None and self.step_limit is not None
            else ""
        )
        if self.commanded in ("closed", "close"):
            if self.holding and self.width_m is not None:
                desc = f"closed on ~{self.width_m * 100:.1f} cm (holding, opening {self.opening:.2f})"
            elif self.holding:
                desc = f"closed (holding, opening {self.opening:.2f})"
            else:
                desc = (
                    f"closed fully (empty, opening {self.opening:.2f} — "
                    "thin <3.5mm parts need visual check)"
                )
        else:
            gap_cm = (0.0023 + 0.1091 * self.opening) * 100.0
            desc = f"{self.commanded} {self.opening:.2f} (~{gap_cm:.1f} cm gap)"
        return f"Gripper {self.arm}: {desc}  {self.steps_used} steps{rem}"


@dataclass(frozen=True)
class WorldSpot(PerceptionResult):
    """3D world point from ``to_world`` (supports ``.xyz`` or ``x, y, z = spot``)."""

    xyz: tuple[float, float, float]
    camera: str
    pixel: tuple[float, float]
    method: str
    miss_m: float | None = None
    z_plane: float | None = None
    provenance: dict[str, Any] | None = field(default=None, kw_only=True)

    def __iter__(self):
        return iter(self.xyz)

    def __getitem__(self, idx: int) -> float:
        return self.xyz[idx]

    def __repr__(self) -> str:
        detail = (
            f"miss={self.miss_m * 1000:.1f}mm"
            if self.miss_m is not None
            else f"z={self.z_plane:.3f}m"
            if self.z_plane is not None
            else self.method
        )
        return (
            f"WorldSpot({_fmt_xyz(self.xyz)}, {self.method} {detail}, "
            f"{self.camera}@({self.pixel[0]:.1f}, {self.pixel[1]:.1f}))"
        )


@dataclass(frozen=True)
class Pick:
    """Outcome of ``pi0_pick``. ``success`` is a provisional lift heuristic; verify in wrist view."""

    success: bool
    instruction: str
    chunks_used: int
    left: dict[str, float]
    right: dict[str, float]
    monitored_arm: str
    budget_exhausted: bool
    truncated: bool


@dataclass(frozen=True)
class Nudge:
    """Outcome of ``nudge`` (status: completed | stopped | partial | rejected; ``achieved`` has ``dxyz`` m & angle deltas deg; ``stalled`` is kinematic stall, not force)."""

    arm: str
    frame: str
    status: str
    reached: bool
    stalled: bool
    stop_reason: str | None
    steps_used: int
    planned_steps: int
    final_xyz: tuple[float, float, float]
    pitch: float
    yaw: float
    roll: float
    dist_to_target_m: float
    orientation_error_deg: float
    achieved: dict[str, Any]
    holding: bool
    opening: float
    ik_error: str | None
    note: str | None
    truncated: bool
    arms: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FeatureAlignment:
    """Outcome of ``align_feature`` (``aligned`` when transverse error <= ``align_tol_m``; ``stroke_status``/``achieved_stroke_m`` report stroke)."""

    arm: str
    status: str
    aligned: bool
    reached: bool
    accepted: bool
    preview: bool
    stalled: bool
    stop_reason: str | None
    feature_xyz: tuple[float, float, float]
    target_xyz: tuple[float, float, float]
    axis: tuple[float, float, float]
    axial_gap_m: float
    transverse_delta: tuple[float, float, float]
    planned_dxyz: tuple[float, float, float]
    transverse_error_before_m: float
    transverse_error_after_m: float
    standoff_m: float | None
    stroke_status: str | None
    requested_stroke_m: float | None
    achieved_stroke_m: float | None
    align_steps_used: int
    stroke_steps_used: int
    steps_used: int
    planned_steps: int
    final_xyz: tuple[float, float, float]
    pitch: float
    yaw: float
    roll: float
    holding: bool
    opening: float
    ik_error: str | None
    note: str | None
    truncated: bool
    rim_contact_suspected: bool = False
    suggested_backoff_dxyz: tuple[float, float, float] | None = None
    arms: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DeltaGrasp:
    """Outcome of ``delta_grasp`` (``table_contact_stalled`` flags tabletop seating; ``closed_opening``/``retained_closure``/``holding``/``width_m`` report grasp)."""

    arm: str
    status: str
    aligned: bool
    reached: bool
    accepted: bool
    preview: bool
    stalled: bool
    table_contact_stalled: bool
    stop_reason: str | None
    target_xyz: tuple[float, float, float]
    axis: tuple[float, float, float]
    standoff_m: float
    overdrive_m: float
    contact_table: bool
    transverse_error_before_m: float
    transverse_error_after_m: float
    opening_before: float
    opening_after_preopen: float | None
    closed: bool
    closed_opening: float | None
    opening_after_lift: float | None
    retained_closure: bool
    holding: bool
    opening: float
    width_m: float | None
    lift_status: str | None
    preopen_steps_used: int
    align_steps_used: int
    approach_steps_used: int
    close_steps_used: int
    lift_steps_used: int
    steps_used: int
    planned_steps: int
    final_xyz: tuple[float, float, float]
    pitch: float
    yaw: float
    roll: float
    ik_error: str | None
    note: str | None
    truncated: bool
    arms: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VisualAlign:
    """Outcome of ``visual_servo`` / ``visual_align_and_insert`` (status: completed | partial | rejected)."""

    goal: str
    arm: str
    status: str
    reached: bool
    done: bool
    converged: bool
    contact_complete: bool
    stalled: bool
    stop_reason: str | None
    rounds_used: int
    steps_used: int
    step_allowance: int
    final_xyz: tuple[float, float, float]
    holding: bool
    policy: str | None
    rounds: list[dict[str, Any]]
    last_feedback: dict[str, Any] | None
    policy_error: str | None
    truncated: bool


@dataclass(frozen=True, repr=False)
class Segment(PerceptionResult):
    """Outcome of ``segment``: mask ``centroid`` (row, col), ``area_px``, ``score``, ``box``, ``provenance``."""

    found: bool
    centroid: tuple[int, int] | None
    area_px: int
    score: float | None
    box: Any
    camera: str
    provenance: dict[str, Any] | None = field(default=None, kw_only=True)


@dataclass(frozen=True, repr=False)
class WorldPoint(PerceptionResult):
    """Outcome of ``back_project``: visible surface point ``xyz`` (m), ``depth_m``, ``provenance``."""

    pixel: tuple[int, int]
    xyz: tuple[float, float, float]
    depth_m: float
    camera: str
    provenance: dict[str, Any] | None = field(default=None, kw_only=True)


@dataclass(frozen=True, repr=False)
class CameraRay(PerceptionResult):
    """Outcome of ``camera_ray``: camera ``origin`` (m) and unit world ``direction`` at ``pixel``."""

    camera: str
    pixel: tuple[float, float]
    origin: tuple[float, float, float]
    direction: tuple[float, float, float]
    provenance: dict[str, Any] | None = None


@dataclass(frozen=True, repr=False)
class PlanePoint(WorldPoint):
    """Outcome of ``ray_at_z``: ray intersection ``xyz`` (m) on horizontal plane ``z_plane``."""

    pixel: tuple[float, float]
    z_plane: float = 0.765


@dataclass(frozen=True, repr=False)
class PlaneCloud(PerceptionResult):
    """Outcome of ``rays_at_z``: ``count`` world ``xyz`` points (m) and ``center_xyz`` on ``z_plane``."""

    xyz: tuple[tuple[float, float, float], ...]
    center_xyz: tuple[float, float, float]
    count: int
    camera: str
    z_plane: float = 0.765
    grid_m: float | None = None
    provenance: dict[str, Any] | None = None


@dataclass(frozen=True, repr=False)
class ShapeMatch(PerceptionResult):
    """Outcome of ``match_shapes``: 3D ``center_xyz``/``heading_deg``/``grasp_yaw`` & SE(2) ``delta_xy_m``/``delta_yaw_deg``/``rms_error_m`` (``.map_point(xyz)``)."""

    center_xyz: tuple[float, float, float]
    heading_deg: float
    grasp_yaw: float
    length_m: float
    width_m: float
    anisotropy: float
    count: int
    camera: str
    z_plane: float
    matched: bool = False
    target_center_xyz: tuple[float, float, float] | None = None
    delta_xy_m: tuple[float, float] | None = None
    delta_yaw_deg: float | None = None
    rms_error_m: float | None = None
    provenance: dict[str, Any] | None = None

    def map_point(self, xyz: Sequence[float]) -> tuple[float, float, float]:
        """Map a world point on the source shape (e.g. off-centre grasp) via the fitted planar SE(2) transform."""
        if not self.matched or self.delta_xy_m is None or self.delta_yaw_deg is None:
            raise ValueError("map_point requires dst_mask registration (matched=True)")
        px, py, pz = _floats(xyz, 3, "xyz")
        cx, cy, _ = self.center_xyz
        dx, dy = self.delta_xy_m
        rad = math.radians(self.delta_yaw_deg)
        c_r, s_r = math.cos(rad), math.sin(rad)
        rx = px - cx
        ry = py - cy
        return (
            cx + dx + c_r * rx - s_r * ry,
            cy + dy + s_r * rx + c_r * ry,
            pz,
        )


@dataclass(frozen=True, repr=False)
class ElevationMap(PerceptionResult):
    """Outcome of ``stereo_elevation``: ``z`` (H×W m) & ``known`` mask on ``grid_m`` grid (``.at(x,y)``, ``.below(z)``, ``.above(z)``, ``.xy(r,c)``, ``.cell(x,y)``)."""

    z: Any
    known: Any
    x0: float
    y0: float
    grid_m: float
    method: str
    views: tuple[tuple[str, str], ...]
    provenance: dict[str, Any] | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """Grid ``(H, W)``."""
        return tuple(self.z.shape)  # type: ignore[return-value]

    @property
    def region(self) -> tuple[float, float, float, float]:
        """World ``(x0, x1, y0, y1)`` m."""
        h, w = self.z.shape
        return (self.x0, self.x0 + (w - 1) * self.grid_m, self.y0, self.y0 + (h - 1) * self.grid_m)

    def cell(self, x: float, y: float) -> tuple[int, int]:
        """Grid ``(row, col)`` of world ``(x, y)``; raises outside the map."""
        r = int(math.floor((float(y) - self.y0) / self.grid_m + 0.5))
        c = int(math.floor((float(x) - self.x0) / self.grid_m + 0.5))
        h, w = self.z.shape
        if not (0 <= r < h and 0 <= c < w):
            raise ValueError(f"({x:.4f}, {y:.4f}) lies outside the elevation map {self.region}")
        return r, c

    def xy(self, row: float, col: float) -> tuple[float, float]:
        """World ``(x, y)`` of grid cell ``(row, col)``."""
        return (self.x0 + float(col) * self.grid_m, self.y0 + float(row) * self.grid_m)

    def at(self, x: float, y: float) -> float | None:
        """Height (m) at world ``(x, y)``, None where no two views saw the surface."""
        r, c = self.cell(x, y)
        return float(self.z[r, c]) if bool(self.known[r, c]) else None

    def below(self, z: float) -> Any:
        """Bool mask of known cells lower than ``z`` (recesses)."""
        return (self.z < float(z)) & self.known

    def above(self, z: float) -> Any:
        """Bool mask of known cells at or above ``z`` (walls, islands, objects)."""
        return (self.z >= float(z)) & self.known

    def __repr__(self) -> str:
        import numpy as np

        k = np.asarray(self.known, dtype=bool)
        zr = (float(np.percentile(self.z[k], 5)), float(np.percentile(self.z[k], 95))) if k.any() else None
        return (
            f"ElevationMap(shape={self.shape}, region={tuple(round(v, 4) for v in self.region)}, "
            f"grid_m={self.grid_m}, method={self.method!r}, views={len(self.views)}, "
            f"known={float(k.mean()):.3f}, z_p5_p95={None if zr is None else tuple(round(v, 4) for v in zr)})"
        )


@dataclass(frozen=True, repr=False)
class CavityFit(PerceptionResult):
    """One placement in ``CavityMatch``: move ``source_center_xyz`` to ``center_xyz`` by ``delta_xy_m``/``delta_yaw_deg`` (``.map_point(xyz)``; ``alternatives`` runner-ups)."""

    name: str
    center_xyz: tuple[float, float, float]
    source_center_xyz: tuple[float, float, float]
    delta_xy_m: tuple[float, float]
    delta_yaw_deg: float
    score: float
    clearance: float
    wall_hug: float
    alternatives: tuple[tuple[float, float, float, float], ...] = ()
    provenance: dict[str, Any] | None = None

    def map_point(self, xyz: Sequence[float]) -> tuple[float, float, float]:
        """Map a world point on the source object (e.g. its grasp point) into the fitted cavity pose (z unchanged)."""
        px, py, pz = _floats(xyz, 3, "xyz")
        sx, sy, _ = self.source_center_xyz
        tx, ty, _ = self.center_xyz
        rad = math.radians(self.delta_yaw_deg)
        c_r, s_r = math.cos(rad), math.sin(rad)
        return (tx + c_r * (px - sx) - s_r * (py - sy), ty + s_r * (px - sx) + c_r * (py - sy), pz)


@dataclass(frozen=True, repr=False)
class CavityMatch(PerceptionResult):
    """Outcome of ``match_cavities``: ``fits[name]`` (also ``m[name]``), ``split_z``, ``margin``, ``ambiguous``."""

    fits: dict[str, CavityFit]
    split_z: float
    joint_score: float
    margin: float | None
    ambiguous: bool
    provenance: dict[str, Any] | None = None

    def __getitem__(self, name: str) -> CavityFit:
        return self.fits[name]


@dataclass(frozen=True, repr=False)
class TriangulatedPoint(PerceptionResult):
    """Outcome of ``triangulate``: 3D midpoint ``xyz`` (m), ray skew ``miss_m`` (<0.005 m typical), ``depths_m``."""

    xyz: tuple[float, float, float]
    miss_m: float
    cameras: tuple[str, str]
    pixels: tuple[tuple[float, float], tuple[float, float]]
    depths_m: tuple[float, float]
    provenance: dict[str, Any] | None = None


@dataclass(frozen=True)
class PixelPoint:
    """Outcome of ``project_point``: subpixel ``(row, col)``, ``depth_m``, and ``in_bounds``."""

    camera: str
    row: float
    col: float
    depth_m: float
    in_bounds: bool


@dataclass(frozen=True)
class IKSolution:
    """Outcome of ``ik``: 0-step URDF IK check (``ok`` reachable & clear; ``min_margin_rad`` limit headroom; ``flipped_jaw`` 180-deg jaw roll)."""

    ok: bool
    collides: bool
    joints: tuple[float, ...]
    pose: Pose
    pos_err_m: float
    rot_err_deg: float
    min_margin_rad: float
    joint_margins_rad: tuple[float, ...]
    max_delta_rad: float
    flipped_jaw: bool = False
    reason: str | None = None


@dataclass(frozen=True)
class DualIKSolution:
    """Outcome of ``ik_both``: joint bimanual URDF kinematics and envelope check (0 steps)."""

    ok: bool
    collides: bool
    clearance_m: float
    violations: tuple[str, ...]
    left: IKSolution
    right: IKSolution
    reason: str | None


@dataclass(frozen=True)
class ViewSolution:
    """Outcome of ``view_pose``: 0-step reachable, unoccluded wrist-camera stereo vantage."""

    ok: bool
    arm: str
    camera: str
    pose: Pose | None
    joints: tuple[float, ...]
    pixel: tuple[float, float] | None
    depth_m: float
    parallax_deg: float
    clearance_m: float
    occluded: bool
    min_margin_rad: float
    max_delta_rad: float
    reason: str | None = None


@dataclass(frozen=True, repr=False)
class ObjectPose(PerceptionResult):
    """Outcome of ``locate``: 3D footprint ``center_xyz``, ``top_z``, ``height_m``, ``length_m``/``width_m``, ``grasp_yaw``."""

    found: bool
    center_xyz: tuple[float, float, float] | None
    top_z: float | None
    height_m: float | None
    length_m: float | None
    width_m: float | None
    long_axis_deg: float | None
    grasp_yaw: float | None
    score: float | None
    centroid: tuple[int, int] | None
    area_px: int
    camera: str
    note: str | None
    provenance: dict[str, Any] | None = field(default=None, kw_only=True)


STATEFUL_TOOLS = frozenset({"move_pose", "move_pose_both", "grip", "home", "wait", "pi0_pick", "motion_execute",
                            "try_grasp", "intent_execute", "grasp_step", "operation_resume",
                            "nudge", "visual_align_and_insert", "visual_servo", "align_feature",
                            "delta_grasp"})


def _has_provenance(value: Any) -> bool:
    if isinstance(value, PerceptionResult):
        return True
    if isinstance(value, Mapping):
        return value.get("provenance") is not None
    return getattr(value, "provenance", None) is not None


def _extract_xyz(value: Any, name: str) -> tuple[float, float, float]:
    raw: Any
    if isinstance(value, Mapping):
        for field_name in ("xyz", "world_xyz", "center_xyz"):
            if value.get(field_name) is not None:
                raw = value[field_name]
                break
        else:
            raise ValueError(f"{name} mapping must contain 'xyz'")
    elif getattr(value, "xyz", None) is not None:
        raw = value.xyz
    elif getattr(value, "center_xyz", None) is not None:
        raw = value.center_xyz
    else:
        raw = value
    vals = _floats(raw, 3, name)
    return (vals[0], vals[1], vals[2])


def _floats(value: Any, n: int, name: str) -> tuple[float, ...]:
    try:
        vals = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be {n} numbers, got {value!r}") from exc
    if len(vals) != n or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{name} must be {n} finite numbers, got {value!r}")
    return vals


def _tuple3(value: Any) -> tuple[float, float, float]:
    try:
        vals = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        vals = ()
    if len(vals) != 3:
        return (math.nan, math.nan, math.nan)
    return vals  # type: ignore[return-value]


def _calibration_provenance(snapshot: dict[str, Any], camera: str) -> dict[str, Any]:
    """Describe the capture used for a camera matrix without asserting currency."""
    image = (snapshot.get("images") or {}).get(camera) or {}
    out = {
        key: deepcopy(snapshot.get(key))
        for key in (
            "session_id", "observation_id", "source_id", "step", "native_steps",
            "source_freshness", "aligned",
        )
    }
    out.update(
        schema="codeaspolicy.calibration.v1",
        camera=camera,
        image_source_id=image.get("source_id"),
        calibration_source_id=image.get("calibration_source_id"),
        calibration_method=image.get("calibration_method"),
    )
    return out


def _arm(name: Any) -> str:
    if name not in ("left", "right"):
        raise ValueError(f"arm must be 'left' or 'right', got {name!r}")
    return str(name)


_CAMERA_ALIASES: dict[str, str] = {
    "head": "cam_head",
    "left_wrist": "cam_left_wrist",
    "right_wrist": "cam_right_wrist",
    "left": "cam_left_wrist",
    "right": "cam_right_wrist",
}


def _camera(name: Any, cameras: tuple[str, ...]) -> str:
    if name not in cameras:
        raise ValueError(f"camera must be one of {cameras}, got {name!r}")
    return str(name)


def _resolve_camera(name: Any, cameras: tuple[str, ...]) -> str:
    if name in cameras:
        return str(name)
    if isinstance(name, str):
        mapped = _CAMERA_ALIASES.get(name.strip())
        if mapped in cameras:
            return mapped
    raise ValueError(f"camera must be one of {cameras} (or head/left_wrist/right_wrist), got {name!r}")


def _command(value: Any, *, allow_keep: bool) -> int:
    """A gripper command: 1 closes, -1 opens, 0 keeps (``move_to`` only)."""
    allowed = (-1, 0, 1) if allow_keep else (-1, 1)
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if number not in allowed:
        words = "1 (close), -1 (open) or 0 (keep)" if allow_keep else "1 (close) or -1 (open)"
        raise ValueError(f"gripper must be {words}, got {value!r}")
    return int(number)


def _scalar(value: Any, default: float = 0.0) -> float:
    """First element of a possibly nested one-value sequence (``[0.97]``, a numpy array)."""
    for _ in range(4):
        if value is None or isinstance(value, (int, float)):
            break
        try:
            value = next(iter(value))
        except (TypeError, StopIteration):
            break
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _sequence(value: Any) -> tuple[float, ...]:
    """A list or numpy array as a tuple of floats; ``()`` when it is neither."""
    if value is None:
        return ()
    try:
        return tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return ()


def _rotation(quat: Sequence[float]) -> list[list[float]]:
    """[w, x, y, z] to a 3x3 rotation (rows)."""
    w, x, y, z = (float(v) for v in quat)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def gripper_angles(quat: Sequence[float]) -> tuple[float, float, float]:
    """(pitch, yaw, roll) in degrees of an end-effector quaternion [w, x, y, z].

    The end-effector link's x axis is the pointing direction and its y axis the
    line the fingers close along; the orientation is ``Rz(90 + yaw) Ry(pitch)
    Rx(roll)`` (the starting pose is 0, 0, 0: pointing away from the robot,
    level, fingers side by side).  Within a degree of straight down, yaw and
    roll turn about the same axis: yaw carries their difference, roll reads 0.
    """
    r = _rotation(quat)
    point = (r[0][0], r[1][0], r[2][0])
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -point[2]))))
    if math.hypot(point[0], point[1]) < math.sin(math.radians(1.0)):  # within 1 degree
        jaw = (r[0][1], r[1][1])
        return pitch, _wrap(math.degrees(math.atan2(-jaw[1], -jaw[0]))), 0.0
    yaw = math.degrees(math.atan2(point[1], point[0])) - 90.0
    a, p = math.radians(90.0 + yaw), math.radians(pitch)
    ca, sa, cp, sp = math.cos(a), math.sin(a), math.cos(p), math.sin(p)
    base = [[ca * cp, -sa, ca * sp], [sa * cp, ca, sa * sp], [-sp, 0.0, cp]]  # Rz(a) Ry(p)
    # rest = base^T r is a rotation about x by roll: read it off its (2,1) and (1,1) entries
    r21 = sum(base[k][2] * r[k][1] for k in range(3))
    r11 = sum(base[k][1] * r[k][1] for k in range(3))
    return pitch, _wrap(yaw), _wrap(math.degrees(math.atan2(r21, r11)))


def _arm_state(raw: dict[str, Any], name: str) -> ArmState:
    pose = _sequence(raw.get(f"{name}_ee_pose"))
    if len(pose) != 7:
        pose = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    r = _rotation(pose[3:])
    tcp = tuple(pose[i] + r[i][0] * TCP_OFFSET for i in range(3))
    pitch, yaw, roll = gripper_angles(pose[3:])
    return ArmState(
        tcp_pos=tcp,  # type: ignore[arg-type]
        pitch=round(pitch, 2),
        yaw=round(yaw, 2),
        roll=round(roll, 2),
        eef_pos=pose[:3],  # type: ignore[arg-type]
        eef_quat=pose[3:],  # type: ignore[arg-type]
        gripper=_scalar(raw.get(f"{name}_ee_joint_state")),
        joints=_sequence(raw.get(f"{name}_arm_joint_state")),
    )


def _angle(value: Any, name: str) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number of degrees or None, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


_PICK_ARM_KEYS = (
    "start_eef_z",
    "min_eef_z",
    "peak_eef_z",
    "peak_lift_m",
    "start_gripper",
    "final_gripper",
)


def _pick_arm(raw: Any) -> dict[str, float]:
    raw = raw if isinstance(raw, dict) else {}
    return {key: float(raw.get(key, math.nan)) for key in _PICK_ARM_KEYS}


# ---------------------------------------------------------------------------
# The robot
# ---------------------------------------------------------------------------


class RobodojoRobot(ObjectEvidenceMixin, IntentMixin, CoordinationMixin, RobotBase):
    """The RoboDojo dual-arm station: two 6-DoF ARX-X5 arms with parallel grippers at a table.

    World frame (m): ``"left"`` arm (``robo.LEFT``) at ``-x`` (left in ``cam_head``),
    ``"right"`` (``robo.RIGHT``) at ``+x``, ``+y`` away, ``+z`` up; bases at ``x = ±0.30, y = -0.45``,
    table at ``z = 0.765``. State/``Pose`` orientations are unit quaternions ``[w, x, y, z]``.

    Targets drive the GRASP POINT ``state().left.tcp_pos`` (finger-pad centre) with degrees
    ``pitch`` (0 level, 90 straight down), ``yaw`` (0 away, +90 left, -90 right), ``roll`` (about
    pointing axis; 0 side-by-side). Pointing straight down, fingers close along ``yaw`` degrees
    from +x (counter-clockwise
    seen from above): ``locate``'s ``grasp_yaw`` is that line across an
    object's narrow side.  The table
    surface is at z = 0.765.

    Gripper COMMANDS are signed: ``robo.CLOSE`` (1), ``robo.OPEN`` (-1), ``robo.KEEP`` (0)
    (``move_both`` uses ``'close'/'open'/'keep'``; motion grip acts from the first step).
    MEASUREMENTS (``state().left.gripper``, ``Gripper.opening``) read 1.0 open, 0.0 closed.

    Every native action (one step of ``move_to``, ``set_gripper`` or
    ``home``, one VLA action) counts against the episode's
    native-action budget; when spent, ``state().truncated`` is True and motions raise ``EpisodeFinished``.

    Perception is camera based: a fixed head camera (``cam_head``, the whole
    table) and one wrist camera per arm (``cam_left_wrist``,
    ``cam_right_wrist``), 640x480 each.  ``locate`` finds an object by a text
    prompt and measures it in 3D (centre, top, footprint, heading);
    ``segment`` / ``back_project`` give a mask centroid and the world point at
    one pixel.  Object poses are never given.

    The frozen Pi0.5 VLA (``pi0_pick``) is a learned dual-arm policy trained on
    demonstrations of this benchmark's tasks.
    """

    ARMS: tuple[str, str] = ("left", "right")
    LEFT: str = "left"
    RIGHT: str = "right"
    CLOSE: int = 1
    OPEN: int = -1
    KEEP: int = 0

    #: Rendered as the result-type section of the API reference (not a constant).
    RESULT_TYPES: ClassVar[tuple[type, ...]] = (
        State,
        ArmState,
        Move,
        Gripper,
        Home,
        Wait,
        WorldSpot,
        ObjectPose,
        Pick,
        Nudge,
        DeltaGrasp,
        FeatureAlignment,
        VisualAlign,
        Segment,
        WorldPoint,
        CameraRay,
        PlanePoint,
        PlaneCloud,
        ShapeMatch,
        ElevationMap,
        CavityMatch,
        CavityFit,
        TriangulatedPoint,
        PixelPoint,
        IKSolution,
        DualIKSolution,
        ViewSolution,
    )
    NAME: ClassVar[str] = "robodojo"
    #: No success flag while the episode runs (RPent keeps it from its planner
    #: too) and no recorded world maps: neither member is in the reference.
    ABSENT_MEMBERS: ClassVar[frozenset[str]] = frozenset({"done", "world_map"})
    CAMERAS: ClassVar[tuple[str, ...]] = ("cam_head", "cam_left_wrist", "cam_right_wrist")
    IMAGE_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {
        ("cam_head", "high"): "cam_head.png",
        ("cam_left_wrist", "high"): "cam_left_wrist.png",
        ("cam_right_wrist", "high"): "cam_right_wrist.png",
    }
    # RoboDojo records no depth or world-map artifacts: depth is only reachable
    # through ``back_project`` on a pinned observation.
    WORLD_MAP_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {}
    # RPent embeds all three views in every ``view_env_state``; keep parity.
    ON_MOTION_IMAGES: ClassVar[tuple[str, ...]] = (
        "cam_head.png",
        "cam_left_wrist.png",
        "cam_right_wrist.png",
    )
    STATEFUL_TOOLS: ClassVar[frozenset[str]] = STATEFUL_TOOLS
    #: The frozen Pi0.5 pick (hidden and refused under the no-VLA primitive set).
    VLA_PRIMITIVES: ClassVar[tuple[str, ...]] = ("pi0_pick",)
    #: External visual-delta VLM primitives (hidden in prompt unless configured).
    DELTA_VLA_PRIMITIVES: ClassVar[tuple[str, ...]] = ("visual_align_and_insert", "visual_servo")
    #: Redundant multi-turn grasp ceremony / preview / low-level helpers hidden in default prompt.
    INTENT_HIDDEN_METHODS: ClassVar[frozenset[str]] = frozenset({
        "artifact",
        "observe",
        "begin_grasp",
        "grasp_step",
        "grasp_status",
        "align_local",
        "preview_align_feature",
        "preview_delta_grasp",
        "operation_status",
        "resume_operation",
        "goto",
        "both",
        "gripper",
        "look",
        "to_world",
        "to_pixel",
        "camera",
    })
    #: Orthogonal Slim API surface (~14 methods; all other methods remain callable at runtime).
    SLIM_VISIBLE_METHODS: ClassVar[frozenset[str]] = frozenset({
        "task",
        "state",
        "image",
        "camera",
        "look",
        "to_world",
        "to_pixel",
        "stereo_elevation",
        "match_cavities",
        "locate",
        "goto",
        "both",
        "gripper",
        "home",
        "wait",
    })
    SLIM_EXCEPTIONS: ClassVar[tuple[type[BaseException], ...]] = (
        NotExecuted,
        Blocked,
        Dropped,
    )
    SLIM_DOC_OVERRIDES: ClassVar[dict[str, str]] = {
        "task": "Authoritative task instruction for this layout.",
        "state": "Current state of both arms (`left`/`right` TCP [x,y,z], `pitch`/`yaw`/`roll` deg, `gripper` 0..1).",
        "image": "Current RGB `uint8` array `(480, 640, 3)`; pixels are `(row, col)`.",
        "look": "Capture/attach view(s) in 0 steps (`'cam_head'|'cam_left_wrist'|'cam_right_wrist'|'all'|list`); `grid=True`, `crop=(r0,c0,r1,c1)`, `zoom`, `marks=[(r,c,'t')|('world',xyz,'t')]`, `tile=True`.",
        "to_world": "Map `(row, col)` to 3D `WorldSpot` (0 steps): `pair=(cam2, rc2)` triangulates; `z=...` intersects plane (default `0.765`).",
        "goto": "Move `arm` (`'left'|'right'`) TCP to `xyz` and/or `by=(dx,dy,dz)`; omitted angles keep current; `grip='open'|'close'|None|0..1`; `path='auto'|'line'|'swing'`; `dry_run=True` (0 steps); `contact=True` (<=6.5 cm delta + stall stop + table touch); `gentle=True` (low-impact carry). Raises `NotExecuted`/`Blocked`/`Dropped`.",
        "both": "Move both arms on one clock (`max` steps, 3D clearance checked); `left`/`right`: `None` or `goto`-kwargs dict (or `{'grip':...}`); `keep_relative=True` holds rigid inter-arm pose; `dry_run=True` (0 steps). Raises `NotExecuted`/`Blocked`/`Dropped`.",
        "gripper": "Close/open `'left'`, `'right'`, or `'both'` (`'close'|'open'|0..1`); returns `Gripper` (`.opening`, `.width_m`, `.holding`). Raises `Blocked` if wedged.",
        "home": "Lift clear if low and return `'left'`, `'right'`, or `'both'` to start pose (`open_gripper=True` opens first).",
        "wait": "Hold pose for `steps` native actions (`until_scene_still=True` stops once still).",
        "stereo_elevation": "0-step height map `z(x, y)` over `(x_min, x_max, y_min, y_max)` from >=2 `robo.state()` views.",
        "match_cavities": "0-step non-overlapping cavity fit of `name -> (N, 2|3)` world footprints on `elevation`.",
    }
    #: Concise docstring overrides for inherited mixin methods under ``intent_only=True``.
    INTENT_DOC_OVERRIDES: ClassVar[dict[str, str]] = {
        "execute_motion": (
            "Execute coarse C2 motion for one/both arms (no once(); completed IDs never replay).\n\n"
            "left/right: xyz, Pose, or {'xyz', 'angles': [p,y,r]} (omitted holds). interaction: 'free'|'approach'|"
            "'contact'. waypoints=[...] joins C2 legs; directions/holding ('keep'|'empty'|'retain')/completion/"
            "constraints (max_tilt_deg/z_bounds/keep_out/corridor_m/geometry)/max_steps/reserve_steps/preview=True; "
            "resume via resume_motion(intent_id)."
        ),
        "motion_status": "Read motion intent state (0 steps).",
        "resume_motion": "Resume intent_id from measured state; max_steps raises cumulative cap.",
        "motion_capabilities": "Report controller capabilities (speed_control, continuous_trajectory, force_*).",
        "object_ref": "Register session-local logical object reference (0 steps; not identity proof).",
        "observe_hold": (
            "Check held features vs post-close baseline (0 steps): 'following'|'relative_motion' (3D), "
            "'image_consistent'|'image_relative_motion' (2D), 'conflicting_evidence', or 'unknown' (reset=True on new close)."
        ),
        "snapshot": "Read latest observation metadata (step, observation_id, aligned); refresh=True captures new.",
        "action_receipt": "Return execution receipt(s) for action_id (or all if None).",
        "reconcile": "Reconcile pending/unknown receipts against latest observation before resuming.",
    }
    #: VLA sentences of the remaining docstrings, removed from the no-VLA reference.
    VLA_REFERENCE_EDITS: ClassVar[tuple[tuple[str, str], ...]] = (
        (
            "    ``home``, one VLA action) counts against the episode's\n",
            "    ``home``) counts against the episode's\n",
        ),
        (
            "\n\n    The frozen Pi0.5 VLA (``pi0_pick``) is a learned dual-arm policy trained on\n"
            "    demonstrations of this benchmark's tasks.",
            "",
        ),
    )
    #: SAM3 / mask-or-depth perception primitives hidden under ``no-sam``.
    SAM_PRIMITIVES: ClassVar[tuple[str, ...]] = ("locate", "segment", "back_project")
    #: Docstring edits applied after ``VLA_REFERENCE_EDITS`` under ``no-sam``.
    SAM_REFERENCE_EDITS: ClassVar[tuple[tuple[str, str], ...]] = (
        (
            "    seen from above): ``locate``'s ``grasp_yaw`` is that line across an\n"
            "    object's narrow side.  The table\n",
            "    seen from above), across an object's narrow side.  The table\n",
        ),
        (
            "``locate`` finds an object by a text\n"
            "    prompt and measures it in 3D (centre, top, footprint, heading);\n"
            "    ``segment`` / ``back_project`` give a mask centroid and the world point at\n"
            "    one pixel.",
            "``camera_meta`` gives calibrated intrinsics and extrinsics; inspect\n"
            "    ``image`` / ``crop_grid`` to find ``(row, col)`` features or masks, then map them\n"
            "    into 3D with ``ray_at_z`` / ``rays_at_z`` / ``match_shapes`` on a known plane, ``stereo_elevation`` /\n"
            "    ``match_cavities`` for recess height maps, or ``triangulate`` /\n"
            "    ``observe_object`` across two views.",
        ),
        (
            "    Accept a locate/segment/back_project or object-evidence result from this session.\n",
            "    Accept a snapshot-bound geometry or object-evidence result from this session.\n",
        ),
        (
            "    Omit landmarks to acquire distinctive material features inside text masks and match\n"
            "    against the frozen keyframe.",
            "    Supply ``landmarks`` on the initial capture to seed the frozen keyframe, then match\n"
            "    against that keyframe.",
        ),
        (
            "    Pair ``step`` with ``observation_id`` in ``segment`` / ``back_project``.",
            "    Pair ``step`` with ``observation_id`` in ``crop_grid`` / ``ray_at_z`` / ``triangulate``.",
        ),
        (
            "    ``holding`` is not proof of identity: confirm lift in wrist view or ``locate``.",
            "    ``holding`` is not proof of identity: confirm lift in wrist view or ``observe_hold``.",
        ),
    )
    SUMMARY_KEYS: ClassVar[tuple[str, ...]] = (
        "success",
        "reached",
        "dist_to_target_m",
        "orientation_error_deg",
        "final_xyz",
        "path",
        "planned_path",
        "status",
        "stop_reason",
        "recoverable",
        "note",
        "blocked",
        "steps_used",
        "trajectory",
        "max_joint_error_rad",
        "holding",
        "opening",
        "width_m",
        "chunks_used",
        "ik_error",
        "found",
        "score",
        "centroid_rc",
        "center_xyz",
        "top_z",
        "grasp_yaw",
        "world_xyz",
        "xyz",
        "camera",
        "cameras",
        "pixel",
        "pixels",
        "origin",
        "direction",
        "miss_m",
        "depth_m",
        "depths_m",
        "z_plane",
        "grid_m",
        "count",
        "heading_deg",
        "anisotropy",
        "matched",
        "target_center_xyz",
        "delta_xy_m",
        "delta_yaw_deg",
        "rms_error_m",
        "truncated",
        "step",
        "phase",
        "retained",
        "closure_obstructed",
        "thin_or_unobstructed_closure",
        "needs_visual_confirmation",
        "planned_step_bound",
        "tracking",
        "stalled",
        "planned_steps",
        "rounds_used",
        "converged",
        "done",
        "aligned",
        "accepted",
        "preview",
        "axial_gap_m",
        "transverse_delta",
        "planned_dxyz",
        "transverse_error_before_m",
        "transverse_error_after_m",
        "stroke_status",
        "achieved_stroke_m",
        "align_steps_used",
        "stroke_steps_used",
        "table_contact_stalled",
        "closed",
        "closed_opening",
        "opening_after_lift",
        "retained_closure",
        "lift_status",
        "preopen_steps_used",
        "approach_steps_used",
        "close_steps_used",
        "lift_steps_used",
        "still",
        "motion_detected",
        "still_streak",
        "peak_pixel_diff",
        "remaining_episode_steps",
        "remaining_steps",
    )

    # -- observation --------------------------------------------------------

    @property
    def task(self) -> str:
        """The task instruction the benchmark generated for this layout (authoritative).

        Read it before planning.
        """
        return super().task

    @property
    def done(self) -> bool:
        """Absent (not in the API reference): there is no success flag to read.

        It raises instead of returning False, which a ``while not robo.done``
        loop carried over from another robot would spin on until the budget
        is gone.  ``AttributeError`` also makes ``hasattr(robo, "done")`` false.
        """
        raise AttributeError(
            "RoboDojo reports no task success while the episode runs: there is no robo.done; "
            "judge progress from the images and the robot state"
        )

    def _reported_success(self) -> bool:
        return False

    def state(self, step: int = -1) -> State:
        """Read recorded state of both arms (``-1`` = latest, ``0`` = initial)."""
        return super().state(step)

    def image(self, camera: str = "cam_head", *, resolution: str = "high", step: int = -1) -> Any:
        """Load recorded RGB ``uint8`` array ``(480, 640, 3)`` for ``cam_head`` / ``cam_left_wrist`` / ``cam_right_wrist``.

        Pixels are ``(row, col)`` (row 0 top, col 0 left).
        Pair ``step`` with ``observation_id`` in ``segment`` / ``back_project``.
        """
        return super().image(camera, resolution=resolution, step=step)

    def world_map(
        self, camera: str = "cam_head", *, resolution: str = "high", step: int = -1
    ) -> Any:
        """Absent (not in the API reference): no per-pixel world maps are recorded."""
        raise ValueError(
            "RoboDojo records no world maps; use back_project(row, col, camera) per pixel"
        )

    def _camera_snapshot(
        self, step: int, observation_id: str | None,
    ) -> tuple[dict[str, Any] | None, int]:
        """Resolve a source capture while retaining legacy recorded-step reads."""
        step = int(step)
        if not self._supports_observation_snapshots:
            if observation_id is not None:
                raise NotImplementedError(
                    "This backend cannot bind calibration to an observation_id"
                )
            return None, step
        if step != -1:
            recorded = self._readonly(self.STATE_TOOL, {"step": step})
            snapshot = deepcopy(recorded.get("observation") or {})
            if not snapshot.get("observation_id"):
                raise ValueError("Recorded step has no observation identity")
            if observation_id is not None and observation_id != snapshot["observation_id"]:
                raise ValueError("step and observation_id refer to different observations")
            # A source can appear in multiple records. Preserve the requested record's
            # state/calibration instead of resolving the ID through the latest cache entry.
            snapshot["state"] = deepcopy(recorded.get("state") or {})
            snapshot["image_state"] = deepcopy(snapshot["state"].get("image_state") or {})
            snapshot["cameras"] = deepcopy(snapshot["state"].get("cameras") or {})
            return snapshot, int(snapshot["step"])
        if observation_id is not None:
            snapshot = self._perception_snapshot(observation_id)
            return snapshot, int(snapshot["step"])
        snapshot = self._perception_snapshot(observation_id)
        return snapshot, int(snapshot["step"])

    def camera_meta(
        self, camera: str = "cam_head", *, step: int = -1,
        observation_id: str | None = None,
    ) -> dict[str, Any]:
        """Return camera calibration dict (``shape``, ``intrinsic_matrix``, ``extrinsic_matrix``, ``has_depth``, ``provenance``)."""
        camera = _camera(camera, self.CAMERAS)
        snapshot, step = self._camera_snapshot(step, observation_id)
        payload = self._readonly(self.STATE_TOOL, {"step": step})
        cameras = (payload.get("state") or {}).get("cameras") or {}
        result = deepcopy(cameras.get(camera) or {})
        if snapshot is not None:
            result["provenance"] = _calibration_provenance(snapshot, camera)
        return result

    def show(self, camera: str = "cam_head") -> None:
        """Attach current image of ``camera`` (or ``"all"`` for all three views) to this turn's feedback."""
        super().show(camera)

    def artifact(self, name: str, *, step: int = -1) -> bytes:
        """Return raw bytes of a recorded artifact (``cam_head.png``, ``cam_left_wrist.png``, ``cam_right_wrist.png``)."""
        return super().artifact(name, step=step)

    def _auto_observation_id(self) -> str | None:
        """Return current synchronized observation_id without manual ceremony."""
        if not self._supports_observation_snapshots:
            return None
        try:
            current = self.perception_is_current()
        except Exception:
            current = False
        try:
            snap = self.snapshot(refresh=not current)
            oid = snap.get("observation_id")
            return str(oid) if oid else None
        except Exception:
            return getattr(self, "_latest_observation_id", None)

    def camera(self, camera: str = "cam_head") -> dict[str, Any]:
        """Current camera calibration dict (``shape``, ``intrinsic_matrix`` 3x3, ``extrinsic_matrix`` 4x4 cam-to-world)."""
        cam = _resolve_camera(camera, self.CAMERAS)
        return self.camera_meta(cam, observation_id=self._auto_observation_id())

    def look(
        self,
        cams: str | Sequence[str] = "cam_head",
        *,
        grid: bool = False,
        crop: Sequence[int] | None = None,
        zoom: int = 2,
        marks: Sequence[Any] = (),
        tile: bool = False,
        step_px: int = 25,
    ) -> Any:
        """Capture and attach current camera view(s) immediately (0 steps).

        ``cams``: ``'cam_head'``, ``'cam_left_wrist'``, ``'cam_right_wrist'``, ``'all'``, or a list.
        ``grid=True`` draws ``(row, col)`` rulers; ``crop=(r0, c0, r1, c1)`` + ``zoom`` enlarges a region;
        ``marks`` draws ``(r, c)``, ``(r, c, 'tag')``, or ``('world', (x,y,z), 'tag')``; ``tile=True`` joins views.
        """
        import numpy as np
        from PIL import Image, ImageDraw

        if isinstance(cams, str):
            cam_list = list(self.CAMERAS) if cams.strip() == "all" else [_resolve_camera(cams, self.CAMERAS)]
        elif isinstance(cams, Sequence):
            cam_list = [_resolve_camera(c, self.CAMERAS) for c in cams]
            if not cam_list:
                raise ValueError("cams sequence must not be empty")
        else:
            raise ValueError(f"cams must be a camera name, 'all', or sequence, got {cams!r}")

        obs_id = self._auto_observation_id()
        img_step = -1
        if obs_id is not None:
            try:
                _, img_step = self._camera_snapshot(-1, obs_id)
            except Exception:
                img_step = -1

        rendered: list[Any] = []
        for cam in cam_list:
            pts_rc: list[tuple[float, float]] = []
            labels: list[tuple[float, float, str]] = []
            for idx, item in enumerate(marks):
                if (
                    isinstance(item, (tuple, list))
                    and len(item) >= 2
                    and item[0] == "world"
                ):
                    w_pt = _extract_xyz(item[1], "world mark")
                    tag = str(item[2]) if len(item) >= 3 else str(idx)
                    proj = self.project_point(w_pt, camera=cam, observation_id=obs_id)
                    if proj is not None and proj.in_bounds:
                        pts_rc.append((proj.row, proj.col))
                        labels.append((proj.row, proj.col, tag))
                elif isinstance(item, (tuple, list)) and len(item) == 3 and isinstance(item[2], str):
                    r_m, c_m = _floats(item[:2], 2, "mark")
                    pts_rc.append((r_m, c_m))
                    labels.append((r_m, c_m, item[2]))
                elif isinstance(item, (tuple, list)) and len(item) == 2:
                    r_m, c_m = _floats(item, 2, "mark")
                    pts_rc.append((r_m, c_m))
                else:
                    raise ValueError(
                        "each mark must be (row, col), (row, col, label) or ('world', (x,y,z), label)"
                    )

            if grid or crop is not None or pts_rc:
                eff_scale = int(zoom) if crop is not None else 1
                arr = self.crop_grid(
                    cam,
                    box=crop,
                    step_px=step_px,
                    points=pts_rc,
                    scale=max(1, eff_scale),
                    observation_id=obs_id,
                )
                if labels:
                    pil_img = Image.fromarray(arr)
                    draw = ImageDraw.Draw(pil_img)
                    r0 = int(crop[0]) if crop is not None else 0
                    c0 = int(crop[1]) if crop is not None else 0
                    h_raw, w_raw = (
                        (int(crop[2]) - r0, int(crop[3]) - c0)
                        if crop is not None
                        else (480, 640)
                    )
                    sc = max(1, min(int(eff_scale), 640 // max(1, h_raw, w_raw))) if eff_scale > 1 else 1
                    for pr, pc, txt in labels:
                        if txt and not txt.isdigit():
                            x_c = 36 + int((pc - c0) * sc)
                            y_c = 26 + int((pr - r0) * sc)
                            tx = max(36, min(pil_img.width - len(txt) * 6 - 2, x_c + 8))
                            ty = max(27, min(pil_img.height - 12, y_c - 11))
                            draw.rectangle([(tx - 1, ty - 1), (tx + len(txt) * 6 + 1, ty + 9)], fill=(0, 0, 0))
                            draw.text((tx, ty), txt, fill=(255, 240, 96))
                    arr = np.asarray(pil_img, dtype=np.uint8)
            else:
                raw = np.asarray(self.image(cam, step=img_step), dtype=np.uint8)[:, :, :3]
                arr = raw.copy()
            rendered.append((cam, arr))

        if tile and len(rendered) > 1:
            header_h = 22
            max_h = max(im.shape[0] for _, im in rendered) + header_h
            total_w = sum(im.shape[1] for _, im in rendered) + 4 * (len(rendered) - 1)
            canvas = Image.new("RGB", (total_w, max_h), (20, 22, 26))
            draw = ImageDraw.Draw(canvas)
            x_off = 0
            for cam, im in rendered:
                draw.text((x_off + 6, 4), cam, fill=(230, 235, 245))
                canvas.paste(Image.fromarray(im), (x_off, header_h))
                x_off += im.shape[1] + 4
            tiled = np.asarray(canvas, dtype=np.uint8)
            cb = getattr(self, "_display_callback", None)
            if callable(cb):
                cb(tiled)
            else:
                for cam, _ in rendered:
                    self.show(cam)
            return tiled

        cb = getattr(self, "_display_callback", None)
        if callable(cb):
            for _, im in rendered:
                cb(im)
        else:
            for cam, _ in rendered:
                self.show(cam)
        return rendered[0][1] if len(rendered) == 1 else tuple(im for _, im in rendered)

    def to_world(
        self,
        camera: str,
        rc: Sequence[float],
        *,
        z: float | None = None,
        pair: tuple[str, Sequence[float]] | None = None,
        max_miss_m: float = 0.025,
        observation_id: str | None = None,
    ) -> WorldSpot:
        """Map pixel ``(row, col)`` of ``camera`` to 3D world ``WorldSpot`` (0 steps).

        - ``pair=(cam2, (row2, col2))``: true two-view triangulation (preferred for unknown height; checks ``miss_m <= max_miss_m``).
        - ``z=0.790``: intersect pixel ray with horizontal plane ``world_z = z`` (default ``0.765`` table top when both ``pair`` and ``z`` are omitted).
        """
        cam1 = _resolve_camera(camera, self.CAMERAS)
        r1, c1 = _floats(rc, 2, "rc")
        obs_id = observation_id if observation_id is not None else self._auto_observation_id()
        if pair is not None:
            if z is not None:
                raise ValueError("pass either pair=(cam2, rc2) or z=..., not both")
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("pair must be (camera2, (row2, col2))")
            cam2 = _resolve_camera(pair[0], self.CAMERAS)
            tri = self.triangulate(
                cam1, (r1, c1), cam2, pair[1], observation_id=obs_id, max_miss_m=max_miss_m
            )
            return WorldSpot(
                xyz=tri.xyz,
                camera=cam1,
                pixel=(r1, c1),
                method="triangulate",
                miss_m=tri.miss_m,
                provenance=tri.provenance,
            )
        plane_z = 0.765 if z is None else float(_floats((z,), 1, "z")[0])
        pt = self.ray_at_z(r1, c1, z=plane_z, camera=cam1, observation_id=obs_id)
        return WorldSpot(
            xyz=pt.xyz,
            camera=cam1,
            pixel=(r1, c1),
            method="plane_z" if z is not None else "table_z",
            z_plane=plane_z,
            provenance=pt.provenance,
        )

    def to_pixel(
        self,
        xyz: Any,
        camera: str = "cam_head",
        *,
        observation_id: str | None = None,
    ) -> tuple[float, float] | None:
        """Project world ``xyz`` into ``(row, col)`` in ``camera``, or ``None`` if outside image bounds."""
        cam = _resolve_camera(camera, self.CAMERAS)
        pt = _extract_xyz(xyz, "xyz")
        obs_id = observation_id if observation_id is not None else self._auto_observation_id()
        proj = self.project_point(pt, camera=cam, observation_id=obs_id)
        if proj is None or not proj.in_bounds:
            return None
        return (round(proj.row, 1), round(proj.col, 1))

    # -- perception ---------------------------------------------------------

    def _camera_view(
        self, tool: str, camera: str, source: dict[str, Any] | None = None,
        *, observation_id: str | None = None,
    ) -> tuple[Any, dict[str, Any] | None]:
        """Build a calibrated ``robodojo_sight.View`` from ``camera_meta``."""
        import numpy as np

        from .hosts import robodojo_sight as sight

        obs_id = source["observation_id"] if source is not None else observation_id
        meta = self.camera_meta(camera, observation_id=obs_id)
        try:
            k = np.asarray(meta.get("intrinsic_matrix"), dtype=np.float64)
            t = np.asarray(meta.get("extrinsic_matrix"), dtype=np.float64)
            raw_shape = meta.get("shape") or (480, 640)
            shape = (int(raw_shape[0]), int(raw_shape[1]))
            valid = (
                k.shape == (3, 3)
                and t.shape == (4, 4)
                and shape[0] > 0
                and shape[1] > 0
                and bool(np.isfinite(k).all())
                and bool(np.isfinite(t).all())
                and float(k[0, 0]) > 0.0
                and float(k[1, 1]) > 0.0
            )
        except (TypeError, ValueError, IndexError):
            valid = False
            shape = (0, 0)
        if not valid:
            raise ToolError(tool, f"Missing or invalid camera calibration for {camera}")
        return sight.View(k, t, shape), deepcopy(meta.get("provenance"))

    def camera_ray(
        self,
        row: float,
        col: float,
        camera: str = "cam_head",
        *,
        observation_id: str | None = None,
    ) -> CameraRay:
        """Return calibrated 3D camera ``origin`` and unit world ``direction`` through ``(row, col)``."""
        import numpy as np

        cam = _camera(camera, self.CAMERAS)
        r_f, c_f = _floats((row, col), 2, "pixel")
        kwargs: dict[str, Any] = {"row": r_f, "col": c_f, "camera": cam}

        def compute(source: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
            view, cal_prov = self._camera_view("camera_ray", cam, source)
            d_per_depth = np.asarray(view.rays(np.float64(r_f), np.float64(c_f)), dtype=np.float64)
            norm = float(np.linalg.norm(d_per_depth))
            if not math.isfinite(norm) or norm <= 1e-12:
                raise ToolError("camera_ray", f"Degenerate camera ray for {cam}")
            u = d_per_depth / norm
            origin = (float(view.pos[0]), float(view.pos[1]), float(view.pos[2]))
            direction = (float(u[0]), float(u[1]), float(u[2]))
            payload: dict[str, Any] = {
                "camera": cam,
                "pixel": (r_f, c_f),
                "origin": origin,
                "direction": direction,
                "calibration": {cam: cal_prov} if cal_prov is not None else None,
            }
            geometry = {
                "basis": "calibrated_camera_ray",
                "world_frame": "robodojo_world",
                "length_unit": "m",
                "depth_is_measured": False,
                "height_prior_used": False,
            }
            return payload, geometry

        data, provenance = self._local_perception(
            "camera_ray", kwargs, compute, observation_id=observation_id
        )
        return CameraRay(
            camera=cam,
            pixel=data["pixel"],
            origin=data["origin"],
            direction=data["direction"],
            provenance=provenance,
        )

    def ray_at_z(
        self,
        row: float,
        col: float,
        z: float = 0.765,
        camera: str = "cam_head",
        *,
        observation_id: str | None = None,
    ) -> PlanePoint:
        """Intersect calibrated pixel ray ``(row, col)`` with horizontal plane ``world_z = z`` (default ``0.765`` m = table)."""
        import numpy as np

        cam = _camera(camera, self.CAMERAS)
        r_f, c_f = _floats((row, col), 2, "pixel")
        z_f = _floats((z,), 1, "z")[0]
        kwargs: dict[str, Any] = {"row": r_f, "col": c_f, "z": z_f, "camera": cam}

        def compute(source: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
            view, cal_prov = self._camera_view("ray_at_z", cam, source)
            d_per_depth = np.asarray(view.rays(np.float64(r_f), np.float64(c_f)), dtype=np.float64)
            norm = float(np.linalg.norm(d_per_depth))
            if not math.isfinite(norm) or norm <= 1e-12:
                raise ToolError("ray_at_z", f"Degenerate camera ray for {cam}")
            u = d_per_depth / norm
            if abs(float(u[2])) < 1e-8:
                raise ToolError(
                    "ray_at_z",
                    f"Camera ray at ({r_f:.1f}, {c_f:.1f}) in {cam} is nearly parallel to plane z={z_f:.4f}",
                )
            t_param = (z_f - float(view.pos[2])) / float(u[2])
            depth_m = t_param / norm
            if not math.isfinite(t_param) or t_param <= 0.0 or depth_m <= 0.0:
                raise ToolError(
                    "ray_at_z",
                    f"Plane z={z_f:.4f} lies behind camera {cam} along ray ({r_f:.1f}, {c_f:.1f})",
                )
            pt = view.pos + depth_m * d_per_depth
            xyz = (float(pt[0]), float(pt[1]), float(z_f))
            payload: dict[str, Any] = {
                "camera": cam,
                "pixel": (r_f, c_f),
                "xyz": xyz,
                "world_xyz": xyz,
                "depth_m": float(depth_m),
                "z_plane": float(z_f),
                "calibration": {cam: cal_prov} if cal_prov is not None else None,
            }
            geometry = {
                "basis": "calibrated_plane_intersection",
                "world_frame": "robodojo_world",
                "length_unit": "m",
                "table_z_m": float(z_f),
                "depth_is_measured": False,
                "height_prior_used": True,
                "prior_scope": "horizontal_plane_z",
                "assumptions": [f"point lies on horizontal plane world z = {float(z_f):.6g} m"],
            }
            return payload, geometry

        data, provenance = self._local_perception(
            "ray_at_z", kwargs, compute, observation_id=observation_id
        )
        return PlanePoint(
            pixel=data["pixel"],
            xyz=data["xyz"],
            depth_m=data["depth_m"],
            camera=cam,
            z_plane=data["z_plane"],
            provenance=provenance,
        )

    def _snapshot_robot_state_dict(self, source: dict[str, Any] | None) -> dict[str, Any] | None:
        """Extract raw arm joint/pose dict for ``robodojo_sight.robot_pixels``."""
        if isinstance(source, dict):
            for cand in (
                source.get("image_state"),
                (source.get("state") or {}).get("image_state"),
                (source.get("state") or {}).get("state"),
                source.get("state"),
            ):
                if isinstance(cand, dict) and (
                    "left_arm_joint_state" in cand or "right_arm_joint_state" in cand
                ):
                    return cand
        try:
            st = self.state(int(source["step"]) if isinstance(source, dict) and "step" in source else -1)
            return {
                "left_arm_joint_state": list(st.left.joints),
                "right_arm_joint_state": list(st.right.joints),
                "left_ee_joint_state": [st.left.gripper],
                "right_ee_joint_state": [st.right.gripper],
                "left_ee_pose": [*st.left.eef_pos, *st.left.eef_quat],
                "right_ee_pose": [*st.right.eef_pos, *st.right.eef_quat],
            }
        except Exception:
            return None

    def rays_at_z(
        self,
        pixels_or_mask: Any,
        z: float = 0.765,
        camera: str = "cam_head",
        *,
        base_z: float | None = None,
        grid_m: float | None = None,
        exclude_robot: bool = False,
        observation_id: str | None = None,
    ) -> PlaneCloud:
        """0-step batch ``ray_at_z`` for ``(N, 2)`` ``(row, col)`` or ``H×W`` bool mask (``grid_m`` deduplicates cells; ``base_z`` carves oblique walls)."""
        import numpy as np

        from .hosts import robodojo_sight as sight

        cam = _camera(camera, self.CAMERAS)
        if type(exclude_robot) is not bool:
            raise ValueError(f"exclude_robot must be bool, got {exclude_robot!r}")
        z_f = _floats((z,), 1, "z")[0]
        base_f = _floats((base_z,), 1, "base_z")[0] if base_z is not None else None
        grid_f: float | None = None
        if grid_m is not None:
            grid_f = _floats((grid_m,), 1, "grid_m")[0]
            if not (1e-4 <= grid_f <= 0.1):
                raise ValueError(f"grid_m must be in [0.0001, 0.1] m, got {grid_m!r}")
        raw_arr = np.asarray(pixels_or_mask)
        if raw_arr.dtype == np.bool_:
            if raw_arr.ndim != 2:
                raise ValueError(f"Boolean mask must be 2D, got shape {raw_arr.shape!r}")
        else:
            if raw_arr.size == 0 or np.issubdtype(raw_arr.dtype, np.str_) or np.issubdtype(raw_arr.dtype, np.bytes_):
                raise ValueError("pixels_or_mask must be non-empty (N, 2) pixels or 2D bool mask")
            pts_check = np.asarray(pixels_or_mask, dtype=np.float64)
            if pts_check.ndim != 2 or pts_check.shape[1] != 2 or not np.isfinite(pts_check).all():
                raise ValueError(f"Pixel coordinates must have shape (N, 2) finite numbers, got {pts_check.shape!r}")

        kwargs: dict[str, Any] = {
            "camera": cam,
            "z": z_f,
            "base_z": base_f,
            "grid_m": grid_f,
            "exclude_robot": exclude_robot,
            "input_kind": "mask" if raw_arr.dtype == np.bool_ else "pixels",
        }
        cloud_points: list[tuple[float, float, float]] = []

        def compute(source: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
            view, cal_prov = self._camera_view("rays_at_z", cam, source)
            if raw_arr.dtype == np.bool_ and raw_arr.shape != view.shape:
                raise ValueError(f"Boolean mask must have shape {view.shape}, got {raw_arr.shape!r}")
            rob_mask = None
            if exclude_robot and raw_arr.dtype == np.bool_:
                st_dict = self._snapshot_robot_state_dict(source)
                if st_dict is not None:
                    own_arm = "left" if cam == "cam_left_wrist" else "right" if cam == "cam_right_wrist" else None
                    rob_mask = sight.robot_pixels(view, st_dict, own=own_arm, between=False)
            try:
                res = sight.plane_cloud(
                    view,
                    pixels_or_mask,
                    z_f,
                    base_z=base_f,
                    grid_m=grid_f,
                    robot_mask=rob_mask,
                )
            except ValueError as exc:
                raise ToolError("rays_at_z", str(exc)) from exc
            xy = res["xy"]
            cloud_points.clear()
            cloud_points.extend((float(r[0]), float(r[1]), z_f) for r in xy)
            mean_xy = xy.mean(axis=0)
            center = (float(mean_xy[0]), float(mean_xy[1]), z_f)
            payload: dict[str, Any] = {
                "camera": cam,
                "center_xyz": center,
                "count": int(res["count"]),
                "z_plane": z_f,
                "grid_m": grid_f,
                "calibration": {cam: cal_prov} if cal_prov is not None else None,
            }
            assumptions = [f"points lie on horizontal plane world z = {z_f:.6g} m"]
            if res["prism_carved"] and base_f is not None:
                assumptions.append(f"upright prism column [{base_f:.6g}, {z_f:.6g}] m carved in {cam}")
            geometry = {
                "basis": "calibrated_plane_cloud",
                "world_frame": "robodojo_world",
                "length_unit": "m",
                "table_z_m": z_f,
                "depth_is_measured": False,
                "height_prior_used": True,
                "prior_scope": "horizontal_plane_z",
                "assumptions": assumptions,
            }
            return payload, geometry

        data, provenance = self._local_perception(
            "rays_at_z", kwargs, compute, observation_id=observation_id
        )
        return PlaneCloud(
            xyz=tuple(cloud_points),
            center_xyz=data["center_xyz"],
            count=data["count"],
            camera=cam,
            z_plane=data["z_plane"],
            grid_m=data["grid_m"],
            provenance=provenance,
        )

    def match_shapes(
        self,
        src_mask: Any,
        dst_mask: Any = None,
        *,
        z_src: float = 0.765,
        z_dst: float | None = None,
        base_z: float | None = None,
        dst_base_z: float | None = None,
        cam_src: str = "cam_head",
        cam_dst: str = "cam_head",
        grid_m: float = 0.002,
        exclude_robot: bool = False,
        observation_id: str | None = None,
        dst_observation_id: str | None = None,
    ) -> ShapeMatch:
        """0-step 3D planar footprint & full-circle SE(2) registration from ``src_mask`` to ``dst_mask`` (``m.map_point(xyz)`` maps grasps)."""
        import numpy as np

        from .hosts import robodojo_sight as sight

        c_src = _camera(cam_src, self.CAMERAS)
        c_dst = _camera(cam_dst, self.CAMERAS)
        if type(exclude_robot) is not bool:
            raise ValueError(f"exclude_robot must be bool, got {exclude_robot!r}")
        z_s = _floats((z_src,), 1, "z_src")[0]
        z_d = _floats((z_dst,), 1, "z_dst")[0] if z_dst is not None else z_s
        b_s = _floats((base_z,), 1, "base_z")[0] if base_z is not None else None
        b_d = _floats((dst_base_z,), 1, "dst_base_z")[0] if dst_base_z is not None else b_s
        grid_f = _floats((grid_m,), 1, "grid_m")[0]
        if not (1e-4 <= grid_f <= 0.1):
            raise ValueError(f"grid_m must be in [0.0001, 0.1] m, got {grid_m!r}")

        for label, item in (("src_mask", src_mask), *(("dst_mask", dst_mask) for _ in (0,) if dst_mask is not None)):
            arr = np.asarray(item)
            if arr.dtype == np.bool_:
                if arr.ndim != 2:
                    raise ValueError(f"{label} boolean mask must be 2D, got shape {arr.shape!r}")
            else:
                if arr.size == 0 or np.issubdtype(arr.dtype, np.str_) or np.issubdtype(arr.dtype, np.bytes_):
                    raise ValueError(f"{label} must be 2D bool mask or (N, 2) pixels")
                pts_c = np.asarray(item, dtype=np.float64)
                if pts_c.ndim != 2 or pts_c.shape[1] != 2 or not np.isfinite(pts_c).all():
                    raise ValueError(f"{label} pixel coordinates must have shape (N, 2) finite numbers")

        kwargs: dict[str, Any] = {
            "cam_src": c_src,
            "cam_dst": c_dst if dst_mask is not None else None,
            "z_src": z_s,
            "z_dst": z_d if dst_mask is not None else None,
            "base_z": b_s,
            "dst_base_z": b_d if dst_mask is not None else None,
            "grid_m": grid_f,
            "exclude_robot": exclude_robot,
            "has_dst": dst_mask is not None,
            "dst_observation_id": dst_observation_id,
        }

        def compute(source: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
            view_s, cal_s = self._camera_view("match_shapes", c_src, source)
            s_arr = np.asarray(src_mask)
            if s_arr.dtype == np.bool_ and s_arr.shape != view_s.shape:
                raise ValueError(f"src_mask must have shape {view_s.shape}, got {s_arr.shape!r}")
            rob_s = None
            if exclude_robot and s_arr.dtype == np.bool_:
                st_s = self._snapshot_robot_state_dict(source)
                if st_s is not None:
                    own_s = "left" if c_src == "cam_left_wrist" else "right" if c_src == "cam_right_wrist" else None
                    rob_s = sight.robot_pixels(view_s, st_s, own=own_s, between=False)
            try:
                cloud_s = sight.plane_cloud(view_s, src_mask, z_s, base_z=b_s, grid_m=grid_f, robot_mask=rob_s)
            except ValueError as exc:
                raise ToolError("match_shapes", f"src_mask: {exc}") from exc

            cal_map: dict[str, Any] = {}
            if cal_s is not None:
                cal_map[c_src] = cal_s

            dst_xy = None
            if dst_mask is not None:
                eff_dst_obs = dst_observation_id if dst_observation_id is not None else (
                    source["observation_id"] if source is not None else observation_id
                )
                view_d, cal_d = self._camera_view(
                    "match_shapes",
                    c_dst,
                    source if (dst_observation_id is None and source is not None) else None,
                    observation_id=eff_dst_obs,
                )
                d_arr = np.asarray(dst_mask)
                if d_arr.dtype == np.bool_ and d_arr.shape != view_d.shape:
                    raise ValueError(f"dst_mask must have shape {view_d.shape}, got {d_arr.shape!r}")
                rob_d = None
                if exclude_robot and d_arr.dtype == np.bool_:
                    dst_src = (
                        source
                        if dst_observation_id is None
                        else (self._perception_snapshot(dst_observation_id) if self._supports_observation_snapshots else None)
                    )
                    st_d = self._snapshot_robot_state_dict(dst_src)
                    if st_d is not None:
                        own_d = "left" if c_dst == "cam_left_wrist" else "right" if c_dst == "cam_right_wrist" else None
                        rob_d = sight.robot_pixels(view_d, st_d, own=own_d, between=False)
                try:
                    cloud_d = sight.plane_cloud(view_d, dst_mask, z_d, base_z=b_d, grid_m=grid_f, robot_mask=rob_d)
                except ValueError as exc:
                    raise ToolError("match_shapes", f"dst_mask: {exc}") from exc
                dst_xy = cloud_d["xy"]
                if cal_d is not None:
                    cal_map[f"{c_dst}_dst" if c_dst in cal_map else c_dst] = cal_d

            try:
                reg = sight.match_planar_shapes(
                    cloud_s["xy"], z_s, dst_xy=dst_xy, z_dst=z_d, grid_m=grid_f
                )
            except ValueError as exc:
                raise ToolError("match_shapes", str(exc)) from exc

            payload: dict[str, Any] = {
                **reg,
                "camera": c_src,
                "calibration": cal_map or None,
            }
            geometry = {
                "basis": "calibrated_planar_se2_registration" if dst_xy is not None else "calibrated_planar_footprint",
                "world_frame": "robodojo_world",
                "length_unit": "m",
                "table_z_m": z_s,
                "depth_is_measured": False,
                "height_prior_used": True,
                "prior_scope": "horizontal_plane_z",
            }
            return payload, geometry

        data, provenance = self._local_perception(
            "match_shapes", kwargs, compute, observation_id=observation_id
        )
        return ShapeMatch(
            center_xyz=data["center_xyz"],
            heading_deg=data["heading_deg"],
            grasp_yaw=data["grasp_yaw"],
            length_m=data["length_m"],
            width_m=data["width_m"],
            anisotropy=data["anisotropy"],
            count=data["count"],
            camera=c_src,
            z_plane=data["z_plane"],
            matched=data["matched"],
            target_center_xyz=data["target_center_xyz"],
            delta_xy_m=data["delta_xy_m"],
            delta_yaw_deg=data["delta_yaw_deg"],
            rms_error_m=data["rms_error_m"],
            provenance=provenance,
        )

    def stereo_elevation(
        self,
        views: Sequence[Any],
        region: Sequence[float],
        *,
        camera: str = "cam_right_wrist",
        z_range: Sequence[float] = (0.765, 0.83),
        grid_m: float = 0.002,
        method: str = "plane_sweep",
        exclude_robot: bool = True,
    ) -> ElevationMap:
        """0-step stereo height map ``z(x, y)`` over ``(x_min, x_max, y_min, y_max)`` from >= 2 views (``obs_id``/``snapshot()``/``(cam, obs_id)``); ``method='plane_sweep'|'sgbm'`` (best: near-nadir wrist, 4-5 cm steps)."""
        import numpy as np

        from .hosts import robodojo_sight as sight
        from .hosts import robodojo_stereo as stereo

        if not self._supports_observation_snapshots:
            raise NotImplementedError("stereo_elevation needs source-bound snapshots (robo.snapshot())")
        default_cam = _camera(camera, self.CAMERAS)
        pairs: list[tuple[str, str]] = []
        for item in views:
            if isinstance(item, State) and isinstance(item.observation_id, str):
                pairs.append((default_cam, item.observation_id))
            elif isinstance(item, str) and (item in self.CAMERAS or item in _CAMERA_ALIASES):
                cam_i = _resolve_camera(item, self.CAMERAS)
                cur_oid = self._auto_observation_id()
                if not cur_oid:
                    raise ValueError("current observation has no observation_id for stereo_elevation")
                pairs.append((cam_i, cur_oid))
            elif isinstance(item, str):
                pairs.append((default_cam, item))
            elif isinstance(item, Mapping) and isinstance(item.get("observation_id"), str):
                pairs.append((default_cam, item["observation_id"]))
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                cam_i = _resolve_camera(item[0], self.CAMERAS)
                obs_i = (
                    item[1]
                    if isinstance(item[1], str)
                    else item[1].observation_id
                    if isinstance(item[1], State)
                    else item[1].get("observation_id")
                    if isinstance(item[1], Mapping)
                    else None
                )
                if not isinstance(obs_i, str) or not obs_i:
                    raise ValueError(
                        "views tuple must be (camera, observation_id_or_state), "
                        f"got {item!r}"
                    )
                pairs.append((cam_i, obs_i))
            else:
                raise ValueError(
                    "views must hold observation_id strings, robo.snapshot() dicts or "
                    f"(camera, observation_id) pairs, got {item!r}"
                )
        if len(set(pairs)) != len(pairs):
            raise ValueError("views must be distinct (camera, observation_id) pairs")
        if method not in ("plane_sweep", "sgbm"):
            raise ValueError("method must be 'plane_sweep' or 'sgbm'")
        if method == "plane_sweep" and len(pairs) < 2:
            raise ValueError("plane_sweep needs at least two views")
        if method == "sgbm" and len(pairs) != 2:
            raise ValueError("sgbm needs exactly two views")
        if len(pairs) > 8:
            raise ValueError("at most 8 views")
        box = _floats(region, 4, "region")
        zr = _floats(z_range, 2, "z_range")
        if not zr[1] > zr[0]:
            raise ValueError(f"z_range must be (low, high) with high > low, got {z_range!r}")
        grid_f = _floats((grid_m,), 1, "grid_m")[0]
        if type(exclude_robot) is not bool:
            raise ValueError(f"exclude_robot must be bool, got {exclude_robot!r}")
        stereo.make_grid(box, grid_f)  # validates the region before any image is read
        # Bind provenance to the newest observation among the supplied views.
        bind_obs_id = pairs[-1][1]
        best_step = -1
        for _, oid in pairs:
            rec = self._observations.get(oid) if hasattr(self, "_observations") else None
            if isinstance(rec, Mapping) and int(rec.get("step", -1)) >= best_step:
                best_step = int(rec.get("step", -1))
                bind_obs_id = oid
        kwargs: dict[str, Any] = {
            "views": [list(p) for p in pairs],
            "region": list(box),
            "z_range": list(zr),
            "grid_m": grid_f,
            "method": method,
            "exclude_robot": exclude_robot,
        }
        grid_arrays: dict[str, Any] = {}

        def compute(source: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
            inputs = []
            calibration: dict[str, Any] = {}
            positions = []
            for cam, obs_id in pairs:
                snap = self._perception_snapshot(obs_id)
                view, cal = self._camera_view("stereo_elevation", cam, observation_id=obs_id)
                img = np.asarray(self.image(cam, step=int(snap["step"])), dtype=np.uint8)
                if img.shape[:2] != view.shape:
                    raise ToolError("stereo_elevation", f"{cam} image {img.shape} does not match calibration")
                rob = None
                if exclude_robot:
                    st = self._snapshot_robot_state_dict(snap)
                    if st is not None:
                        own = "left" if cam == "cam_left_wrist" else "right" if cam == "cam_right_wrist" else None
                        rob = sight.robot_pixels(view, st, own=own, between=False)
                inputs.append((img, view, rob))
                positions.append(np.asarray(view.pos, dtype=np.float64))
                if cal is not None:
                    calibration[f"{cam}@{obs_id}"] = cal
            spread = max(
                float(np.linalg.norm(a - b)) for a in positions for b in positions
            )
            if spread < 0.02:
                raise ToolError("stereo_elevation", "camera positions are < 2 cm apart: no stereo baseline")
            try:
                if method == "sgbm":
                    out = stereo.elevation_sgbm(inputs[0], inputs[1], box, z_range=zr, grid_m=grid_f)
                else:
                    out = stereo.elevation_plane_sweep(inputs, box, z_range=zr, grid_m=grid_f)
            except ValueError as exc:
                raise ToolError("stereo_elevation", str(exc)) from exc
            grid_arrays["z"] = out["z"]
            grid_arrays["known"] = out["known"]
            payload = {
                "x0": float(out["xs"][0]),
                "y0": float(out["ys"][0]),
                "shape": [int(out["z"].shape[0]), int(out["z"].shape[1])],
                "known_frac": float(np.asarray(out["known"], dtype=bool).mean()),
                "calibration": calibration or None,
                "elapsed_s": float(out["elapsed_s"]),
                "baseline_span_m": spread,
            }
            geometry = {
                "basis": f"calibrated_multiview_stereo_{method}",
                "world_frame": "robodojo_world",
                "length_unit": "m",
                "depth_is_measured": True,
                "height_prior_used": False,
                "agreement_view_count": len(pairs),
                "multiview_match": "dense_descriptor_plane_sweep_sgm" if method == "plane_sweep" else "opencv_stereo_sgbm",
                "uncertainty_note": "~2 mm median on near-nadir wrist views; walls fattened by 1-2 cells; known=False cells are filled, not measured",
            }
            return payload, geometry

        data, provenance = self._local_perception(
            "stereo_elevation", kwargs, compute, observation_id=bind_obs_id
        )
        return ElevationMap(
            z=grid_arrays["z"],
            known=grid_arrays["known"],
            x0=data["x0"],
            y0=data["y0"],
            grid_m=grid_f,
            method=method,
            views=tuple(pairs),
            provenance=provenance,
        )

    def match_cavities(
        self,
        elevation: ElevationMap,
        footprints: Mapping[str, Any],
        *,
        split_z: float | None = None,
        yaw_window_deg: float = 180.0,
        yaw_center_deg: float | Mapping[str, float] = 0.0,
        ambiguity_margin: float = 0.1,
    ) -> CavityMatch:
        """0-step joint non-overlapping cavity placement of ``name -> rays_at_z`` footprints in ``elevation`` (clearance + wall-hug; check ``ambiguous`` & ``alternatives``)."""
        import numpy as np

        from .hosts import robodojo_stereo as stereo

        if not isinstance(elevation, ElevationMap):
            raise ValueError("elevation must come from robo.stereo_elevation(...)")
        if not isinstance(footprints, Mapping) or not footprints:
            raise ValueError("footprints must map names to rays_at_z clouds or (N, 2|3) world points")
        clouds: dict[str, Any] = {}
        centres: dict[str, tuple[float, float, float]] = {}
        for name, fp in footprints.items():
            pts = np.asarray(getattr(fp, "xyz", fp), dtype=np.float64)
            if pts.ndim != 2 or pts.shape[1] not in (2, 3) or pts.shape[0] < 3 or not np.isfinite(pts).all():
                raise ValueError(f"footprint {name!r} must be >= 3 finite (N, 2|3) world points")
            clouds[str(name)] = pts[:, :2]
            cz = float(pts[:, 2].mean()) if pts.shape[1] == 3 else 0.0
            centres[str(name)] = (float(pts[:, 0].mean()), float(pts[:, 1].mean()), cz)
        split_f = _floats((split_z,), 1, "split_z")[0] if split_z is not None else None
        window = _floats((yaw_window_deg,), 1, "yaw_window_deg")[0]
        if window < 0.0:
            raise ValueError(f"yaw_window_deg must be non-negative, got {yaw_window_deg!r}")
        margin_tol = _floats((ambiguity_margin,), 1, "ambiguity_margin")[0]
        if margin_tol < 0.0:
            raise ValueError(f"ambiguity_margin must be non-negative, got {ambiguity_margin!r}")
        if isinstance(yaw_center_deg, Mapping):
            yc: Any = {str(k): _floats((v,), 1, "yaw_center_deg")[0] for k, v in yaw_center_deg.items()}
        else:
            yc = _floats((yaw_center_deg,), 1, "yaw_center_deg")[0]
        bind_obs_id = (
            elevation.provenance.get("observation_id")
            if isinstance(elevation.provenance, Mapping)
            and isinstance(elevation.provenance.get("observation_id"), str)
            else elevation.views[-1][1]
        )
        kwargs: dict[str, Any] = {
            "objects": sorted(clouds),
            "elevation_views": [list(v) for v in elevation.views],
            "split_z": split_f,
            "yaw_window_deg": window,
            "yaw_center_deg": yc,
        }

        def compute(source: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
            h, w = elevation.z.shape
            xs = elevation.x0 + np.arange(w) * elevation.grid_m
            ys = elevation.y0 + np.arange(h) * elevation.grid_m
            try:
                out = stereo.match_cavities(
                    np.asarray(elevation.z, dtype=np.float32),
                    np.asarray(elevation.known, dtype=bool),
                    xs,
                    ys,
                    clouds,
                    split_z=split_f,
                    yaw_center_deg=yc,
                    yaw_window_deg=window,
                )
            except ValueError as exc:
                raise ToolError("match_cavities", str(exc)) from exc
            geometry = {
                "basis": "elevation_cavity_registration",
                "world_frame": "robodojo_world",
                "length_unit": "m",
                "depth_is_measured": True,
                "height_prior_used": False,
                "uncertainty_note": "geometry-only fit; parallel channels of similar width can swap",
            }
            return out, geometry

        data, provenance = self._local_perception(
            "match_cavities", kwargs, compute, observation_id=bind_obs_id
        )
        fits = {}
        for name, f in data["fits"].items():
            sx, sy, _ = centres[name]
            fits[name] = CavityFit(
                name=name,
                center_xyz=(f["x"], f["y"], f["floor_z"]),
                source_center_xyz=centres[name],
                delta_xy_m=(f["x"] - sx, f["y"] - sy),
                delta_yaw_deg=f["yaw_deg"],
                score=f["score"],
                clearance=f["clearance"],
                wall_hug=f["wall_hug"],
                alternatives=tuple(tuple(a) for a in f["alternatives"]),
                provenance=provenance,
            )
        margin = data["margin"]
        return CavityMatch(
            fits=fits,
            split_z=data["split_z"],
            joint_score=data["joint_score"],
            margin=margin,
            ambiguous=bool(margin is not None and margin < margin_tol),
            provenance=provenance,
        )

    def triangulate(
        self,
        cam1: str,
        rc1: Sequence[float],
        cam2: str,
        rc2: Sequence[float],
        *,
        observation_id: str | None = None,
        max_miss_m: float = 0.025,
    ) -> TriangulatedPoint:
        """Triangulate one 3D feature from ``rc1`` in ``cam1`` and ``rc2`` in ``cam2`` on the same snapshot (raises ToolError if ``miss_m > max_miss_m``)."""
        import numpy as np

        c1_name = _camera(cam1, self.CAMERAS)
        c2_name = _camera(cam2, self.CAMERAS)
        if c1_name == c2_name:
            raise ToolError("triangulate", f"triangulate requires two distinct cameras, got {c1_name!r}")
        r1, col1 = _floats(rc1, 2, "rc1")
        r2, col2 = _floats(rc2, 2, "rc2")
        tol = _floats((max_miss_m,), 1, "max_miss_m")[0]
        if tol <= 0.0:
            raise ValueError(f"max_miss_m must be positive, got {max_miss_m!r}")
        kwargs: dict[str, Any] = {
            "cam1": c1_name,
            "rc1": [r1, col1],
            "cam2": c2_name,
            "rc2": [r2, col2],
            "max_miss_m": tol,
        }

        def compute(source: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
            view1, cal1 = self._camera_view("triangulate", c1_name, source)
            view2, cal2 = self._camera_view("triangulate", c2_name, source)
            d1 = np.asarray(view1.rays(np.float64(r1), np.float64(col1)), dtype=np.float64)
            d2 = np.asarray(view2.rays(np.float64(r2), np.float64(col2)), dtype=np.float64)
            n1 = float(np.linalg.norm(d1))
            n2 = float(np.linalg.norm(d2))
            if not (math.isfinite(n1) and math.isfinite(n2)) or n1 <= 1e-12 or n2 <= 1e-12:
                raise ToolError("triangulate", "Degenerate camera ray in triangulation")
            u1 = d1 / n1
            u2 = d2 / n2
            cross_norm = float(np.linalg.norm(np.cross(u1, u2)))
            if not math.isfinite(cross_norm) or cross_norm < 1e-6:
                raise ToolError(
                    "triangulate", "Camera rays are nearly parallel; insufficient stereo baseline"
                )
            p1 = np.asarray(view1.pos, dtype=np.float64)
            p2 = np.asarray(view2.pos, dtype=np.float64)
            w0 = p1 - p2
            b = float(np.dot(u1, u2))
            d = float(np.dot(u1, w0))
            e = float(np.dot(u2, w0))
            denom = 1.0 - b * b
            if denom <= 1e-12:
                raise ToolError(
                    "triangulate", "Camera rays are nearly parallel; insufficient stereo baseline"
                )
            s1 = (b * e - d) / denom
            s2 = (e - b * d) / denom
            if not (math.isfinite(s1) and math.isfinite(s2)) or s1 <= 0.0 or s2 <= 0.0:
                raise ToolError(
                    "triangulate", "Triangulated point lies behind at least one camera"
                )
            q1 = p1 + s1 * u1
            q2 = p2 + s2 * u2
            mid = 0.5 * (q1 + q2)
            miss_m = float(np.linalg.norm(q1 - q2))
            _, _, depth1_arr = view1.project(mid)
            _, _, depth2_arr = view2.project(mid)
            depth1 = float(depth1_arr)
            depth2 = float(depth2_arr)
            if not (math.isfinite(depth1) and math.isfinite(depth2)) or depth1 <= 0.0 or depth2 <= 0.0:
                raise ToolError(
                    "triangulate", "Triangulated point lies behind at least one camera"
                )
            if miss_m > tol:
                raise ToolError(
                    "triangulate",
                    f"Rays miss by {miss_m*1000:.1f} mm (> {tol*1000:.1f} mm); "
                    "pixels do not match the same 3D feature",
                )
            xyz = (float(mid[0]), float(mid[1]), float(mid[2]))
            cal_map = {k: v for k, v in ((c1_name, cal1), (c2_name, cal2)) if v is not None}
            payload: dict[str, Any] = {
                "xyz": xyz,
                "world_xyz": xyz,
                "miss_m": miss_m,
                "cameras": (c1_name, c2_name),
                "pixels": ((r1, col1), (r2, col2)),
                "depths_m": (depth1, depth2),
                "calibration": cal_map or None,
            }
            geometry = {
                "basis": "calibrated_stereo_rays",
                "world_frame": "robodojo_world",
                "length_unit": "m",
                "depth_is_measured": True,
                "height_prior_used": False,
                "agreement_view_count": 2,
                "uncertainty_note": f"ray skew miss {miss_m * 1000.0:.2f} mm",
            }
            return payload, geometry

        data, provenance = self._local_perception(
            "triangulate", kwargs, compute, observation_id=observation_id
        )
        return TriangulatedPoint(
            xyz=data["xyz"],
            miss_m=data["miss_m"],
            cameras=data["cameras"],
            pixels=data["pixels"],
            depths_m=data["depths_m"],
            provenance=provenance,
        )

    def project_point(
        self,
        xyz: Sequence[float],
        camera: str = "cam_head",
        *,
        observation_id: str | None = None,
    ) -> PixelPoint | None:
        """Project world ``xyz`` (m) into ``camera`` ``(row, col)`` pixels; return ``None`` if behind camera."""
        import numpy as np

        pt = _floats(xyz, 3, "xyz")
        cam = _camera(camera, self.CAMERAS)
        view, _ = self._camera_view("project_point", cam, observation_id=observation_id)
        r_arr, c_arr, depth_arr = view.project(np.asarray(pt, dtype=np.float64))
        depth_f = float(depth_arr)
        if not math.isfinite(depth_f) or depth_f <= 0.0:
            return None
        r_f, c_f = float(r_arr), float(c_arr)
        h, w = view.shape
        return PixelPoint(
            camera=cam,
            row=r_f,
            col=c_f,
            depth_m=depth_f,
            in_bounds=bool(0.0 <= r_f < h and 0.0 <= c_f < w),
        )

    def crop_grid(
        self,
        camera: str = "cam_head",
        box: Sequence[int] | None = None,
        *,
        step_px: int = 25,
        points: Sequence[Sequence[float]] = (),
        scale: int = 2,
        observation_id: str | None = None,
    ) -> Any:
        """Return upscaled RGB ``uint8`` crop of ``box=(r0, c0, r1, c1)`` with original ``(row, col)`` rulers and optional numbered ``points`` crosshairs for ``display()``."""
        import numpy as np
        from PIL import Image, ImageDraw

        cam = _camera(camera, self.CAMERAS)
        if isinstance(scale, bool) or int(scale) != scale or int(scale) < 1:
            raise ValueError(f"scale must be an integer >= 1, got {scale!r}")
        if isinstance(step_px, bool) or int(step_px) != step_px or int(step_px) < 5:
            raise ValueError(f"step_px must be an integer >= 5, got {step_px!r}")
        scale_i = int(scale)
        step_i = int(step_px)
        pts = [_floats(pt, 2, "point") for pt in points]

        if observation_id is not None:
            _, img_step = self._camera_snapshot(-1, observation_id)
            raw = self.image(cam, step=img_step)
        else:
            raw = self.image(cam)
        arr = np.asarray(raw, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"Expected HxWx3 RGB image array, got shape {arr.shape!r}")
        arr = arr[:, :, :3]
        h, w = int(arr.shape[0]), int(arr.shape[1])

        if box is None:
            r0, c0, r1, c1 = 0, 0, h, w
        else:
            if isinstance(box, (str, bytes)):
                raise ValueError(f"box must be (row0, col0, row1, col1), got {box!r}")
            vals = _floats(box, 4, "box")
            if any(isinstance(v, bool) or int(f) != f for v, f in zip(box, vals)):
                raise ValueError(f"box bounds must be integers, got {box!r}")
            r0, c0, r1, c1 = (int(f) for f in vals)
            if not (0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w):
                raise ValueError(
                    f"box (row0, col0, row1, col1) must satisfy 0 <= r0 < r1 <= {h} and "
                    f"0 <= c0 < c1 <= {w}, got {(r0, c0, r1, c1)!r}"
                )

        crop = arr[r0:r1, c0:c1]
        crop_h, crop_w = r1 - r0, c1 - c0
        if scale_i > 1 and max(crop_h * scale_i, crop_w * scale_i) > 640:
            scale_i = max(1, min(scale_i, 640 // max(crop_h, crop_w)))
        scaled_h, scaled_w = crop_h * scale_i, crop_w * scale_i
        pil_crop = Image.fromarray(crop)
        if scale_i > 1:
            resample = getattr(getattr(Image, "Resampling", Image), "NEAREST")
            pil_crop = pil_crop.resize((scaled_w, scaled_h), resample=resample)

        margin_top = 26
        margin_left = 36
        canvas_w = margin_left + scaled_w
        canvas_h = margin_top + scaled_h

        # Alpha-composite subtle gridlines over the upscaled crop so features stay visible.
        crop_rgba = pil_crop.convert("RGBA")
        grid_layer = Image.new("RGBA", (scaled_w, scaled_h), (0, 0, 0, 0))
        grid_draw = ImageDraw.Draw(grid_layer)

        first_r = ((r0 + step_i - 1) // step_i) * step_i
        row_ticks: list[tuple[int, int]] = []
        for r in range(first_r, r1, step_i):
            y_local = min(scaled_h - 1, max(0, (r - r0) * scale_i + (scale_i // 2)))
            grid_draw.line([(0, y_local), (scaled_w - 1, y_local)], fill=(255, 255, 255, 72), width=1)
            row_ticks.append((r, margin_top + y_local))

        first_c = ((c0 + step_i - 1) // step_i) * step_i
        col_ticks: list[tuple[int, int]] = []
        for c in range(first_c, c1, step_i):
            x_local = min(scaled_w - 1, max(0, (c - c0) * scale_i + (scale_i // 2)))
            grid_draw.line([(x_local, 0), (x_local, scaled_h - 1)], fill=(255, 255, 255, 72), width=1)
            col_ticks.append((c, margin_left + x_local))

        blended_crop = Image.alpha_composite(crop_rgba, grid_layer).convert("RGB")
        canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 26, 30))
        canvas.paste(blended_crop, (margin_left, margin_top))
        draw = ImageDraw.Draw(canvas)

        # Ruler borders and original-image (row, col) tick labels.
        draw.line([(margin_left - 1, 0), (margin_left - 1, canvas_h - 1)], fill=(96, 102, 115), width=1)
        draw.line([(0, margin_top - 1), (canvas_w - 1, margin_top - 1)], fill=(96, 102, 115), width=1)
        draw.text((2, 7), "r\\c", fill=(165, 175, 195))

        last_label_y = -100
        for r, y_canvas in row_ticks:
            draw.line([(margin_left - 4, y_canvas), (margin_left - 1, y_canvas)], fill=(210, 215, 225), width=1)
            if y_canvas - last_label_y >= 11:
                label_y = max(margin_top, min(canvas_h - 10, y_canvas - 5))
                draw.text((2, label_y), f"r={r}" if r < 100 else f"{r}", fill=(232, 236, 244))
                last_label_y = y_canvas

        last_label_x = -100
        for c, x_canvas in col_ticks:
            draw.line([(x_canvas, margin_top - 4), (x_canvas, margin_top - 1)], fill=(210, 215, 225), width=1)
            label = f"c={c}" if not col_ticks or c == col_ticks[0][0] else f"{c}"
            min_gap = max(24, len(label) * 6 + 4)
            if x_canvas - last_label_x >= min_gap:
                label_x = max(margin_left, min(canvas_w - len(label) * 6 - 1, x_canvas - 6))
                draw.text((label_x, 7), label, fill=(232, 236, 244))
                last_label_x = x_canvas

        palette = (
            (255, 64, 64),
            (64, 255, 128),
            (64, 200, 255),
            (255, 220, 64),
            (255, 96, 220),
            (255, 160, 64),
        )
        arm_px = max(5, 3 * scale_i)
        for idx, (pr, pc) in enumerate(pts):
            if not (r0 <= pr < r1 and c0 <= pc < c1):
                continue
            x_c = margin_left + min(
                scaled_w - 1, max(0, int(math.floor((pc - c0) * scale_i + (scale_i // 2) + 0.5)))
            )
            y_c = margin_top + min(
                scaled_h - 1, max(0, int(math.floor((pr - r0) * scale_i + (scale_i // 2) + 0.5)))
            )
            color = palette[idx % len(palette)]
            x0_line = max(margin_left, x_c - arm_px)
            x1_line = min(canvas_w - 1, x_c + arm_px)
            y0_line = max(margin_top, y_c - arm_px)
            y1_line = min(canvas_h - 1, y_c + arm_px)
            draw.line([(x0_line, y_c), (x1_line, y_c)], fill=(0, 0, 0), width=3)
            draw.line([(x_c, y0_line), (x_c, y1_line)], fill=(0, 0, 0), width=3)
            draw.line([(x0_line, y_c), (x1_line, y_c)], fill=color, width=1)
            draw.line([(x_c, y0_line), (x_c, y1_line)], fill=color, width=1)
            tag = str(idx)
            tx = min(canvas_w - len(tag) * 6 - 2, x_c + 4)
            ty = max(margin_top + 1, y_c - 11)
            draw.rectangle([(tx - 1, ty - 1), (tx + len(tag) * 6, ty + 9)], fill=(0, 0, 0))
            draw.text((tx, ty), tag, fill=color)

        return np.asarray(canvas, dtype=np.uint8)

    def segment(
        self,
        text_prompt: str,
        camera: str = "cam_head",
        min_score: float = 0.2,
        *,
        observation_id: str | None = None,
    ) -> Segment:
        """Segment one object in ``camera`` by ``text_prompt`` (SAM3); pass ``centroid`` + ``observation_id`` to ``back_project``."""
        camera = _camera(camera, self.CAMERAS)
        prompt = str(text_prompt)
        if not prompt.strip():
            raise ValueError("text_prompt must not be empty")
        kwargs: dict[str, Any] = {
            "text_prompt": prompt,
            "camera": camera,
            "min_score": float(min_score),
        }
        p = self._perception_call("segment", kwargs, observation_id=observation_id)
        provenance = deepcopy(p.get("provenance"))
        if not p.get("found"):
            return Segment(
                False, None, 0, None, None, str(p.get("camera", camera)),
                provenance=provenance,
            )
        centroid = p.get("centroid_rc") or ()
        moments = p.get("mask_moments") or ()
        return Segment(
            found=True,
            centroid=(int(centroid[0]), int(centroid[1])) if len(centroid) == 2 else None,
            area_px=int(moments[0]) if moments else 0,
            score=float(p["score"]) if p.get("score") is not None else None,
            box=p.get("box_px"),
            camera=str(p.get("camera", camera)),
            provenance=provenance,
        )

    def back_project(
        self, row: int, col: int, camera: str = "cam_head", *,
        observation_id: str | None = None,
    ) -> WorldPoint:
        """Return world surface point ``xyz`` at pixel ``(row, col)`` in ``camera`` (480x640) for ``observation_id``."""
        camera = _camera(camera, self.CAMERAS)
        kwargs: dict[str, Any] = {"row": int(row), "col": int(col), "camera": camera}
        p = self._perception_call("back_project", kwargs, observation_id=observation_id)
        pixel = p.get("pixel") or (int(row), int(col))
        return WorldPoint(
            pixel=(int(pixel[0]), int(pixel[1])),
            xyz=_tuple3(p.get("world_xyz")),
            depth_m=float(p.get("depth_m", math.nan)),
            camera=str(p.get("camera", camera)),
            provenance=deepcopy(p.get("provenance")),
        )

    def locate(
        self,
        text_prompt: str,
        camera: str = "cam_head",
        min_score: float = 0.2,
        *,
        observation_id: str | None = None,
    ) -> ObjectPose:
        """Segment ``text_prompt`` (SAM3) and measure 3D ``center_xyz``, ``top_z``, footprint, and ``grasp_yaw`` through the depth image (0 steps; verify mask against image)."""
        camera = _camera(camera, self.CAMERAS)
        prompt = str(text_prompt)
        if not prompt.strip():
            raise ValueError("text_prompt must not be empty")
        kwargs: dict[str, Any] = {
            "text_prompt": prompt,
            "camera": camera,
            "min_score": float(min_score),
        }
        p = self._perception_call("locate", kwargs, observation_id=observation_id)
        centroid = p.get("centroid_rc") or ()

        def num(key: str) -> float | None:
            return float(p[key]) if p.get(key) is not None else None

        center = p.get("center_xyz")
        return ObjectPose(
            found=bool(p.get("found")),
            center_xyz=_tuple3(center) if center is not None else None,
            top_z=num("top_z"),
            height_m=num("height_m"),
            length_m=num("length_m"),
            width_m=num("width_m"),
            long_axis_deg=num("long_axis_deg"),
            grasp_yaw=num("grasp_yaw"),
            score=num("score"),
            centroid=(int(centroid[0]), int(centroid[1])) if len(centroid) == 2 else None,
            area_px=int(p.get("area_px") or 0),
            camera=str(p.get("camera", camera)),
            note=str(p["geometry_error"]) if p.get("geometry_error") else None,
            provenance=deepcopy(p.get("provenance")),
        )

    # -- the VLA ------------------------------------------------------------

    def pi0_pick(self, prompt: str | None = None, arm: str = "right", max_chunks: int = 8) -> Pick:
        """Run frozen Pi0.5 whole-task dual-arm policy for up to ``max_chunks`` chunks (<=50 actions each) until lift heuristic fires.

        ``prompt=None`` uses ``robo.task``; overrides must not contain ``<...>``. Confirm held object in wrist view.
        """
        arm = _arm(arm)
        if int(max_chunks) < 1:
            raise ValueError("max_chunks must be at least 1")
        kwargs: dict[str, Any] = {"arm": arm, "max_chunks": int(max_chunks)}
        if prompt is not None:
            text = str(prompt)
            if not text.strip():
                raise ValueError("prompt must not be empty; pass None to use the task instruction")
            if "<" in text or ">" in text:
                raise ValueError("prompt must not contain template markers such as <target>")
            kwargs["prompt"] = text

        def build(p: dict[str, Any]) -> Pick:
            arms = p.get("arms") or {}
            return Pick(
                success=bool(p.get("success")),
                instruction=str(p.get("instruction") or ""),
                chunks_used=int(p.get("chunks_used", 0)),
                left=_pick_arm(arms.get("left")),
                right=_pick_arm(arms.get("right")),
                monitored_arm=str(p.get("monitored_arm", arm)),
                budget_exhausted=bool(p.get("terminated")),
                truncated=self._latest_state().truncated,
            )

        return self._stateful("pi0_pick", kwargs, build)

    # -- motion -------------------------------------------------------------

    def move_to(
        self,
        xyz: Sequence[float],
        arm: str = "right",
        gripper: int = 0,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        path: str = "auto",
        *,
        motion: MotionProfile | MotionWindow | str | None = None,
        preview: bool = False,
    ) -> Move | dict:
        """Move one arm's grasp point to a world position, with an orientation.

        The grasp point is the middle of the finger pads (``tcp_pos``).  The
        library solves the arm's inverse kinematics for the full pose and,
        with ``path="auto"``, moves the grasp point along a straight line to
        it, with nominal waypoints at most 2 cm / 8 degrees apart. Joint-step
        limits may subdivide them; this is not a speed guarantee. When the
        line leaves the arm's reach it swings the joints to the solution instead.
        Nothing moves when the pose is out of reach or every way there takes
        the arm into the table: ``ik_error`` says why.

        Args:
            xyz: target grasp-point position [x, y, z], metres.
            arm: ``"left"`` or ``"right"``.  The other arm holds its joints.
            gripper: ``robo.CLOSE`` (1) or ``robo.OPEN`` (-1) to command the
                moving arm's gripper on every action of the motion,
                ``robo.KEEP`` (0) to keep commanding what it was last told (a
                held object stays squeezed).  Keep it closed (1) while
                carrying an object.
            pitch / yaw / roll: the orientation to arrive with, degrees (the
                class docstring defines them).  An angle left None keeps its
                current value in the target. With an explicitly requested
                orientation and an EMPTY open gripper the fingers are
                interchangeable, so the pose turned half a turn about the
                pointing direction may be taken when it needs less joint
                travel (``note`` says so; yaw / roll then read 180 off);
                holding something, no half-turn substitution is made.
                Check the reported pose errors, including any near-miss note.
            path: ``"auto"`` (default), ``"line"`` (straight line or nothing)
                or ``"joint"`` (swing the joints: fewer actions, but the grasp
                point does not follow a line and orientation may change en
                route even if the target preserves it: not near objects).
            motion: 'native' uses the original simulator waypoint execution
                (no C2/derivative guarantees); prefer it for observed clear
                empty-hand travel and clear, orientation-preserving transport
                after a broad stable grasp is verified. 'transit' is the smooth travel alternative;
                'approach' for the
                final approach, 'carry' for delicate held-object transport, 'precision'
                for placement/insertion, or robo.motion_profile(velocity, acceleration, jerk), in
                rad/s, rad/s², rad/s³. On timed backends, omitted uses defaults;
                legacy hosts retain geometric stepping. Explicit limits require
                timed substep support and otherwise reject without movement.
                One call ramps from/to rest; use move_both(via=...) to connect
                multiple targets in a single continuous joint trajectory.
                trajectory reports simulation timing and command bounds, not
                measured speed or force. Tracking misses interrupt both native
                and timed moves before later waypoints or endpoint settling.
                Select phases from task intent and current observations, not
                gripper opening alone. Omitted limits remain 1/4/40. Explicit
                carry is faster. motion_window(far='transit', near='approach',
                distance_m=0.02) slows only the last nominal path region in
                the same C2 move. at='start' slows departure before speeding up.
                Use far='carry', near='precision' for a placement approach.
            preview: True returns a read-only planning dict with accepted,
                trajectory.planned_steps, planned_duration_s, limiting_factor
                and budget information. Neither arms nor grippers move. An
                over-budget rejection keeps its estimate. Execution always
                replans from current state; a preview grants no motion permission.
        Returns:
            A planning dict when preview=True, otherwise Move; inspect
            status/stop_reason and test ``reached``. A rejected
            move consumes zero native actions and path is None; planned_path
            may still name the selected geometry. ``ik_error`` only describes
            geometry refusals, never timing support or budget failures. ``blocked``
            flags tracking lag, not confirmed contact. Inspect the actual
            endpoint and scene before a dependent action or retry.
        Raises:
            ValueError: a malformed argument (nothing is sent).
        """
        self._legacy_motion_guard()
        arm = _arm(arm)
        target = _floats(xyz, 3, "xyz")
        command = _command(gripper, allow_keep=True)
        if path not in ("auto", "line", "joint"):
            raise ValueError(f"path must be 'auto', 'line' or 'joint', got {path!r}")
        kwargs: dict[str, Any] = {"xyz": list(target), "arm": arm, "gripper": command, "path": path}
        motion = resolve_motion(motion)
        if type(preview) is not bool:
            raise ValueError("preview must be bool")
        if motion is not None:
            kwargs["motion"] = motion.payload()
        for name, value in (("pitch", pitch), ("yaw", yaw), ("roll", roll)):
            angle = _angle(value, name)
            if angle is not None:
                kwargs[name] = angle
        if preview:
            return self._readonly("preview_move_pose", kwargs)
        return self._stateful("move_pose", kwargs, lambda p: self._move(arm, target, p))

    def try_grasp(
        self, xyz: Sequence[float], arm: str = "right", *,
        pitch: float | None = None, yaw: float | None = None, roll: float | None = None,
        approach: Sequence[float] = (0, 0, 0.05),
        lift: Sequence[float] = (0, 0, 0.025), opening: float = 1.0,
        max_steps: int = 64, preview: bool = False,
    ) -> dict:
        """Try one bounded grasp with fast travel, short local approach and probe.

        xyz is the finger-pad centre at closure, chosen from current images.
        approach is a world offset FROM xyz to the clear pregrasp (2–12 cm);
        lift is a short world offset FROM xyz for the probe (1–6 cm).
        Angles use the same convention as move_to; omitted angles are kept.
        For a vertical grasp specify pitch=90, yaw=<closing axis>, roll=0.
        opening is the initial normalized finger separation in (0, 1].

        Before any movement/opening, preflight the approach, closure position
        and probe with one fixed orientation and a conservative step bound.
        preview=True only returns that plan. No approximate pose or equivalent
        half-turn is substituted. Geometry checks cover robot/table limits,
        not objects, finger clearance or the other arm. Choose a clear route.
        Preview a subsequent carry/turn/place separately before grasping.

        Execution uses native interpolation for clear travel and 4 mm targets
        for the last 2 cm and probe, with measured tracking checks; no C2 or
        force-control guarantee. At most two local target holds are allowed
        while measurable progress continues. A stall, empty close or closure
        lost during the probe stops immediately, with no automatic regrasp.
        max_steps caps ALL actions including opening/closing and corrections.

        Returns phase, phases, status, stop_reason, final_xyz, steps_used and
        retained. retained only means a short probe completed with obstructed
        closure; grasp_verified remains False. Show the wrist/head images and
        confirm the intended object followed before carrying or releasing a
        donor. Prefer a broad solid grasp patch with exposed finger clearance.
        A failed probe leaves the last gripper command in place. Inspect the
        actual state before any recovery. Wrap this attempt in once(); after
        interruption reconcile receipts and continue only remaining work, never
        repeat the entire grasp on an object that may already be held.
        """
        kwargs = dict(xyz=list(_floats(xyz, 3, "xyz")), arm=_arm(arm),
                      approach=list(_floats(approach, 3, "approach")),
                      lift=list(_floats(lift, 3, "lift")), opening=opening, max_steps=max_steps)
        for name, value in (("pitch", pitch), ("yaw", yaw), ("roll", roll)):
            angle = _angle(value, name)
            if angle is not None:
                kwargs[name] = angle
        if type(preview) is not bool:
            raise ValueError("preview must be bool")
        if preview:
            return self._readonly("preview_grasp", kwargs)
        return self._stateful("try_grasp", kwargs, lambda payload: payload)

    def nudge(
        self,
        dxyz: Sequence[float] = (0.0, 0.0, 0.0),
        arm: str = "right",
        *,
        dpitch: float = 0.0,
        dyaw: float = 0.0,
        droll: float = 0.0,
        gripper: int = 0,
        frame: str = "world",
        left: dict | None = None,
        right: dict | None = None,
        stop_on_stall: bool = True,
        independent_stall: bool = False,
        stall_steps: int = 2,
        max_steps: int | None = None,
        reserve_steps: int = 0,
        compact: bool = True,
        max_linear_m: float = 0.06,
        max_angular_deg: float = 20.0,
        allow_table_contact: bool = False,
    ) -> Nudge:
        """Guarded relative TCP step in ``"world"`` or ``"tcp"`` frame (5/3 mm compact steps; ``arm="both"`` takes ``left``/``right`` dicts; ``stop_on_stall`` is kinematic, not force; 0 steps on refusal)."""
        kwargs = self._nudge_kwargs(dxyz, arm, dpitch, dyaw, droll, gripper, frame, left,
                                    right, stop_on_stall, stall_steps, max_steps,
                                    reserve_steps, compact, max_linear_m, max_angular_deg,
                                    allow_table_contact, independent_stall)
        return self._stateful("nudge", kwargs, lambda p: self._nudge_result(kwargs, p))

    def delta_grasp(
        self,
        target: Any = None,
        arm: str = "right",
        *,
        axis: Sequence[float] = (0.0, 0.0, -1.0),
        standoff_m: float = 0.0,
        overdrive_m: float = 0.0,
        opening: float | None = None,
        contact_table: bool = False,
        lift_dxyz: Sequence[float] | None = None,
        left: Any = None,
        right: Any = None,
        independent_stall: bool = True,
        align_tol_m: float = 0.0025,
        max_linear_m: float = 0.06,
        max_steps: int = 36,
        reserve_steps: int = 20,
        require_current_target: bool = False,
        preview: bool = False,
    ) -> DeltaGrasp:
        """Phased close-range pickup/handoff from ~2-5 cm hover (pre-open -> 5 mm align -> 8->3 mm approach -> close -> ``lift_dxyz``; ``arm="both"`` + ``independent_stall`` supported)."""
        if type(preview) is not bool:
            raise ValueError("preview must be bool")
        if type(require_current_target) is not bool:
            raise ValueError("require_current_target must be bool")
        kwargs, targets_to_check = self._delta_grasp_kwargs(
            target, arm, axis, standoff_m, overdrive_m, opening, contact_table,
            lift_dxyz, left, right, align_tol_m, max_linear_m, max_steps, reserve_steps,
            independent_stall,
        )
        if require_current_target:
            for item in targets_to_check:
                self.require_current(item)
        if preview:
            payload = self._readonly("preview_delta_grasp", kwargs)
            return self._delta_grasp_result(kwargs, payload, preview=True)
        return self._stateful(
            "delta_grasp", kwargs, lambda p: self._delta_grasp_result(kwargs, p, preview=False)
        )

    def align_feature(
        self,
        feature: Any = None,
        target: Any = None,
        arm: str = "right",
        *,
        axis: Sequence[float] = (0.0, 0.0, -1.0),
        standoff_m: float | None = None,
        stroke_m: float | None = None,
        stroke_dxyz: Sequence[float] | None = None,
        left: Mapping[str, Any] | None = None,
        right: Mapping[str, Any] | None = None,
        independent_stall: bool = True,
        align_tol_m: float = 0.0025,
        max_linear_m: float = 0.06,
        max_steps: int = 15,
        reserve_steps: int = 20,
        stop_on_stall: bool = True,
        stall_steps: int = 2,
        allow_table_contact: bool = False,
        preview: bool = False,
        require_current_feature: bool = True,
        require_current_target: bool = False,
    ) -> FeatureAlignment:
        """Zero transverse error between held ``feature`` and ``target`` perpendicular to ``axis``, with optional guarded ``stroke_m``/``stroke_dxyz`` (``arm="both"`` takes ``left``/``right`` dicts; ``preview=True`` is 0 steps)."""
        if type(preview) is not bool:
            raise ValueError("preview must be bool")
        if type(require_current_feature) is not bool or type(require_current_target) is not bool:
            raise ValueError("require_current_feature and require_current_target must be bool")
        kwargs, features_to_check, targets_to_check = self._align_feature_kwargs(
            feature, target, arm, axis, standoff_m, stroke_m, stroke_dxyz,
            left, right, independent_stall,
            align_tol_m, max_linear_m, max_steps, reserve_steps,
            stop_on_stall, stall_steps, allow_table_contact,
        )
        if require_current_feature:
            for item in features_to_check:
                if _has_provenance(item):
                    self.require_current(item)
        if require_current_target:
            for item in targets_to_check:
                self.require_current(item)
        if preview:
            payload = self._readonly("preview_align_feature", kwargs)
            return self._align_feature_result(kwargs, payload, preview=True)
        return self._stateful(
            "align_feature", kwargs, lambda p: self._align_feature_result(kwargs, p, preview=False)
        )

    def visual_align_and_insert(
        self,
        goal: str,
        arm: str = "right",
        frame: str = "world",
        max_rounds: int = 8,
        max_steps: int = 40,
        reserve_steps: int = 20,
        stop_on_stall: bool = True,
        crop_wrist: bool = True,
        cameras: Sequence[str] | None = None,
        model: str | None = None,
        base_url: str | None = None,
        policy: Any = None,
        *,
        stop_on_contact_complete: bool = False,
        max_linear_m: float = 0.03,
        max_angular_deg: float = 15.0,
    ) -> VisualAlign:
        """Closed-loop last-mile alignment/insertion via a configured visual-delta (PEAR) policy.

        Each round sends current camera views (plus 2x wrist crop when ``crop_wrist``) and arm
        state to the policy and executes its clamped delta via ``nudge`` until ``done``, zero
        delta, contact completion, or round/step cap. ``policy`` may be a local callable.
        """
        kwargs = self._align_kwargs(goal, arm, frame, max_rounds, max_steps, reserve_steps,
                                    stop_on_stall, crop_wrist, cameras, model, base_url,
                                    stop_on_contact_complete, max_linear_m, max_angular_deg)
        if policy is not None:
            if isinstance(policy, (str, bytes)):
                raise ValueError("policy must be a callable or an object with predict()")
            payload = self._local_visual_align(kwargs, policy)
        else:
            payload = self._stateful("visual_align_and_insert", kwargs, lambda p: p)
        return self._align_result(payload)

    def _visual_servo_tool(self) -> str:
        """Pick ``visual_servo`` when supported as a stateful backend tool, else ``visual_align_and_insert``."""
        toolkit = getattr(self._backend, "_toolkit", None)
        if toolkit is not None:
            tools = getattr(toolkit, "_tools", None)
            if isinstance(tools, Mapping) and "visual_servo" in tools:
                from .hosts import robodojo_native as native

                if "visual_servo" in getattr(native, "STATEFUL", ()):
                    return "visual_servo"
            return "visual_align_and_insert"
        tools = getattr(self._backend, "_tools", None)
        if tools is None:
            tools = getattr(self._backend, "tools", None)
        if isinstance(tools, (Mapping, set, frozenset, list, tuple)):
            return "visual_servo" if "visual_servo" in tools else "visual_align_and_insert"
        return "visual_servo"

    def visual_servo(
        self,
        goal: str,
        arm: str = "right",
        frame: str = "world",
        max_rounds: int = 8,
        max_steps: int = 40,
        reserve_steps: int = 20,
        stop_on_stall: bool = True,
        crop_wrist: bool = True,
        cameras: Sequence[str] | None = None,
        model: str | None = None,
        base_url: str | None = None,
        policy: Any = None,
        *,
        stop_on_contact_complete: bool = False,
        max_linear_m: float = 0.03,
        max_angular_deg: float = 15.0,
    ) -> VisualAlign:
        """General closed-loop visual-delta servoing alias for ``visual_align_and_insert`` (grasp, hang, plug, insert, press)."""
        kwargs = self._align_kwargs(goal, arm, frame, max_rounds, max_steps, reserve_steps,
                                    stop_on_stall, crop_wrist, cameras, model, base_url,
                                    stop_on_contact_complete, max_linear_m, max_angular_deg)
        if policy is not None:
            if isinstance(policy, (str, bytes)):
                raise ValueError("policy must be a callable or an object with predict()")
            payload = self._local_visual_align(kwargs, policy)
        else:
            tool = self._visual_servo_tool()
            try:
                payload = self._stateful(tool, kwargs, lambda p: p)
            except ToolError as exc:
                msg = str(exc).lower()
                if tool == "visual_servo" and not self._pending_actions and (
                    "no tool" in msg or "unknown tool" in msg
                ):
                    payload = self._stateful("visual_align_and_insert", kwargs, lambda p: p)
                else:
                    raise
        return self._align_result(payload)

    @staticmethod
    def _grip_opening(command: int, opening: Any) -> float:
        if isinstance(opening, bool):
            raise ValueError(f"opening must be a number in (0, 1], got {opening!r}")
        try:
            fraction = float(opening)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"opening must be a number in (0, 1], got {opening!r}") from exc
        if not math.isfinite(fraction) or command != -1 or not 0.0 < fraction <= 1.0:
            raise ValueError("opening goes with robo.OPEN and must be in (0, 1]")
        return fraction

    def _parse_grip_spec(self, spec: Any, name: str) -> Any:
        if isinstance(spec, Mapping):
            extra = sorted(set(spec) - {"gripper", "opening"})
            if extra:
                raise ValueError(f"{name} has unknown keys {extra}")
            if "gripper" not in spec:
                raise ValueError(f"{name} mapping must contain 'gripper'")
            cmd = _command(spec["gripper"], allow_keep=True)
            out: dict[str, Any] = {"gripper": cmd}
            if spec.get("opening") is not None:
                out["opening"] = self._grip_opening(cmd, spec["opening"])
            return out
        if isinstance(spec, (tuple, list)) and not isinstance(spec, (str, bytes)):
            if len(spec) != 2:
                raise ValueError(f"{name} tuple must be (gripper, opening), got {spec!r}")
            cmd = _command(spec[0], allow_keep=True)
            if spec[1] is not None:
                return {"gripper": cmd, "opening": self._grip_opening(cmd, spec[1])}
            return {"gripper": cmd}
        return _command(spec, allow_keep=True)

    def set_gripper(
        self,
        arm: str,
        gripper: int | None = None,
        opening: float | None = None,
        *,
        left: Any = None,
        right: Any = None,
    ) -> Gripper:
        """Close (``robo.CLOSE=1``) or open (``robo.OPEN=-1``, optional ``opening`` in ``(0, 1]``) one or ``"both"`` grippers (`left`/`right` per-arm specs supported).

        ``holding`` is not proof of identity: confirm lift in wrist view or ``locate``.
        """
        if arm not in (*self.ARMS, "both"):
            raise ValueError(f"arm must be 'left', 'right' or 'both', got {arm!r}")
        which = str(arm)
        default_cmd: str
        if which in self.ARMS:
            if left is not None or right is not None:
                raise ValueError("left= / right= go with arm='both'")
            if gripper is None:
                raise ValueError("gripper must be 1 (close) or -1 (open)")
            command = _command(gripper, allow_keep=False)
            kwargs: dict[str, Any] = {"arm": which, "gripper": command}
            if opening is not None:
                kwargs["opening"] = self._grip_opening(command, opening)
            default_cmd = "closed" if command > 0 else "open"
        else:
            if left is not None or right is not None:
                if gripper is not None or opening is not None:
                    raise ValueError("pass either gripper/opening or left=/right= for arm='both'")
                kwargs = {"arm": "both"}
                cmds: list[int] = []
                for side, spec in (("left", left), ("right", right)):
                    if spec is not None:
                        parsed = self._parse_grip_spec(spec, side)
                        kwargs[side] = parsed
                        cmd_val = parsed["gripper"] if isinstance(parsed, dict) else int(parsed)
                        if cmd_val != 0:
                            cmds.append(cmd_val)
                if not cmds:
                    default_cmd = "keep"
                elif all(c > 0 for c in cmds):
                    default_cmd = "closed"
                elif all(c < 0 for c in cmds):
                    default_cmd = "open"
                else:
                    default_cmd = "mixed"
            else:
                if gripper is None:
                    raise ValueError("arm='both' requires gripper or left=/right=")
                command = _command(gripper, allow_keep=False)
                kwargs = {"arm": "both", "gripper": command}
                if opening is not None:
                    kwargs["opening"] = self._grip_opening(command, opening)
                default_cmd = "closed" if command > 0 else "open"

        def build(p: dict[str, Any]) -> Gripper:
            status = p.get("status") or {}
            state = self._latest_state()
            width = p.get("width_m")
            fallback_open = (
                state.arm(which).gripper
                if which in self.ARMS
                else min(state.left.gripper, state.right.gripper)
            )
            return Gripper(
                arm=which,
                commanded=str(p.get("gripper") or default_cmd),
                opening=float(p.get("opening", fallback_open)),
                holding=bool(p.get("holding")),
                width_m=float(width) if width is not None else None,
                steps_used=int(p.get("steps_used", 0)),
                step=int(status["step"]) if status.get("step") is not None else None,
                step_limit=(
                    int(status["step_limit"]) if status.get("step_limit") is not None else None
                ),
                truncated=state.truncated,
                arms=dict(p.get("arms") or {}),
            )

        return self._stateful("grip", kwargs, build)

    _BOTH_SPEC_KEYS: ClassVar[frozenset[str]] = frozenset(
        {"xyz", "by", "pitch", "yaw", "roll", "grip", "path", "contact", "gentle"}
    )

    def _prepare_goto_kwargs(
        self,
        arm: str,
        xyz: Any = None,
        *,
        by: Sequence[float] | None = None,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        grip: Any = None,
        path: str = "auto",
        contact: bool = False,
        gentle: bool = False,
        state: State | None = None,
    ) -> tuple[dict[str, Any], tuple[float, float, float], bool]:
        if not isinstance(arm, str) or arm not in self.ARMS:
            raise ValueError(
                f"arm must be 'left' or 'right' (first argument to goto), got {arm!r}"
            )
        if type(contact) is not bool or type(gentle) is not bool:
            raise ValueError("contact and gentle must be bool")
        mapped_path = "joint" if path == "swing" else path
        if mapped_path not in ("auto", "line", "joint"):
            raise ValueError(f"path must be 'auto', 'line' or 'swing', got {path!r}")

        grip_only = (
            xyz is None
            and by is None
            and pitch is None
            and yaw is None
            and roll is None
            and grip is not None
        )
        if xyz is None:
            cur = (state or self.state()).arm(arm)
            base_xyz = cur.tcp_pos
        elif isinstance(xyz, Pose):
            base_xyz = xyz.xyz
            if pitch is None and yaw is None and roll is None:
                pitch, yaw, roll = gripper_angles(xyz.quat)
        else:
            base_xyz = _extract_xyz(xyz, "xyz")

        if by is not None:
            d = _floats(by, 3, "by")
            target_xyz = (base_xyz[0] + d[0], base_xyz[1] + d[1], base_xyz[2] + d[2])
        else:
            target_xyz = base_xyz

        g_cmd = 0
        g_open: float | None = None
        grip_is_open = False
        if grip is None or grip == "keep":
            g_cmd = 0
        elif isinstance(grip, str):
            low = grip.strip().lower()
            if low in ("close", "closed"):
                g_cmd = 1
            elif low == "open":
                g_cmd = -1
                grip_is_open = True
            else:
                raise ValueError(
                    f"grip must be 'open', 'close', 'keep'/None or 0.0..1.0, got {grip!r}"
                )
        elif isinstance(grip, (int, float)) and not isinstance(grip, bool):
            gv = float(grip)
            if not math.isfinite(gv):
                raise ValueError(f"grip must be finite, got {grip!r}")
            if gv == -1.0:
                g_cmd = -1
                grip_is_open = True
            elif 0.0 <= gv <= 1.0:
                if gv <= 0.01:
                    g_cmd = 1
                else:
                    g_cmd = -1
                    g_open = gv
                    grip_is_open = True
            else:
                raise ValueError(
                    f"grip numeric value must be in [0.0, 1.0] (0=close, 1=open), got {grip!r}"
                )
        else:
            raise ValueError(
                f"grip must be 'open', 'close', 'keep'/None or 0.0..1.0, got {grip!r}"
            )

        kwargs: dict[str, Any] = {
            "xyz": list(target_xyz),
            "arm": arm,
            "gripper": g_cmd,
            "path": mapped_path,
        }
        if grip_only:
            kwargs["grip_only"] = True
        if g_open is not None:
            kwargs["opening"] = g_open
        if contact:
            kwargs["contact"] = True
            kwargs["close_delta"] = True
        if gentle:
            kwargs["gentle"] = True
        if not gentle and not contact and g_cmd != 1:
            kwargs["empty_transit"] = True
        for name, value in (("pitch", pitch), ("yaw", yaw), ("roll", roll)):
            angle = _angle(value, name)
            if angle is not None:
                kwargs[name] = angle
        return kwargs, target_xyz, grip_is_open

    def goto(
        self,
        arm: str = "right",
        xyz: Any = None,
        *,
        by: Sequence[float] | None = None,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        grip: Any = None,
        path: str = "auto",
        dry_run: bool = False,
        contact: bool = False,
        gentle: bool = False,
    ) -> Move:
        """Move ``arm`` (``'left'`` or ``'right'``) finger-pad centre to ``xyz`` and/or relative ``by=(dx, dy, dz)``.

        - ``pitch`` / ``yaw`` / ``roll`` (deg): omitted angles keep current pose (``pitch=90`` down: ``yaw=0`` closes along ``x``, ``90`` along ``y``).
        - ``grip``: ``'open'``, ``'close'``, ``None`` (keep), or ``0.0..1.0`` (release held items via ``gripper(arm, 'open')`` after arriving).
        - ``path``: ``'auto'`` | ``'line'`` | ``'swing'``; ``dry_run=True``: 0-step reach check; ``contact=True``: press/seat/push (no ``Blocked``/``Dropped``); ``gentle=True``: slow carry/rotation.
        Raises ``NotExecuted`` (0 steps + alternatives), ``Blocked``, or ``Dropped``.
        """
        if type(dry_run) is not bool:
            raise ValueError("dry_run must be bool")
        kwargs, target_xyz, grip_is_open = self._prepare_goto_kwargs(
            arm,
            xyz,
            by=by,
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            grip=grip,
            path=path,
            contact=contact,
            gentle=gentle,
        )
        kwargs.pop("grip_only", None)

        if dry_run:
            p = self._readonly("preview_move_pose", kwargs)
            p_copy = dict(
                p,
                reached=bool(p.get("accepted")),
                steps_used=int(p.get("planned_steps", 0)),
                dry_run=True,
            )
            return self._move(arm, target_xyz, p_copy)

        m = self._stateful("move_pose", kwargs, lambda p: self._move(arm, target_xyz, p))
        if m.steps_used == 0 and not m.reached:
            raise NotExecuted(m.ik_error or m.note or m.stop_reason or "target pose rejected")
        if m.dropped and not contact:
            raise Dropped(repr(m))
        if not contact and not m.reached:
            empty_down = (
                grip_is_open
                and math.isfinite(m.start_xyz[2])
                and target_xyz[2] < m.start_xyz[2] - 0.01
            )
            lag_thresh_mm = 10.0 if empty_down else 15.0
            if m.blocked or m.stop_reason == "tracking_error" or m.lag_mm > lag_thresh_mm:
                raise Blocked(repr(m))
        return m

    def both(
        self,
        left: Any = None,
        right: Any = None,
        *,
        keep_relative: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Move]:
        """Move both arms together on one native clock (costs ``max(left, right)`` steps, checked for inter-arm clearance).

        Each of ``left`` / ``right`` is ``None`` (hold) or a dict of ``goto`` kwargs (``xyz``, ``by``, ``pitch``, ``yaw``, ``roll``, ``grip``, ``path``, ``contact``, ``gentle``), or ``{'grip': ...}`` alone.
        ``keep_relative=True`` preserves the initial relative TCP transform between both arms (rigid two-handed carry).
        ``dry_run=True`` validates both paths in 0 steps. Returns ``{'left': Move, 'right': Move}``; raises ``NotExecuted``, ``Blocked``, or ``Dropped``.
        """
        if type(dry_run) is not bool or type(keep_relative) is not bool:
            raise ValueError("dry_run and keep_relative must be bool")
        if left is None and right is None:
            raise ValueError("both() requires at least one of left or right")

        raw_specs = {"left": left, "right": right}
        requested = [a for a in self.ARMS if raw_specs[a] is not None]
        cur_state = self.state()
        host_payload: dict[str, Any] = {}
        if keep_relative:
            host_payload["keep_relative"] = True
        targets: dict[str, tuple[float, float, float]] = {}
        grip_open: dict[str, bool] = {}
        contacts: dict[str, bool] = {}

        for arm in self.ARMS:
            raw = raw_specs[arm]
            if raw is None:
                host_payload[arm] = None
                targets[arm] = cur_state.arm(arm).tcp_pos
                grip_open[arm] = False
                contacts[arm] = False
                continue
            if isinstance(raw, Pose) or (
                isinstance(raw, (tuple, list)) and len(raw) == 3
            ):
                spec_map: dict[str, Any] = {"xyz": raw}
            elif isinstance(raw, Mapping):
                spec_map = dict(raw)
            else:
                raise ValueError(
                    f"{arm} must be a dict of goto kwargs, Pose, xyz sequence, or None, got {raw!r}"
                )
            extra = sorted(set(spec_map) - self._BOTH_SPEC_KEYS)
            if extra:
                raise ValueError(
                    f"{arm} has unknown keys {extra}; allowed: {sorted(self._BOTH_SPEC_KEYS)}"
                )
            kw, t_xyz, g_open = self._prepare_goto_kwargs(
                arm,
                spec_map.get("xyz"),
                by=spec_map.get("by"),
                pitch=spec_map.get("pitch"),
                yaw=spec_map.get("yaw"),
                roll=spec_map.get("roll"),
                grip=spec_map.get("grip"),
                path=spec_map.get("path", "auto"),
                contact=spec_map.get("contact", False),
                gentle=spec_map.get("gentle", False),
                state=cur_state,
            )
            kw.pop("arm", None)
            host_payload[arm] = kw
            targets[arm] = t_xyz
            grip_open[arm] = g_open
            contacts[arm] = bool(spec_map.get("contact", False))

        if dry_run:
            p = self._readonly("preview_move_pose_both", host_payload)
            arms_p = p.get("arms") or {}
            out_dry: dict[str, Move] = {}
            for arm in requested:
                ap = dict(arms_p.get(arm) or {})
                ap.update(
                    reached=bool(p.get("accepted")),
                    steps_used=int(p.get("planned_steps", 0)),
                    dry_run=True,
                )
                if not p.get("accepted") and not ap.get("ik_error") and p.get("ik_error"):
                    ap["ik_error"] = p["ik_error"]
                out_dry[arm] = self._move(arm, targets[arm], ap)
            return out_dry

        def _build(p: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Move]]:
            arms_p = p.get("arms") or {}
            moves = {
                arm: self._move(arm, targets[arm], dict(arms_p.get(arm) or {}))
                for arm in requested
            }
            return p, moves

        raw_out, moves = self._stateful("move_pose_both", host_payload, _build)
        steps_used = int(raw_out.get("steps_used", 0))
        if steps_used == 0 and not all(moves[a].reached for a in requested):
            why = (
                raw_out.get("ik_error")
                or raw_out.get("note")
                or raw_out.get("stop_reason")
                or "; ".join(
                    f"{a}: {moves[a].ik_error or moves[a].note or moves[a].stop_reason}"
                    for a in requested
                    if not moves[a].reached
                )
                or "dual target pose rejected"
            )
            raise NotExecuted(str(why))

        arms_raw = raw_out.get("arms") or {}
        if any(
            (arms_raw.get(a) or {}).get("dropped") and not contacts[a]
            for a in self.ARMS
        ):
            summary = "\n".join(repr(moves[a]) for a in requested)
            for a in self.ARMS:
                if a not in moves and (arms_raw.get(a) or {}).get("dropped"):
                    m_hold = self._move(a, targets[a], dict(arms_raw[a]))
                    summary = f"{summary}\n{m_hold!r}"
            raise Dropped(summary)

        for arm in requested:
            m = moves[arm]
            if m.stop_reason == "relative_pose_constraint":
                raise Blocked("\n".join(repr(moves[a]) for a in requested))
            if not contacts[arm] and not m.reached:
                empty_down = (
                    grip_open[arm]
                    and math.isfinite(m.start_xyz[2])
                    and targets[arm][2] < m.start_xyz[2] - 0.01
                )
                lag_thresh_mm = 10.0 if empty_down else 15.0
                if m.blocked or m.stop_reason == "tracking_error" or m.lag_mm > lag_thresh_mm:
                    raise Blocked("\n".join(repr(moves[a]) for a in requested))
        return moves

    def gripper(self, arm: str = "right", opening: str | float = "close") -> Gripper:
        """Close or open ``arm`` (``'left'``, ``'right'``, or ``'both'``): ``'close'``, ``'open'``, or ``0.0..1.0`` (``1.0`` = ~11 cm open).

        Returns ``Gripper`` (``.opening``, ``.width_m``, ``.holding``). Raises ``Blocked`` if an open command stays wedged shut.
        """
        if arm not in (*self.ARMS, "both"):
            raise ValueError(f"arm must be 'left', 'right' or 'both', got {arm!r}")
        cmd: int
        op_val: float | None = None
        want_open: float | None = None
        if isinstance(opening, str):
            low = opening.strip().lower()
            if low in ("close", "closed"):
                cmd = 1
            elif low == "open":
                cmd = -1
                want_open = 1.0
            else:
                raise ValueError(f"opening must be 'open', 'close', or 0.0..1.0, got {opening!r}")
        elif isinstance(opening, (int, float)) and not isinstance(opening, bool):
            val = float(opening)
            if not (math.isfinite(val) and 0.0 <= val <= 1.0):
                raise ValueError(f"opening must be in [0.0, 1.0], got {opening!r}")
            if val <= 0.02:
                cmd = 1
            else:
                cmd = -1
                op_val = val
                want_open = val
        else:
            raise ValueError(f"opening must be 'open', 'close', or 0.0..1.0, got {opening!r}")

        before_open: float | None = None
        if arm in self.ARMS and want_open is not None:
            try:
                before_open = self.state().arm(arm).gripper
            except Exception:
                before_open = None
        res = self.set_gripper(arm, cmd, opening=op_val)
        if (
            before_open is not None
            and want_open is not None
            and want_open >= 0.85
            and before_open < 0.75
            and res.opening < before_open + 0.15
            and res.opening < 0.70
        ):
            raise Blocked(
                f"{res!r} — jaws failed to open clear (possible slot/wall wedge)",
                tool="gripper",
            )
        return res

    def home(self, arm: str = "both", *, open_gripper: bool = False) -> Home:
        """Return ``"left"``, ``"right"``, or ``"both"`` to start joints (pass ``open_gripper=True`` to open grippers and withdraw/home in one call).

        Near a recorded release, withdraws and clears before swinging (no scene collision checking; clear tall obstacles first). Check ``reached``.
        """
        if arm not in (*self.ARMS, "both"):
            raise ValueError(f"arm must be 'left', 'right' or 'both', got {arm!r}")
        if not isinstance(open_gripper, bool):
            raise ValueError("open_gripper must be a bool")
        which = str(arm)
        kwargs: dict[str, Any] = {"arm": which}
        if open_gripper:
            kwargs["open_gripper"] = True

        def build(p: dict[str, Any]) -> Home:
            return Home(
                arm=str(p.get("arm", which)),
                reached=bool(p.get("reached")),
                max_joint_error_rad=float(p.get("max_joint_error_rad", math.inf)),
                steps_used=int(p.get("steps_used", 0)),
                truncated=self._latest_state().truncated,
                stop_reason=p.get("stop_reason"),
                note=p.get("note"),
                clearance_retreat_m=dict(p.get("clearance_retreat_m") or {}),
            )

        return self._stateful("home", kwargs, build)

    def wait(
        self,
        steps: int = 10,
        *,
        until_scene_still: bool = False,
        min_steps: int = 1,
        still_steps: int = 12,
        pixel_tol: float = 3.0,
        roi: Sequence[int] | None = None,
        camera: str = "cam_head",
        reserve_steps: int = 0,
    ) -> Wait:
        """Hold current arm poses and grippers for up to ``steps`` native actions in one call (or early-stop once ``camera`` stays still for ``still_steps``)."""
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError(f"steps must be a non-negative int, got {steps!r}")
        if type(until_scene_still) is not bool:
            raise ValueError(f"until_scene_still must be a bool, got {until_scene_still!r}")
        if isinstance(min_steps, bool) or not isinstance(min_steps, int) or min_steps < 0:
            raise ValueError(f"min_steps must be a non-negative int, got {min_steps!r}")
        if isinstance(still_steps, bool) or not isinstance(still_steps, int) or still_steps < 1:
            raise ValueError(f"still_steps must be an int >= 1, got {still_steps!r}")
        if isinstance(reserve_steps, bool) or not isinstance(reserve_steps, int) or reserve_steps < 0:
            raise ValueError(f"reserve_steps must be a non-negative int, got {reserve_steps!r}")
        if isinstance(pixel_tol, bool):
            raise ValueError(f"pixel_tol must be a positive finite number, got {pixel_tol!r}")
        tol_val = _floats((pixel_tol,), 1, "pixel_tol")[0]
        if tol_val <= 0.0:
            raise ValueError(f"pixel_tol must be > 0, got {pixel_tol!r}")
        cam = _camera(camera, self.CAMERAS)
        roi_list: list[int] | None = None
        if roi is not None:
            if isinstance(roi, (str, bytes)):
                raise ValueError(f"roi must be (r0, c0, r1, c1), got {roi!r}")
            vals = _floats(roi, 4, "roi")
            if any(isinstance(v, bool) or int(f) != f for v, f in zip(roi, vals)):
                raise ValueError(f"roi bounds must be integers, got {roi!r}")
            r0, c0, r1, c1 = (int(f) for f in vals)
            if not (0 <= r0 < r1 and 0 <= c0 < c1):
                raise ValueError(f"roi must satisfy 0 <= r0 < r1 and 0 <= c0 < c1, got {roi!r}")
            roi_list = [r0, c0, r1, c1]

        kwargs: dict[str, Any] = {"steps": int(steps)}
        if until_scene_still:
            kwargs["until_scene_still"] = True
        if min_steps != 1:
            kwargs["min_steps"] = int(min_steps)
        if still_steps != 12:
            kwargs["still_steps"] = int(still_steps)
        if tol_val != 3.0:
            kwargs["pixel_tol"] = tol_val
        if roi_list is not None:
            kwargs["roi"] = roi_list
        if cam != "cam_head":
            kwargs["camera"] = cam
        if reserve_steps != 0:
            kwargs["reserve_steps"] = int(reserve_steps)

        def build(p: dict[str, Any]) -> Wait:
            state = self._latest_state()
            step_val = p.get("step")
            limit_val = p.get("step_limit")
            rem_val = p.get("remaining_episode_steps")
            if rem_val is None and step_val is not None and limit_val is not None:
                rem_val = max(0, int(limit_val) - int(step_val))
            return Wait(
                steps_used=int(p.get("steps_used", 0)),
                still=bool(p.get("still")),
                motion_detected=bool(p.get("motion_detected")),
                still_streak=int(p.get("still_streak", 0)),
                peak_pixel_diff=float(p.get("peak_pixel_diff", 0.0)),
                stop_reason=p.get("stop_reason"),
                step=int(step_val) if step_val is not None else None,
                step_limit=int(limit_val) if limit_val is not None else None,
                remaining_steps=int(rem_val) if rem_val is not None else None,
                truncated=state.truncated,
            )

        return self._stateful("wait", kwargs, build)

    def home_pose(self, arm: str = "both") -> Pose | dict[str, Pose]:
        """Return initial step-0 world TCP ``Pose`` for ``"left"``, ``"right"``, or ``"both"`` (dict; 0 steps)."""
        if arm not in (*self.ARMS, "both"):
            raise ValueError(f"arm must be 'left', 'right' or 'both', got {arm!r}")
        cache: dict[str, Pose] | None = getattr(self, "_home_poses_cache", None)
        if cache is None:
            st0 = self.state(0)
            cache = {}
            for name in self.ARMS:
                arm_state = st0.arm(name)
                if len(arm_state.joints) == 6:
                    cache[name] = self.fk(name, arm_state.joints)
                else:
                    cache[name] = Pose(arm_state.tcp_pos, arm_state.eef_quat)
            self._home_poses_cache = cache
        if arm == "both":
            return dict(cache)
        return cache[arm]

    def pose_from_axes(
        self,
        xyz: Sequence[float],
        point_dir: Sequence[float],
        close_dir: Sequence[float] | None = None,
        *,
        roll_deg: float = 0.0,
    ) -> Pose:
        """Build world TCP ``Pose`` from ``point_dir`` (``+x_tcp``) and optional ``close_dir`` (``+y_tcp``), plus ``roll_deg`` about ``point_dir`` (0 steps)."""
        import numpy as np

        from .hosts import robodojo_kinematics as kin

        pos = _floats(xyz, 3, "xyz")
        p_vec = np.asarray(_floats(point_dir, 3, "point_dir"), dtype=float)
        p_norm = float(np.linalg.norm(p_vec))
        if p_norm < 1e-9:
            raise ValueError("point_dir must be nonzero")
        x_axis = p_vec / p_norm

        if close_dir is None:
            horiz = math.hypot(float(x_axis[0]), float(x_axis[1]))
            if horiz < math.sin(math.radians(1.0)):
                y_axis = np.array([-1.0, 0.0, 0.0], dtype=float)
                y_axis = y_axis - float(np.dot(y_axis, x_axis)) * x_axis
                y_axis /= float(np.linalg.norm(y_axis))
            else:
                y_axis = np.array([-x_axis[1] / horiz, x_axis[0] / horiz, 0.0], dtype=float)
        else:
            c_vec = np.asarray(_floats(close_dir, 3, "close_dir"), dtype=float)
            c_proj = c_vec - float(np.dot(c_vec, x_axis)) * x_axis
            c_norm = float(np.linalg.norm(c_proj))
            if c_norm < 1e-6:
                raise ValueError("close_dir must not be parallel to point_dir")
            y_axis = c_proj / c_norm

        z_axis = np.cross(x_axis, y_axis)
        z_axis /= float(np.linalg.norm(z_axis))
        rot = np.column_stack((x_axis, y_axis, z_axis))
        roll_f = _angle(roll_deg, "roll_deg")
        assert roll_f is not None
        if roll_f != 0.0:
            rot = rot @ kin._rot_x(math.radians(roll_f))
        return Pose(pos, kin.quat_wxyz(rot))

    def fk(
        self,
        arm: str = "right",
        joints: Sequence[float] | None = None,
    ) -> Pose:
        """Local URDF forward kinematics to world TCP ``Pose`` (0 steps; ``joints=None`` uses latest state)."""
        from .hosts import robodojo_kinematics as kin

        which = _arm(arm)
        q = _floats(self._latest_state().arm(which).joints if joints is None else joints, 6, "joints")
        t = kin.fk(which, q)
        tcp_xyz = kin.tcp(t)
        return Pose((float(tcp_xyz[0]), float(tcp_xyz[1]), float(tcp_xyz[2])), kin.quat_wxyz(t[:3, :3]))

    def ik(
        self,
        arm: str,
        target: Any,
        *,
        seed: Sequence[float] | None = None,
        jaw_symmetry: bool = False,
        continuous: bool = False,
        pos_tol_m: float = 0.002,
        rot_tol_deg: float = 1.0,
        other_joints: Sequence[float] | None = None,
        check_other_arm: bool = True,
        opening: float | None = None,
        twist_rad: float = 0.0,
    ) -> IKSolution:
        """0-step URDF IK with table, inter-arm, camera-housing, and ``twist_rad`` checks (``jaw_symmetry`` flips 180 deg; ``continuous`` checks SLERP)."""
        import inspect

        import numpy as np

        from .hosts import robodojo_kinematics as kin

        which = _arm(arm)
        other_arm = "right" if which == "left" else "left"
        if (
            type(jaw_symmetry) is not bool
            or type(continuous) is not bool
            or type(check_other_arm) is not bool
        ):
            raise ValueError("jaw_symmetry, continuous, and check_other_arm must be bool")
        tol_m, tol_deg = float(pos_tol_m), float(rot_tol_deg)
        if not (math.isfinite(tol_m) and tol_m > 0.0 and math.isfinite(tol_deg) and tol_deg > 0.0):
            raise ValueError("pos_tol_m and rot_tol_deg must be positive finite numbers")
        if isinstance(twist_rad, bool):
            raise ValueError(f"twist_rad must be a finite number, got {twist_rad!r}")
        twist_f = _floats((twist_rad,), 1, "twist_rad")[0]
        op_val: float | None = None
        if opening is not None:
            if isinstance(opening, bool):
                raise ValueError(f"opening must be in [0, 1], got {opening!r}")
            op_val = _floats((opening,), 1, "opening")[0]
            if not 0.0 <= op_val <= 1.0:
                raise ValueError(f"opening must be in [0, 1], got {opening!r}")

        state_obj: State | None = None
        if seed is not None:
            cur = _floats(seed, 6, "seed")
            state_obj = self._last_state
            if state_obj is None and check_other_arm and other_joints is None:
                try:
                    state_obj = self._latest_state()
                except Exception:  # noqa: BLE001 - optional when offline seed is explicit
                    state_obj = None
        else:
            state_obj = self._latest_state()
            cur = _floats(state_obj.arm(which).joints, 6, "seed")

        other_q: tuple[float, ...] | None = None
        if check_other_arm:
            if other_joints is not None:
                other_q = _floats(other_joints, 6, "other_joints")
            elif state_obj is not None and len(state_obj.arm(other_arm).joints) == 6:
                other_q = _floats(state_obj.arm(other_arm).joints, 6, "other_joints")

        if op_val is not None:
            arm_opening = op_val
        elif state_obj is not None and math.isfinite(state_obj.arm(which).gripper):
            arm_opening = max(0.0, min(1.0, float(state_obj.arm(which).gripper)))
        else:
            arm_opening = 0.5
        if state_obj is not None and math.isfinite(state_obj.arm(other_arm).gripper):
            other_opening = max(0.0, min(1.0, float(state_obj.arm(other_arm).gripper)))
        else:
            other_opening = 0.5

        start_t = kin.fk(which, cur)
        goal = np.eye(4, dtype=float)
        if isinstance(target, Pose):
            goal[:3, 3] = target.xyz
            goal[:3, :3] = kin.rot_from_quat(target.quat)
        elif isinstance(target, dict):
            if "angles" in target:
                if set(target) != {"xyz", "angles"}:
                    raise ValueError("angle target needs only xyz and angles")
                goal[:3, 3] = _floats(target["xyz"], 3, "target xyz")
                goal[:3, :3] = kin.orientation(*_floats(target["angles"], 3, "target angles"))
            elif "xyz" in target and "quat" in target:
                p = Pose(target["xyz"], target["quat"])
                goal[:3, 3] = p.xyz
                goal[:3, :3] = kin.rot_from_quat(p.quat)
            else:
                raise ValueError("dict target must provide (xyz, angles) or (xyz, quat)")
        else:
            goal[:3, 3] = _floats(target, 3, "target xyz")
            goal[:3, :3] = start_t[:3, :3]

        candidates = [(goal, False)]
        if jaw_symmetry:
            flipped_goal = goal.copy()
            flipped_goal[:3, :3] = goal[:3, :3] @ kin._rot_x(math.pi)
            candidates.append((flipped_goal, True))

        inter_fn = getattr(kin, "inter_arm_violations", None)
        housing_fn = getattr(kin, "housing_exposure_penalty", None)
        twist_fn = getattr(kin, "twist_margin_rad", None)
        best_params = inspect.signature(kin.best_solution).parameters

        def _check_inter(q_arm: Sequence[float]) -> list[str]:
            if not (check_other_arm and other_q is not None and callable(inter_fn)):
                return []
            if which == "left":
                return list(
                    inter_fn(
                        q_arm,
                        other_q,
                        left_opening=arm_opening,
                        right_opening=other_opening,
                    )
                )
            return list(
                inter_fn(
                    other_q,
                    q_arm,
                    left_opening=other_opening,
                    right_opening=arm_opening,
                )
            )

        weights = np.array([2.0, 2.0, 1.5, 1.0, 1.0, 0.5], dtype=float)
        cur_arr = np.asarray(cur, dtype=float)
        evaluated: list[tuple[tuple[Any, ...], IKSolution]] = []
        for cand_goal, is_flipped in candidates:
            inter_violations: list[str] = []
            if continuous:
                ways, why = kin.line_path(
                    which, cur, cand_goal, pos_tol=tol_m, rot_tol_deg=tol_deg
                )
                if why is None:
                    q_sol = tuple(float(v) for v in (ways[-1] if ways else cur))
                    end = kin.fk(which, q_sol)
                    pos_err = float(np.linalg.norm(cand_goal[:3, 3] - kin.tcp(end)))
                    rot_err = kin.rotation_error(cand_goal[:3, :3], end[:3, :3])
                    table_collides = bool(kin.clearance_violations(which, q_sol))
                    for wq in (ways or [q_sol]):
                        v_list = _check_inter(wq)
                        if v_list:
                            inter_violations = v_list
                            break
                    collides = table_collides or bool(inter_violations)
                    ok = pos_err <= tol_m and rot_err <= tol_deg and not collides
                    if ok:
                        reason = None
                    elif inter_violations:
                        reason = f"inter_arm_collision:{','.join(inter_violations)}"
                    elif table_collides:
                        reason = "collides_with_table"
                    else:
                        reason = "ik_tolerance"
                else:
                    last_q = ways[-1] if ways else cur
                    res = kin.solve(which, cand_goal, last_q, pos_tol=tol_m, rot_tol_deg=tol_deg)
                    q_sol = res.q
                    pos_err, rot_err = res.pos_err_m, res.rot_err_deg
                    inter_violations = _check_inter(q_sol)
                    collides = bool(res.collides or "into the table" in why or inter_violations)
                    ok = False
                    reason = why
            else:
                best_kwargs: dict[str, Any] = {
                    "pos_tol": tol_m,
                    "rot_tol_deg": tol_deg,
                    "extra_seeds": [(0.0,) * 6],
                }
                if "other_arm_q" in best_params and other_q is not None:
                    best_kwargs["other_arm_q"] = other_q
                if "opening" in best_params:
                    best_kwargs["opening"] = arm_opening
                if "other_opening" in best_params:
                    best_kwargs["other_opening"] = other_opening
                if "twist_rad" in best_params:
                    best_kwargs["twist_rad"] = twist_f
                res = kin.best_solution(which, cand_goal, cur, **best_kwargs)
                q_sol = res.q
                pos_err, rot_err = res.pos_err_m, res.rot_err_deg
                inter_violations = _check_inter(q_sol)
                collides = bool(res.collides or inter_violations)
                ok = bool(res.ok and not collides)
                if ok:
                    reason = None
                elif inter_violations:
                    reason = f"inter_arm_collision:{','.join(inter_violations)}"
                elif collides:
                    reason = "collides_with_table"
                else:
                    reason = "unreachable"

            end_fk = kin.fk(which, q_sol)
            end_tcp = kin.tcp(end_fk)
            sol_pose = Pose(
                (float(end_tcp[0]), float(end_tcp[1]), float(end_tcp[2])),
                kin.quat_wxyz(end_fk[:3, :3]),
            )
            margins = tuple(
                float(min(qv - lo, hi - qv))
                for qv, (lo, hi) in zip(q_sol, kin.JOINT_LIMITS, strict=True)
            )
            min_margin = min(margins)
            if callable(twist_fn):
                t_margin = float(twist_fn(q_sol, twist_rad=twist_f))
            else:
                lo5, hi5 = kin.JOINT_LIMITS[5]
                q5 = float(q_sol[5])
                t_margin = min(q5 - lo5, hi5 - q5, (q5 + twist_f) - lo5, hi5 - (q5 + twist_f))
            housing_pen = (
                float(housing_fn(which, q_sol, other_q))
                if (callable(housing_fn) and other_q is not None)
                else 0.0
            )
            q_arr = np.asarray(q_sol, dtype=float)
            max_delta = float(np.max(np.abs(q_arr - cur_arr)))
            weighted = float(np.sum(weights * np.abs(q_arr - cur_arr)))
            twist_insufficient = twist_f != 0.0 and t_margin < 0.0
            twist_tight = twist_f != 0.0 and t_margin < 0.25
            geom_ok = ok
            if ok and twist_insufficient:
                ok = False
                reason = "insufficient_twist_margin"
            score = (
                not ok,
                not geom_ok,
                collides,
                twist_insufficient,
                twist_tight,
                min_margin < 0.35,
                (
                    weighted
                    + 4.0 * housing_pen
                    - 0.5 * min(min_margin, 1.0)
                    - (0.3 * min(max(t_margin, 0.0), 1.0) if twist_f != 0.0 else 0.0)
                )
                if geom_ok
                else (pos_err + 0.1 * math.radians(rot_err)),
                is_flipped,
            )
            evaluated.append(
                (
                    score,
                    IKSolution(
                        ok=ok,
                        collides=collides,
                        joints=q_sol,
                        pose=sol_pose,
                        pos_err_m=pos_err,
                        rot_err_deg=rot_err,
                        min_margin_rad=min_margin,
                        joint_margins_rad=margins,
                        max_delta_rad=max_delta,
                        flipped_jaw=is_flipped,
                        reason=reason,
                    ),
                )
            )
        return min(evaluated, key=lambda item: item[0])[1]

    @staticmethod
    def _ik_goal_matrix(kin: Any, target: Any, start_t: Any) -> Any:
        import numpy as np

        goal = np.eye(4, dtype=float)
        if isinstance(target, Pose):
            goal[:3, 3] = target.xyz
            goal[:3, :3] = kin.rot_from_quat(target.quat)
        elif isinstance(target, dict):
            if "angles" in target:
                if set(target) != {"xyz", "angles"}:
                    raise ValueError("angle target needs only xyz and angles")
                goal[:3, 3] = _floats(target["xyz"], 3, "target xyz")
                goal[:3, :3] = kin.orientation(*_floats(target["angles"], 3, "target angles"))
            elif "xyz" in target and "quat" in target:
                p = Pose(target["xyz"], target["quat"])
                goal[:3, 3] = p.xyz
                goal[:3, :3] = kin.rot_from_quat(p.quat)
            else:
                raise ValueError("dict target must provide (xyz, angles) or (xyz, quat)")
        else:
            goal[:3, 3] = _floats(target, 3, "target xyz")
            goal[:3, :3] = start_t[:3, :3]
        return goal

    def ik_both(
        self,
        left: Any = None,
        right: Any = None,
        *,
        left_seed: Sequence[float] | None = None,
        right_seed: Sequence[float] | None = None,
        jaw_symmetry: bool = False,
        continuous: bool = False,
        pos_tol_m: float = 0.002,
        rot_tol_deg: float = 1.0,
        left_opening: float | None = None,
        right_opening: float | None = None,
        left_twist_rad: float = 0.0,
        right_twist_rad: float = 0.0,
    ) -> DualIKSolution:
        """0-step joint bimanual URDF IK (omitted arm holds; ``jaw_symmetry`` turns ``+z_link6`` housings away & checks twist; ``continuous`` checks sync SLERP)."""
        import numpy as np

        from .hosts import robodojo_kinematics as kin

        if type(jaw_symmetry) is not bool or type(continuous) is not bool:
            raise ValueError("jaw_symmetry and continuous must be bool")
        if isinstance(pos_tol_m, bool) or isinstance(rot_tol_deg, bool):
            raise ValueError("pos_tol_m and rot_tol_deg must be positive finite numbers")
        tol_m, tol_deg = float(pos_tol_m), float(rot_tol_deg)
        if not (math.isfinite(tol_m) and tol_m > 0.0 and math.isfinite(tol_deg) and tol_deg > 0.0):
            raise ValueError("pos_tol_m and rot_tol_deg must be positive finite numbers")
        if isinstance(left_twist_rad, bool) or isinstance(right_twist_rad, bool):
            raise ValueError("left_twist_rad and right_twist_rad must be finite numbers")
        twists = {
            "left": _floats((left_twist_rad,), 1, "left_twist_rad")[0],
            "right": _floats((right_twist_rad,), 1, "right_twist_rad")[0],
        }
        explicit_openings: dict[str, float | None] = {}
        for side, raw_op in (("left", left_opening), ("right", right_opening)):
            if raw_op is None:
                explicit_openings[side] = None
            else:
                if isinstance(raw_op, bool):
                    raise ValueError(f"{side}_opening must be in [0, 1], got {raw_op!r}")
                op_v = _floats((raw_op,), 1, f"{side}_opening")[0]
                if not 0.0 <= op_v <= 1.0:
                    raise ValueError(f"{side}_opening must be in [0, 1], got {raw_op!r}")
                explicit_openings[side] = op_v

        need_seed = left_seed is None or right_seed is None
        need_opening = left_opening is None or right_opening is None
        state_obj: State | None = None
        if need_seed:
            state_obj = self._latest_state()
        elif need_opening:
            state_obj = self._last_state
            if state_obj is None:
                try:
                    state_obj = self._latest_state()
                except Exception:  # noqa: BLE001
                    state_obj = None

        cur_joints: dict[str, tuple[float, ...]] = {}
        openings: dict[str, float] = {}
        for side, raw_seed in (("left", left_seed), ("right", right_seed)):
            if raw_seed is not None:
                cur_joints[side] = _floats(raw_seed, 6, f"{side}_seed")
            else:
                assert state_obj is not None
                cur_joints[side] = _floats(state_obj.arm(side).joints, 6, f"{side}_seed")
            if explicit_openings[side] is not None:
                openings[side] = float(explicit_openings[side])
            elif state_obj is not None and math.isfinite(state_obj.arm(side).gripper):
                openings[side] = max(0.0, min(1.0, float(state_obj.arm(side).gripper)))
            else:
                openings[side] = 0.5

        weights = np.array([2.0, 2.0, 1.5, 1.0, 1.0, 0.5], dtype=float)
        inter_fn = getattr(kin, "inter_arm_violations", None)
        min_dist_fn = getattr(
            kin, "inter_arm_min_distance", getattr(kin, "_inter_arm_min_distance", None)
        )
        housing_fn = getattr(kin, "housing_exposure_penalty", None)
        twist_fn = getattr(kin, "twist_margin_rad", None)

        def _twist_margin(q_arm: Sequence[float], twist_f: float) -> float:
            if callable(twist_fn):
                return float(twist_fn(q_arm, twist_rad=twist_f))
            lo5, hi5 = kin.JOINT_LIMITS[5]
            q5 = float(q_arm[5])
            return min(q5 - lo5, hi5 - q5, (q5 + twist_f) - lo5, hi5 - (q5 + twist_f))

        def _arm_candidates(side: str, target: Any) -> list[dict[str, Any]]:
            cur = cur_joints[side]
            cur_arr = np.asarray(cur, dtype=float)
            twist_f = twists[side]
            if target is None:
                table_bad = bool(kin.clearance_violations(side, cur))
                return [
                    {
                        "q": cur,
                        "pos_err": 0.0,
                        "rot_err": 0.0,
                        "table_collides": table_bad,
                        "geom_ok": not table_bad,
                        "is_flipped": False,
                        "ways": [cur] if continuous else None,
                        "geom_reason": "collides_with_table" if table_bad else None,
                    }
                ]
            start_t = kin.fk(side, cur)
            goal = self._ik_goal_matrix(kin, target, start_t)
            orientations = [(goal, False)]
            if jaw_symmetry:
                flipped = goal.copy()
                flipped[:3, :3] = goal[:3, :3] @ kin._rot_x(math.pi)
                orientations.append((flipped, True))

            if continuous:
                out_c: list[dict[str, Any]] = []
                for cand_goal, is_flipped in orientations:
                    ways, why = kin.line_path(
                        side, cur, cand_goal, pos_tol=tol_m, rot_tol_deg=tol_deg
                    )
                    if why is None:
                        q_sol = tuple(float(v) for v in (ways[-1] if ways else cur))
                        end = kin.fk(side, q_sol)
                        pos_err = float(np.linalg.norm(cand_goal[:3, 3] - kin.tcp(end)))
                        rot_err = kin.rotation_error(cand_goal[:3, :3], end[:3, :3])
                        table_bad = bool(kin.clearance_violations(side, q_sol))
                        geom_ok = pos_err <= tol_m and rot_err <= tol_deg and not table_bad
                        geom_reason = (
                            None
                            if geom_ok
                            else ("collides_with_table" if table_bad else "ik_tolerance")
                        )
                        cand_ways = list(ways) if ways else [q_sol]
                    else:
                        last_q = ways[-1] if ways else cur
                        res = kin.solve(side, cand_goal, last_q, pos_tol=tol_m, rot_tol_deg=tol_deg)
                        q_sol = res.q
                        pos_err, rot_err = res.pos_err_m, res.rot_err_deg
                        table_bad = bool(res.collides or "into the table" in why)
                        geom_ok = False
                        geom_reason = why
                        cand_ways = list(ways) if ways else [q_sol]
                    out_c.append(
                        {
                            "q": q_sol,
                            "pos_err": pos_err,
                            "rot_err": rot_err,
                            "table_collides": table_bad,
                            "geom_ok": geom_ok,
                            "is_flipped": is_flipped,
                            "ways": cand_ways,
                            "geom_reason": geom_reason,
                        }
                    )
                return out_c

            # Multi-seed solve matching kin.best_solution seed coverage
            seeds: list[Any] = [cur_arr]
            for d in (math.pi, -math.pi):
                s = cur_arr.copy()
                s[5] = s[5] + d
                if kin.JOINT_LIMITS[5][0] <= s[5] <= kin.JOINT_LIMITS[5][1]:
                    seeds.append(s)
            if jaw_symmetry or twist_f != 0.0:
                for q6_seed in (-2.5, 0.0, 2.5):
                    if abs(q6_seed - cur_arr[5]) > 0.4:
                        s = cur_arr.copy()
                        s[5] = q6_seed
                        seeds.append(s)
            seeds.append(np.zeros(6, dtype=float))
            rng = np.random.default_rng(0)
            seeds.extend(cur_arr + rng.normal(0.0, 0.6, size=6) for _ in range(6))

            out_s: list[dict[str, Any]] = []
            for cand_goal, is_flipped in orientations:
                valid: list[tuple[tuple[bool, float], Any]] = []
                misses: list[Any] = []
                for s in seeds:
                    res = kin.solve(side, cand_goal, s, pos_tol=tol_m, rot_tol_deg=tol_deg)
                    if res.ok and not res.collides:
                        t_bad = twist_f != 0.0 and _twist_margin(res.q, twist_f) < 0.0
                        travel = float(np.sum(weights * np.abs(np.asarray(res.q, dtype=float) - cur_arr)))
                        valid.append(((t_bad, travel), res))
                    else:
                        misses.append(res)
                if valid:
                    valid.sort(key=lambda item: item[0])
                    kept: list[Any] = []
                    for _, res in valid:
                        if any(
                            max(abs(a - b) for a, b in zip(res.q, prev.q, strict=True)) <= 1e-2
                            for prev in kept
                        ):
                            continue
                        kept.append(res)
                        if len(kept) >= 3:
                            break
                    for res in kept:
                        out_s.append(
                            {
                                "q": res.q,
                                "pos_err": res.pos_err_m,
                                "rot_err": res.rot_err_deg,
                                "table_collides": False,
                                "geom_ok": True,
                                "is_flipped": is_flipped,
                                "ways": None,
                                "geom_reason": None,
                            }
                        )
                else:
                    best_miss = min(
                        misses,
                        key=lambda r: (
                            not r.ok,
                            r.collides,
                            r.pos_err_m + 0.1 * math.radians(r.rot_err_deg),
                        ),
                    )
                    out_s.append(
                        {
                            "q": best_miss.q,
                            "pos_err": best_miss.pos_err_m,
                            "rot_err": best_miss.rot_err_deg,
                            "table_collides": bool(best_miss.collides),
                            "geom_ok": False,
                            "is_flipped": is_flipped,
                            "ways": None,
                            "geom_reason": "collides_with_table" if best_miss.collides else "unreachable",
                        }
                    )
            return out_s

        left_cands = _arm_candidates("left", left)
        right_cands = _arm_candidates("right", right)

        def _precompute_arm(side: str, cand: dict[str, Any]) -> dict[str, Any]:
            q_sol = cand["q"]
            end_fk = kin.fk(side, q_sol)
            end_tcp = kin.tcp(end_fk)
            sol_pose = Pose(
                (float(end_tcp[0]), float(end_tcp[1]), float(end_tcp[2])),
                kin.quat_wxyz(end_fk[:3, :3]),
            )
            margins = tuple(
                float(min(qv - lo, hi - qv))
                for qv, (lo, hi) in zip(q_sol, kin.JOINT_LIMITS, strict=True)
            )
            min_margin = min(margins)
            twist_f = twists[side]
            t_margin = _twist_margin(q_sol, twist_f)
            q_arr = np.asarray(q_sol, dtype=float)
            cur_arr = np.asarray(cur_joints[side], dtype=float)
            return {
                **cand,
                "pose": sol_pose,
                "margins": margins,
                "min_margin": min_margin,
                "t_margin": t_margin,
                "twist_bad": twist_f != 0.0 and t_margin < 0.0,
                "twist_tight": twist_f != 0.0 and t_margin < 0.25,
                "max_delta": float(np.max(np.abs(q_arr - cur_arr))),
                "weighted": float(np.sum(weights * np.abs(q_arr - cur_arr))),
            }

        left_pre = [_precompute_arm("left", c) for c in left_cands]
        right_pre = [_precompute_arm("right", c) for c in right_cands]

        lo_op, ro_op = openings["left"], openings["right"]
        start_viols: list[str] = []
        start_dist: float | None = None
        if continuous and callable(inter_fn):
            start_viols = list(
                inter_fn(cur_joints["left"], cur_joints["right"], left_opening=lo_op, right_opening=ro_op)
            )
            if start_viols and callable(min_dist_fn):
                start_dist = float(
                    min_dist_fn(
                        cur_joints["left"], cur_joints["right"], left_opening=lo_op, right_opening=ro_op
                    )
                )

        evaluated: list[tuple[tuple[Any, ...], DualIKSolution]] = []
        for cL in left_pre:
            qL = cL["q"]
            for cR in right_pre:
                qR = cR["q"]
                end_viols = (
                    list(inter_fn(qL, qR, left_opening=lo_op, right_opening=ro_op))
                    if callable(inter_fn)
                    else []
                )
                end_clear = (
                    float(min_dist_fn(qL, qR, left_opening=lo_op, right_opening=ro_op))
                    if callable(min_dist_fn)
                    else math.inf
                )
                if continuous and callable(inter_fn):
                    waysL = cL["ways"] or [qL]
                    waysR = cR["ways"] or [qR]
                    n_steps = max(len(waysL), len(waysR))
                    pairs = [
                        (waysL[min(i, len(waysL) - 1)], waysR[min(i, len(waysR) - 1)])
                        for i in range(n_steps)
                    ]
                    traj_viols: list[str] = []
                    min_way_clear = end_clear
                    if start_viols and start_dist is not None and callable(min_dist_fn):
                        finL, finR = pairs[-1]
                        fin_bad = list(inter_fn(finL, finR, left_opening=lo_op, right_opening=ro_op))
                        if fin_bad:
                            fin_d = float(
                                min_dist_fn(finL, finR, left_opening=lo_op, right_opening=ro_op)
                            )
                            if fin_d <= start_dist + 0.002:
                                traj_viols = fin_bad
                        if not traj_viols:
                            for wqL, wqR in pairs:
                                bad = list(
                                    inter_fn(wqL, wqR, left_opening=lo_op, right_opening=ro_op)
                                )
                                if bad:
                                    d = float(
                                        min_dist_fn(wqL, wqR, left_opening=lo_op, right_opening=ro_op)
                                    )
                                    if d < start_dist - 0.001:
                                        traj_viols = bad
                                        min_way_clear = min(min_way_clear, d)
                                        break
                        pair_viols = traj_viols
                        pair_clear = end_clear if not pair_viols else min_way_clear
                    else:
                        for wqL, wqR in pairs:
                            bad = list(inter_fn(wqL, wqR, left_opening=lo_op, right_opening=ro_op))
                            if callable(min_dist_fn):
                                d = float(
                                    min_dist_fn(wqL, wqR, left_opening=lo_op, right_opening=ro_op)
                                )
                                if d < min_way_clear:
                                    min_way_clear = d
                            if bad and not traj_viols:
                                traj_viols = bad
                        pair_viols = traj_viols or end_viols
                        pair_clear = min_way_clear
                else:
                    pair_viols = end_viols
                    pair_clear = end_clear

                violations = tuple(dict.fromkeys(str(v) for v in pair_viols))
                inter_collides = bool(violations)
                l_collides = bool(cL["table_collides"] or inter_collides)
                r_collides = bool(cR["table_collides"] or inter_collides)
                l_ok = bool(cL["geom_ok"] and not inter_collides and not cL["twist_bad"])
                r_ok = bool(cR["geom_ok"] and not inter_collides and not cR["twist_bad"])

                def _arm_reason(c_arm: dict[str, Any], arm_ok: bool) -> str | None:
                    if arm_ok:
                        return None
                    if not c_arm["geom_ok"]:
                        return c_arm["geom_reason"] or (
                            "collides_with_table" if c_arm["table_collides"] else "unreachable"
                        )
                    if inter_collides:
                        return f"inter_arm_collision:{','.join(violations)}"
                    return "insufficient_twist_margin"

                l_reason = _arm_reason(cL, l_ok)
                r_reason = _arm_reason(cR, r_ok)
                sol_l = IKSolution(
                    ok=l_ok,
                    collides=l_collides,
                    joints=qL,
                    pose=cL["pose"],
                    pos_err_m=cL["pos_err"],
                    rot_err_deg=cL["rot_err"],
                    min_margin_rad=cL["min_margin"],
                    joint_margins_rad=cL["margins"],
                    max_delta_rad=cL["max_delta"],
                    flipped_jaw=cL["is_flipped"],
                    reason=l_reason,
                )
                sol_r = IKSolution(
                    ok=r_ok,
                    collides=r_collides,
                    joints=qR,
                    pose=cR["pose"],
                    pos_err_m=cR["pos_err"],
                    rot_err_deg=cR["rot_err"],
                    min_margin_rad=cR["min_margin"],
                    joint_margins_rad=cR["margins"],
                    max_delta_rad=cR["max_delta"],
                    flipped_jaw=cR["is_flipped"],
                    reason=r_reason,
                )
                dual_collides = bool(cL["table_collides"] or cR["table_collides"] or inter_collides)
                dual_ok = l_ok and r_ok
                if dual_ok:
                    dual_reason: str | None = None
                elif inter_collides:
                    dual_reason = f"inter_arm_collision:{','.join(violations)}"
                elif not l_ok and not r_ok:
                    dual_reason = f"left:{l_reason}; right:{r_reason}"
                elif not l_ok:
                    dual_reason = f"left:{l_reason}"
                else:
                    dual_reason = f"right:{r_reason}"

                housing_pen = (
                    float(housing_fn("left", qL, qR)) + float(housing_fn("right", qR, qL))
                    if callable(housing_fn)
                    else 0.0
                )
                geom_both_ok = bool(cL["geom_ok"] and cR["geom_ok"] and not inter_collides)
                twist_bad = bool(cL["twist_bad"] or cR["twist_bad"])
                twist_tight = bool(cL["twist_tight"] or cR["twist_tight"])
                min_joint_margin = min(cL["min_margin"], cR["min_margin"])
                clear_term = min(max(pair_clear, 0.0), 0.15) if math.isfinite(pair_clear) else 0.15
                score = (
                    not dual_ok,
                    not geom_both_ok,
                    dual_collides,
                    twist_bad,
                    twist_tight,
                    min_joint_margin < 0.35,
                    (
                        cL["weighted"]
                        + cR["weighted"]
                        + 10.0 * housing_pen
                        - 4.0 * clear_term
                        - 0.5 * min(min_joint_margin, 1.0)
                        - (0.3 * min(max(cL["t_margin"], 0.0), 1.0) if twists["left"] != 0.0 else 0.0)
                        - (0.3 * min(max(cR["t_margin"], 0.0), 1.0) if twists["right"] != 0.0 else 0.0)
                    )
                    if geom_both_ok
                    else (
                        (cL["pos_err"] + cR["pos_err"])
                        + 0.1 * math.radians(cL["rot_err"] + cR["rot_err"])
                        - (pair_clear if math.isfinite(pair_clear) else 0.0)
                    ),
                    int(cL["is_flipped"]) + int(cR["is_flipped"]),
                )
                evaluated.append(
                    (
                        score,
                        DualIKSolution(
                            ok=dual_ok,
                            collides=dual_collides,
                            clearance_m=pair_clear,
                            violations=violations,
                            left=sol_l,
                            right=sol_r,
                            reason=dual_reason,
                        ),
                    )
                )
        return min(evaluated, key=lambda item: item[0])[1]

    def view_pose(
        self,
        target: Any,
        arm: str = "right",
        *,
        reference_camera: str = "cam_head",
        distance_m: float = 0.24,
        min_parallax_deg: float = 25.0,
        seed: Sequence[float] | None = None,
        other_joints: Sequence[float] | None = None,
        check_other_arm: bool = True,
        opening: float | None = None,
        other_opening: float | None = None,
        continuous: bool = False,
    ) -> ViewSolution:
        """0-step reachable, unoccluded wrist-camera vantage for ``target`` vs ``reference_camera`` (returns TCP ``pose`` + predicted ``pixel``; pass ``other_joints`` for Topology 4)."""
        from .hosts import robodojo_kinematics as kin
        from .hosts import robodojo_sight as sight

        which = _arm(arm)
        other_arm = "right" if which == "left" else "left"
        own_cam = f"cam_{which}_wrist"
        ref_cam = _camera(reference_camera, self.CAMERAS)
        if ref_cam == own_cam:
            raise ValueError(f"reference_camera must differ from {own_cam!r}")
        target_xyz = _extract_xyz(target, "target")
        if (
            type(check_other_arm) is not bool
            or type(continuous) is not bool
            or isinstance(distance_m, bool)
            or isinstance(min_parallax_deg, bool)
        ):
            raise ValueError(
                "check_other_arm/continuous must be bool; distance_m/min_parallax_deg must be numbers"
            )
        dist_f = _floats((distance_m,), 1, "distance_m")[0]
        if not 0.12 <= dist_f <= 0.55:
            raise ValueError(f"distance_m must be in [0.12, 0.55], got {distance_m!r}")
        par_f = _floats((min_parallax_deg,), 1, "min_parallax_deg")[0]
        if not 0.0 <= par_f <= 85.0:
            raise ValueError(f"min_parallax_deg must be in [0.0, 85.0], got {min_parallax_deg!r}")

        ops: dict[str, float | None] = {}
        for side, label, raw_op in (
            (which, "opening", opening),
            (other_arm, "other_opening", other_opening),
        ):
            if raw_op is None:
                ops[side] = None
            else:
                if isinstance(raw_op, bool):
                    raise ValueError(f"{label} must be in [0, 1], got {raw_op!r}")
                val = _floats((raw_op,), 1, label)[0]
                if not 0.0 <= val <= 1.0:
                    raise ValueError(f"{label} must be in [0, 1], got {raw_op!r}")
                ops[side] = val

        need_other_q = check_other_arm or ref_cam != "cam_head"
        need_state = seed is None or (need_other_q and other_joints is None)
        state_obj: State | None = None
        if need_state:
            state_obj = self._latest_state()
        elif ops[which] is None or (need_other_q and ops[other_arm] is None):
            state_obj = self._last_state
            if state_obj is None:
                try:
                    state_obj = self._latest_state()
                except Exception:  # noqa: BLE001
                    state_obj = None

        cur_q = (
            _floats(seed, 6, "seed")
            if seed is not None
            else _floats(state_obj.arm(which).joints, 6, "seed")  # type: ignore[union-attr]
        )
        other_q: tuple[float, ...] | None = None
        if need_other_q:
            if other_joints is not None:
                other_q = _floats(other_joints, 6, "other_joints")
            elif state_obj is not None and len(state_obj.arm(other_arm).joints) == 6:
                other_q = _floats(state_obj.arm(other_arm).joints, 6, "other_joints")

        def _resolved_opening(side: str) -> float:
            if ops[side] is not None:
                return float(ops[side])  # type: ignore[arg-type]
            if state_obj is not None and math.isfinite(state_obj.arm(side).gripper):
                return max(0.0, min(1.0, float(state_obj.arm(side).gripper)))
            return 0.5

        arm_op = _resolved_opening(which)
        other_op = _resolved_opening(other_arm)

        if ref_cam == "cam_head":
            ref_view = sight.head_view()
        else:
            if other_q is None:
                raise ToolError("view_pose", f"Cannot derive {ref_cam} pose without {other_arm} joints")
            other_fk = kin.fk(other_arm, other_q)
            ref_view = sight.wrist_view(
                [*other_fk[:3, 3].tolist(), *kin.quat_wxyz(other_fk[:3, :3])]
            )

        try:
            raw = sight.solve_view_pose(
                which,
                target_xyz,
                ref_view,
                seed=cur_q,
                distance_m=dist_f,
                min_parallax_deg=par_f,
                other_joints=other_q,
                check_other_arm=check_other_arm,
                opening=arm_op,
                other_opening=other_op,
                continuous=continuous,
            )
        except ValueError as exc:
            raise ToolError("view_pose", str(exc)) from exc

        pose = (
            Pose(raw["tcp_xyz"], raw["quat"])
            if raw["tcp_xyz"] is not None and raw["quat"] is not None
            else None
        )
        return ViewSolution(
            ok=bool(raw["ok"]),
            arm=str(raw["arm"]),
            camera=str(raw["camera"]),
            pose=pose,
            joints=tuple(raw["joints"]),
            pixel=raw["pixel"],
            depth_m=float(raw["depth_m"]),
            parallax_deg=float(raw["parallax_deg"]),
            clearance_m=float(raw["clearance_m"]),
            occluded=bool(raw["occluded"]),
            min_margin_rad=float(raw["min_margin_rad"]),
            max_delta_rad=float(raw["max_delta_rad"]),
            reason=raw["reason"],
        )

    # -- internals ----------------------------------------------------------

    def _latest_state(self) -> State:
        if self._last_state is None:
            return self.state()
        return self._last_state

    def _move(self, arm: str, target: tuple[float, ...], p: dict[str, Any]) -> Move:
        commanded = p.get("target_xyz")
        angles = p.get("final_angles") or p.get("target_angles") or {}
        steps = int(p.get("steps_used", 0))
        reached = bool(p.get("reached"))
        planned = p.get("planned_path", p.get("path"))
        reason = p.get("stop_reason")
        if reason is None and not reached and not p.get("dry_run"):  # older geometric hosts
            reason = "ik_path_rejected" if p.get("ik_error") else "final_target_not_reached"
        rem_raw = p.get("remaining_episode_steps")
        rem_steps = int(rem_raw) if isinstance(rem_raw, (int, float)) and not isinstance(rem_raw, bool) else None
        return Move(
            arm=str(p.get("arm", arm)),
            target_xyz=_tuple3(commanded if commanded is not None else target),
            start_xyz=_tuple3(p.get("start_xyz")),
            final_xyz=_tuple3(p.get("final_xyz") or p.get("start_xyz")),
            dist_to_target_m=float(p.get("dist_to_target_m", 0.0 if p.get("dry_run") and p.get("accepted") else math.inf)),
            orientation_error_deg=float(p.get("orientation_error_deg", 0.0 if p.get("dry_run") and p.get("accepted") else math.nan)),
            pitch=float(angles.get("pitch", math.nan)),
            yaw=float(angles.get("yaw", math.nan)),
            roll=float(angles.get("roll", math.nan)),
            reached=reached,
            path=str(p["path"]) if steps and p.get("path") else None,
            ik_error=str(p["ik_error"]) if p.get("ik_error") else None,
            note=str(p["note"]) if p.get("note") else None,
            blocked=bool(p.get("blocked")),
            steps_used=steps,
            truncated=self._latest_state().truncated,
            trajectory=p.get("trajectory"),
            status=p.get("status") or ("completed" if reached else
                                       "partial" if steps else "rejected"),
            planned_path=str(planned) if planned else None,
            stop_reason=reason,
            tracking=p.get("tracking"),
            dropped=bool(p.get("dropped")),
            dry_run=bool(p.get("dry_run")),
            lag_mm=float(p.get("lag_mm", 0.0)),
            remaining_steps=rem_steps,
        )

    # -- guarded nudges and the visual delta loop (internals) -------------------

    @staticmethod
    def _bounded(value: Any, name: str, high: float) -> float:
        try:
            out = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a number, got {value!r}") from exc
        if isinstance(value, bool) or not math.isfinite(out) or not 0 < out <= high:
            raise ValueError(f"{name} must be in (0, {high}], got {value!r}")
        return out

    @staticmethod
    def _count(value: Any, name: str, low: int, high: int | None = None) -> int:
        if type(value) is not int or value < low or (high is not None and value > high):
            span = f"[{low}, {high}]" if high is not None else f">= {low}"
            raise ValueError(f"{name} must be an integer {span}, got {value!r}")
        return value

    def _delta_spec(self, spec: Any, name: str) -> dict[str, Any]:
        if not isinstance(spec, dict):
            raise ValueError(f"{name} must be a dict with dxyz / dpitch / dyaw / droll / gripper")
        extra = sorted(set(spec) - {"dxyz", "dpitch", "dyaw", "droll", "gripper"})
        if extra:
            raise ValueError(f"{name} has unknown keys {extra}")
        out: dict[str, Any] = {"dxyz": list(_floats(spec.get("dxyz", (0, 0, 0)), 3,
                                                    f"{name}.dxyz"))}
        for key in ("dpitch", "dyaw", "droll"):
            out[key] = _angle(spec.get(key, 0.0), f"{name}.{key}") or 0.0
        out["gripper"] = _command(spec.get("gripper", 0), allow_keep=True)
        return out

    def _nudge_kwargs(self, dxyz, arm, dpitch, dyaw, droll, gripper, frame, left, right,
                      stop_on_stall, stall_steps, max_steps, reserve_steps, compact,
                      max_linear_m, max_angular_deg,
                      allow_table_contact: bool = False,
                      independent_stall: bool = False) -> dict[str, Any]:
        if arm not in (*self.ARMS, "both"):
            raise ValueError(f"arm must be 'left', 'right' or 'both', got {arm!r}")
        if frame not in ("world", "tcp"):
            raise ValueError(f"frame must be 'world' or 'tcp', got {frame!r}")
        if (type(stop_on_stall) is not bool or type(compact) is not bool
                or type(allow_table_contact) is not bool
                or type(independent_stall) is not bool):
            raise ValueError(
                "stop_on_stall, independent_stall, compact and allow_table_contact must be bool"
            )
        if allow_table_contact and not compact:
            raise ValueError("allow_table_contact=True requires compact=True")
        kwargs: dict[str, Any] = dict(
            arm=arm, frame=frame, stop_on_stall=stop_on_stall, compact=compact,
            allow_table_contact=allow_table_contact,
            stall_steps=self._count(stall_steps, "stall_steps", 1, 5),
            reserve_steps=self._count(reserve_steps, "reserve_steps", 0),
            max_linear_m=self._bounded(max_linear_m, "max_linear_m", 0.12),
            max_angular_deg=self._bounded(max_angular_deg, "max_angular_deg", 45.0))
        if independent_stall:
            kwargs["independent_stall"] = True
        if max_steps is not None:
            kwargs["max_steps"] = self._count(max_steps, "max_steps", 1)
        single = self._delta_spec(dict(dxyz=dxyz, dpitch=dpitch, dyaw=dyaw, droll=droll,
                                       gripper=gripper), "delta")
        if arm == "both":
            if any(single["dxyz"]) or single["gripper"] or any(
                    single[k] for k in ("dpitch", "dyaw", "droll")):
                raise ValueError("arm='both' takes its deltas as left={...} / right={...}")
            if left is None and right is None:
                raise ValueError("arm='both' needs left={...} and/or right={...}")
            for name, spec in (("left", left), ("right", right)):
                if spec is not None:
                    kwargs[name] = self._delta_spec(spec, name)
        else:
            if left is not None or right is not None:
                raise ValueError("left= / right= deltas go with arm='both'")
            kwargs.update(single)
        return kwargs

    def _nudge_result(self, kwargs: dict[str, Any], p: dict[str, Any]) -> Nudge:
        arms = dict(p.get("arms") or {})
        angles = p.get("final_angles") or {}
        achieved = (p.get("achieved_delta") or {}).get(kwargs["frame"]) or {}
        dists = [float(a.get("dist_to_target_m", math.nan)) for a in arms.values()]
        turns = [float(a.get("orientation_error_deg", math.nan)) for a in arms.values()]
        return Nudge(
            arm=str(p.get("arm", kwargs["arm"])),
            frame=str(p.get("frame", kwargs["frame"])),
            status=str(p.get("status") or "rejected"),
            reached=bool(p.get("reached")),
            stalled=bool(p.get("stalled")),
            stop_reason=p.get("stop_reason"),
            steps_used=int(p.get("steps_used", 0)),
            planned_steps=int(p.get("planned_steps", 0)),
            final_xyz=_tuple3(p.get("final_xyz")),
            pitch=float(angles.get("pitch", math.nan)),
            yaw=float(angles.get("yaw", math.nan)),
            roll=float(angles.get("roll", math.nan)),
            dist_to_target_m=float(p.get("dist_to_target_m", max(dists, default=math.nan))),
            orientation_error_deg=float(p.get("orientation_error_deg",
                                              max(turns, default=math.nan))),
            achieved=dict(achieved),
            holding=bool(p.get("holding")),
            opening=float(p.get("opening", math.nan)),
            ik_error=str(p["ik_error"]) if p.get("ik_error") else None,
            note=str(p["note"]) if p.get("note") else None,
            truncated=self._latest_state().truncated,
            arms=arms,
        )

    def _validate_delta_grasp_arm_opts(
        self, axis, standoff_m, overdrive_m, opening, contact_table, lift_dxyz, align_tol_m, prefix: str = "",
    ) -> tuple[tuple[float, ...], float, float, float | None, bool, tuple[float, ...] | None, float]:
        ax = _floats(axis, 3, f"{prefix}axis")
        if math.sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]) <= 1e-9:
            raise ValueError(f"{prefix}axis must be non-zero")
        if type(contact_table) is not bool:
            raise ValueError(f"{prefix}contact_table must be bool")
        if isinstance(standoff_m, bool):
            raise ValueError(f"{prefix}standoff_m must be >= 0, got {standoff_m!r}")
        s_val = _floats((standoff_m,), 1, f"{prefix}standoff_m")[0]
        if s_val < 0.0:
            raise ValueError(f"{prefix}standoff_m must be >= 0, got {standoff_m!r}")
        if isinstance(overdrive_m, bool):
            raise ValueError(f"{prefix}overdrive_m must be >= 0, got {overdrive_m!r}")
        o_val = _floats((overdrive_m,), 1, f"{prefix}overdrive_m")[0]
        if o_val < 0.0:
            raise ValueError(f"{prefix}overdrive_m must be >= 0, got {overdrive_m!r}")
        tol = self._bounded(align_tol_m, f"{prefix}align_tol_m", 0.02)
        if tol < 0.0005:
            raise ValueError(f"{prefix}align_tol_m must be in [0.0005, 0.02], got {align_tol_m!r}")
        op_val: float | None = None
        if opening is not None:
            if isinstance(opening, bool):
                raise ValueError(f"{prefix}opening must be in (0, 1], got {opening!r}")
            op_val = _floats((opening,), 1, f"{prefix}opening")[0]
            if not 0.0 < op_val <= 1.0:
                raise ValueError(f"{prefix}opening must be in (0, 1], got {opening!r}")
        lv: tuple[float, ...] | None = None
        if lift_dxyz is not None:
            lv = _floats(lift_dxyz, 3, f"{prefix}lift_dxyz")
            if math.sqrt(lv[0] * lv[0] + lv[1] * lv[1] + lv[2] * lv[2]) <= 1e-6:
                raise ValueError(f"{prefix}lift_dxyz must be non-zero")
        return ax, s_val, o_val, op_val, contact_table, lv, tol

    def _delta_grasp_kwargs(
        self, target, arm, axis, standoff_m, overdrive_m, opening, contact_table,
        lift_dxyz, left, right, align_tol_m, max_linear_m, max_steps, reserve_steps,
        independent_stall: bool = True,
    ) -> tuple[dict[str, Any], list[Any]]:
        if arm not in (*self.ARMS, "both"):
            raise ValueError(f"arm must be 'left', 'right' or 'both', got {arm!r}")
        if type(independent_stall) is not bool:
            raise ValueError("independent_stall must be bool")
        which = str(arm)
        ax, s_val, o_val, op_val, ct_val, lv, tol = self._validate_delta_grasp_arm_opts(
            axis, standoff_m, overdrive_m, opening, contact_table, lift_dxyz, align_tol_m,
        )
        max_lin = self._bounded(max_linear_m, "max_linear_m", 0.12)
        max_st = self._count(max_steps, "max_steps", 1)
        res_st = self._count(reserve_steps, "reserve_steps", 0)
        if which in self.ARMS:
            if left is not None or right is not None:
                raise ValueError("left= / right= go with arm='both'")
            if target is None:
                raise ValueError("target is required for single-arm delta_grasp")
            t_xyz = _extract_xyz(target, "target")
            kwargs: dict[str, Any] = {
                "target_xyz": list(t_xyz),
                "arm": which,
                "axis": list(ax),
                "standoff_m": s_val,
                "overdrive_m": o_val,
                "contact_table": ct_val,
                "align_tol_m": tol,
                "max_linear_m": max_lin,
                "max_steps": max_st,
                "reserve_steps": res_st,
            }
            if op_val is not None:
                kwargs["opening"] = op_val
            if lv is not None:
                kwargs["lift_dxyz"] = list(lv)
            return kwargs, [target]

        if target is not None:
            raise ValueError("arm='both' takes targets via left= and right=, not target=")
        if left is None or right is None:
            raise ValueError("arm='both' requires both left= and right=")
        allowed = {
            "target", "target_xyz", "axis", "standoff_m", "overdrive_m",
            "opening", "contact_table", "lift_dxyz", "align_tol_m",
        }
        arm_kwargs: dict[str, dict[str, Any]] = {}
        targets_to_check: list[Any] = []
        for side, spec in (("left", left), ("right", right)):
            is_config = isinstance(spec, Mapping) and not (
                any(k in spec for k in ("xyz", "world_xyz", "center_xyz"))
                and "target" not in spec
                and "target_xyz" not in spec
            )
            if is_config:
                extra = sorted(set(spec) - allowed)
                if extra:
                    raise ValueError(f"{side} has unknown keys {extra}")
                if "target" in spec and "target_xyz" in spec:
                    raise ValueError(f"{side} must specify only one of 'target' or 'target_xyz'")
                arm_target = spec.get("target") if "target" in spec else spec.get("target_xyz")
                if arm_target is None:
                    raise ValueError(f"{side} mapping must contain 'target'")
                a_ax, a_s, a_o, a_op, a_ct, a_lv, a_tol = self._validate_delta_grasp_arm_opts(
                    spec.get("axis", ax),
                    spec.get("standoff_m", s_val),
                    spec.get("overdrive_m", o_val),
                    spec.get("opening", op_val),
                    spec.get("contact_table", ct_val),
                    spec.get("lift_dxyz", lv),
                    spec.get("align_tol_m", tol),
                    prefix=f"{side}.",
                )
            else:
                arm_target = spec
                a_ax, a_s, a_o, a_op, a_ct, a_lv, a_tol = ax, s_val, o_val, op_val, ct_val, lv, tol
            t_xyz = _extract_xyz(arm_target, f"{side}.target")
            targets_to_check.append(arm_target)
            entry: dict[str, Any] = {
                "target_xyz": list(t_xyz),
                "axis": list(a_ax),
                "standoff_m": a_s,
                "overdrive_m": a_o,
                "contact_table": a_ct,
                "align_tol_m": a_tol,
            }
            if a_op is not None:
                entry["opening"] = a_op
            if a_lv is not None:
                entry["lift_dxyz"] = list(a_lv)
            arm_kwargs[side] = entry

        kwargs = {
            "target_xyz": None,
            "arm": "both",
            "independent_stall": independent_stall,
            "left": arm_kwargs["left"],
            "right": arm_kwargs["right"],
            "align_tol_m": tol,
            "max_linear_m": max_lin,
            "max_steps": max_st,
            "reserve_steps": res_st,
        }
        return kwargs, targets_to_check

    def _delta_grasp_result(
        self, kwargs: dict[str, Any], p: dict[str, Any], *, preview: bool
    ) -> DeltaGrasp:
        angles = p.get("final_angles") or {}
        open_pre = p.get("opening_after_preopen")
        closed_op = p.get("closed_opening")
        open_lift = p.get("opening_after_lift")
        width = p.get("width_m")
        return DeltaGrasp(
            arm=str(p.get("arm", kwargs["arm"])),
            status=str(p.get("status") or "rejected"),
            aligned=bool(p.get("aligned")),
            reached=bool(p.get("reached")),
            accepted=bool(p.get("accepted")),
            preview=bool(p.get("preview", preview)),
            stalled=bool(p.get("stalled")),
            table_contact_stalled=bool(p.get("table_contact_stalled")),
            stop_reason=p.get("stop_reason"),
            target_xyz=_tuple3(p.get("target_xyz", kwargs.get("target_xyz"))),
            axis=_tuple3(p.get("axis", kwargs.get("axis", (0.0, 0.0, -1.0)))),
            standoff_m=float(p.get("standoff_m", kwargs.get("standoff_m", 0.0))),
            overdrive_m=float(p.get("overdrive_m", kwargs.get("overdrive_m", 0.0))),
            contact_table=bool(p.get("contact_table", kwargs.get("contact_table", False))),
            transverse_error_before_m=float(p.get("transverse_error_before_m", math.nan)),
            transverse_error_after_m=float(p.get("transverse_error_after_m", math.nan)),
            opening_before=float(p.get("opening_before", math.nan)),
            opening_after_preopen=float(open_pre) if open_pre is not None else None,
            closed=bool(p.get("closed")),
            closed_opening=float(closed_op) if closed_op is not None else None,
            opening_after_lift=float(open_lift) if open_lift is not None else None,
            retained_closure=bool(p.get("retained_closure")),
            holding=bool(p.get("holding")),
            opening=float(p.get("opening", math.nan)),
            width_m=float(width) if width is not None else None,
            lift_status=str(p["lift_status"]) if p.get("lift_status") is not None else None,
            preopen_steps_used=int(p.get("preopen_steps_used", 0)),
            align_steps_used=int(p.get("align_steps_used", 0)),
            approach_steps_used=int(p.get("approach_steps_used", 0)),
            close_steps_used=int(p.get("close_steps_used", 0)),
            lift_steps_used=int(p.get("lift_steps_used", 0)),
            steps_used=int(p.get("steps_used", 0)),
            planned_steps=int(p.get("planned_steps", 0)),
            final_xyz=_tuple3(p.get("final_xyz")),
            pitch=float(angles.get("pitch", math.nan)),
            yaw=float(angles.get("yaw", math.nan)),
            roll=float(angles.get("roll", math.nan)),
            ik_error=str(p["ik_error"]) if p.get("ik_error") else None,
            note=str(p["note"]) if p.get("note") else None,
            truncated=self._latest_state().truncated,
            arms=dict(p.get("arms") or {}),
        )

    def _validate_align_arm_opts(
        self, axis, standoff_m, stroke_m, stroke_dxyz, align_tol_m, allow_table_contact, prefix: str = "",
    ) -> tuple[tuple[float, ...], float | None, float | None, tuple[float, ...] | None, float, bool]:
        ax = _floats(axis, 3, f"{prefix}axis")
        if math.sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]) <= 1e-9:
            raise ValueError(f"{prefix}axis must be non-zero")
        if type(allow_table_contact) is not bool:
            raise ValueError(f"{prefix}allow_table_contact must be bool")
        tol = self._bounded(align_tol_m, f"{prefix}align_tol_m", 0.02)
        if tol < 0.0005:
            raise ValueError(f"{prefix}align_tol_m must be in [0.0005, 0.02], got {align_tol_m!r}")
        s_val: float | None = None
        if standoff_m is not None:
            if isinstance(standoff_m, bool):
                raise ValueError(f"{prefix}standoff_m must be a number >= 0, got {standoff_m!r}")
            s_val = _floats((standoff_m,), 1, f"{prefix}standoff_m")[0]
            if s_val < 0.0:
                raise ValueError(f"{prefix}standoff_m must be >= 0, got {standoff_m!r}")
        if stroke_m is not None and stroke_dxyz is not None:
            raise ValueError("pass at most one of stroke_m or stroke_dxyz")
        st_val: float | None = None
        sv: tuple[float, ...] | None = None
        if stroke_m is not None:
            if isinstance(stroke_m, bool):
                raise ValueError(f"{prefix}stroke_m must be > 0, got {stroke_m!r}")
            st_val = _floats((stroke_m,), 1, f"{prefix}stroke_m")[0]
            if st_val <= 0.0:
                raise ValueError(f"{prefix}stroke_m must be > 0, got {stroke_m!r}")
        elif stroke_dxyz is not None:
            sv = _floats(stroke_dxyz, 3, f"{prefix}stroke_dxyz")
            if math.sqrt(sv[0] * sv[0] + sv[1] * sv[1] + sv[2] * sv[2]) <= 1e-6:
                raise ValueError(f"{prefix}stroke_dxyz must be non-zero")
        return ax, s_val, st_val, sv, tol, allow_table_contact

    def _align_feature_kwargs(
        self, feature, target, arm, axis, standoff_m, stroke_m, stroke_dxyz,
        left, right, independent_stall,
        align_tol_m, max_linear_m, max_steps, reserve_steps,
        stop_on_stall, stall_steps, allow_table_contact: bool = False,
    ) -> tuple[dict[str, Any], list[Any], list[Any]]:
        if arm not in (*self.ARMS, "both"):
            raise ValueError(f"arm must be 'left', 'right' or 'both', got {arm!r}")
        which = str(arm)
        if (
            type(stop_on_stall) is not bool
            or type(allow_table_contact) is not bool
            or type(independent_stall) is not bool
        ):
            raise ValueError("stop_on_stall, independent_stall and allow_table_contact must be bool")
        ax, s_val, st_val, sv, tol, atc = self._validate_align_arm_opts(
            axis, standoff_m, stroke_m, stroke_dxyz, align_tol_m, allow_table_contact,
        )
        max_lin = self._bounded(max_linear_m, "max_linear_m", 0.12)
        max_st = self._count(max_steps, "max_steps", 1)
        res_st = self._count(reserve_steps, "reserve_steps", 0)
        stall_st = self._count(stall_steps, "stall_steps", 1, 5)

        if which in self.ARMS:
            if left is not None or right is not None:
                raise ValueError("left= / right= go with arm='both'")
            if feature is None or target is None:
                raise ValueError("feature and target are required for single-arm align_feature")
            f_xyz = _extract_xyz(feature, "feature")
            t_xyz = _extract_xyz(target, "target")
            kwargs: dict[str, Any] = {
                "feature_xyz": list(f_xyz),
                "target_xyz": list(t_xyz),
                "arm": which,
                "axis": list(ax),
                "align_tol_m": tol,
                "max_linear_m": max_lin,
                "max_steps": max_st,
                "reserve_steps": res_st,
                "stop_on_stall": stop_on_stall,
                "stall_steps": stall_st,
                "allow_table_contact": atc,
            }
            if s_val is not None:
                kwargs["standoff_m"] = s_val
            if st_val is not None:
                kwargs["stroke_m"] = st_val
            elif sv is not None:
                kwargs["stroke_dxyz"] = list(sv)
            return kwargs, [feature], [target]

        if feature is not None or target is not None:
            raise ValueError("arm='both' takes feature/target via left= and right=")
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            raise ValueError("arm='both' requires left={...} and right={...} mappings")
        allowed = {
            "feature", "feature_xyz", "target", "target_xyz", "axis",
            "standoff_m", "stroke_m", "stroke_dxyz", "align_tol_m", "allow_table_contact",
        }
        arm_kwargs: dict[str, dict[str, Any]] = {}
        features_to_check: list[Any] = []
        targets_to_check: list[Any] = []
        for side, spec in (("left", left), ("right", right)):
            extra = sorted(set(spec) - allowed)
            if extra:
                raise ValueError(f"{side} has unknown keys {extra}")
            if "feature" in spec and "feature_xyz" in spec:
                raise ValueError(f"{side} must specify only one of 'feature' or 'feature_xyz'")
            if "target" in spec and "target_xyz" in spec:
                raise ValueError(f"{side} must specify only one of 'target' or 'target_xyz'")
            arm_feature = spec.get("feature") if "feature" in spec else spec.get("feature_xyz")
            arm_target = spec.get("target") if "target" in spec else spec.get("target_xyz")
            if arm_feature is None or arm_target is None:
                raise ValueError(f"{side} mapping must contain 'feature' and 'target'")
            if "stroke_m" in spec or "stroke_dxyz" in spec:
                raw_st = spec.get("stroke_m")
                raw_sd = spec.get("stroke_dxyz")
            else:
                raw_st = st_val
                raw_sd = sv
            a_ax, a_s, a_st, a_sv, a_tol, a_atc = self._validate_align_arm_opts(
                spec.get("axis", ax),
                spec.get("standoff_m", s_val),
                raw_st,
                raw_sd,
                spec.get("align_tol_m", tol),
                spec.get("allow_table_contact", atc),
                prefix=f"{side}.",
            )
            f_xyz = _extract_xyz(arm_feature, f"{side}.feature")
            t_xyz = _extract_xyz(arm_target, f"{side}.target")
            features_to_check.append(arm_feature)
            targets_to_check.append(arm_target)
            entry: dict[str, Any] = {
                "feature_xyz": list(f_xyz),
                "target_xyz": list(t_xyz),
                "axis": list(a_ax),
                "align_tol_m": a_tol,
                "allow_table_contact": a_atc,
            }
            if a_s is not None:
                entry["standoff_m"] = a_s
            if a_st is not None:
                entry["stroke_m"] = a_st
            elif a_sv is not None:
                entry["stroke_dxyz"] = list(a_sv)
            arm_kwargs[side] = entry

        kwargs = {
            "feature_xyz": None,
            "target_xyz": None,
            "arm": "both",
            "independent_stall": independent_stall,
            "left": arm_kwargs["left"],
            "right": arm_kwargs["right"],
            "align_tol_m": tol,
            "max_linear_m": max_lin,
            "max_steps": max_st,
            "reserve_steps": res_st,
            "stop_on_stall": stop_on_stall,
            "stall_steps": stall_st,
            "allow_table_contact": atc,
        }
        return kwargs, features_to_check, targets_to_check

    def _align_feature_result(
        self, kwargs: dict[str, Any], p: dict[str, Any], *, preview: bool
    ) -> FeatureAlignment:
        angles = p.get("final_angles") or {}
        req_stroke = p.get("requested_stroke_m")
        ach_stroke = p.get("achieved_stroke_m")
        standoff = p.get("standoff_m")
        sb = p.get("suggested_backoff_dxyz")
        return FeatureAlignment(
            arm=str(p.get("arm", kwargs["arm"])),
            status=str(p.get("status") or "rejected"),
            aligned=bool(p.get("aligned")),
            reached=bool(p.get("reached")),
            accepted=bool(p.get("accepted")),
            preview=bool(p.get("preview", preview)),
            stalled=bool(p.get("stalled")),
            stop_reason=p.get("stop_reason"),
            feature_xyz=_tuple3(p.get("feature_xyz", kwargs.get("feature_xyz"))),
            target_xyz=_tuple3(p.get("target_xyz", kwargs.get("target_xyz"))),
            axis=_tuple3(p.get("axis", kwargs.get("axis", (0.0, 0.0, -1.0)))),
            axial_gap_m=float(p.get("axial_gap_m", math.nan)),
            transverse_delta=_tuple3(p.get("transverse_delta")),
            planned_dxyz=_tuple3(p.get("planned_dxyz")),
            transverse_error_before_m=float(p.get("transverse_error_before_m", math.nan)),
            transverse_error_after_m=float(p.get("transverse_error_after_m", math.nan)),
            standoff_m=float(standoff) if standoff is not None else None,
            stroke_status=str(p["stroke_status"]) if p.get("stroke_status") is not None else None,
            requested_stroke_m=float(req_stroke) if req_stroke is not None else None,
            achieved_stroke_m=float(ach_stroke) if ach_stroke is not None else None,
            align_steps_used=int(p.get("align_steps_used", 0)),
            stroke_steps_used=int(p.get("stroke_steps_used", 0)),
            steps_used=int(p.get("steps_used", 0)),
            planned_steps=int(p.get("planned_steps", 0)),
            final_xyz=_tuple3(p.get("final_xyz")),
            pitch=float(angles.get("pitch", math.nan)),
            yaw=float(angles.get("yaw", math.nan)),
            roll=float(angles.get("roll", math.nan)),
            holding=bool(p.get("holding")),
            opening=float(p.get("opening", math.nan)),
            ik_error=str(p["ik_error"]) if p.get("ik_error") else None,
            note=str(p["note"]) if p.get("note") else None,
            truncated=self._latest_state().truncated,
            rim_contact_suspected=bool(p.get("rim_contact_suspected")),
            suggested_backoff_dxyz=_tuple3(sb) if sb is not None else None,
            arms=dict(p.get("arms") or {}),
        )

    def _align_kwargs(self, goal, arm, frame, max_rounds, max_steps, reserve_steps,
                      stop_on_stall, crop_wrist, cameras, model, base_url,
                      stop_on_contact_complete, max_linear_m, max_angular_deg) -> dict[str, Any]:
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("goal must be a non-empty string")
        if arm not in (*self.ARMS, "both"):
            raise ValueError(f"arm must be 'left', 'right' or 'both', got {arm!r}")
        if frame not in ("world", "tcp"):
            raise ValueError(f"frame must be 'world' or 'tcp', got {frame!r}")
        for name, flag in (("stop_on_stall", stop_on_stall), ("crop_wrist", crop_wrist),
                           ("stop_on_contact_complete", stop_on_contact_complete)):
            if type(flag) is not bool:
                raise ValueError(f"{name} must be bool")
        kwargs: dict[str, Any] = dict(
            goal=goal, arm=arm, frame=frame,
            max_rounds=self._count(max_rounds, "max_rounds", 1, 32),
            max_steps=self._count(max_steps, "max_steps", 1, 400),
            reserve_steps=self._count(reserve_steps, "reserve_steps", 0),
            stop_on_stall=stop_on_stall, crop_wrist=crop_wrist,
            stop_on_contact_complete=stop_on_contact_complete,
            max_linear_m=self._bounded(max_linear_m, "max_linear_m", 0.12),
            max_angular_deg=self._bounded(max_angular_deg, "max_angular_deg", 45.0))
        if cameras is not None:
            kwargs["cameras"] = [_camera(c, self.CAMERAS) for c in cameras]
        for name, value in (("model", model), ("base_url", base_url)):
            if value is not None:
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{name} must be a non-empty string or None")
                kwargs[name] = value
        return kwargs

    def _local_visual_align(self, kwargs: dict[str, Any], policy: Any) -> dict[str, Any]:
        """The visual delta loop in this process: a Python policy, one nudge per move."""

        from . import visual_delta as vd

        arm = kwargs["arm"]
        arms = self.ARMS if arm == "both" else (arm,)
        views = kwargs.get("cameras") or (
            list(self.CAMERAS) if arm == "both" else ["cam_head", f"cam_{arm}_wrist"])
        chosen = vd.as_policy(policy)
        last: dict[str, Any] = {}

        def poses(state: State) -> dict[str, dict[str, Any]]:
            return {name: {"xyz": list(state.arm(name).tcp_pos), "pitch": state.arm(name).pitch,
                           "yaw": state.arm(name).yaw, "roll": state.arm(name).roll,
                           "opening": state.arm(name).gripper} for name in arms}

        def observe(images: bool = True) -> dict[str, Any]:
            shots = []
            for camera in views if images else ():
                try:
                    picture = self.image(camera)
                except Exception:  # noqa: BLE001 - a missing view is left out
                    continue
                shots.append({"label": camera, "png": vd.encode_png(picture)})
                if kwargs["crop_wrist"] and camera.endswith("_wrist"):
                    from .hosts.robodojo_visual_delta import crop_center

                    shots.append({"label": f"{camera}_crop",
                                  "png": vd.encode_png(crop_center(picture))})
            return {"poses": poses(self.state()), "images": shots,
                    "remaining_steps": last.get("remaining_episode_steps")}

        def execute(specs: dict[str, dict[str, Any]], steps_left: int) -> dict[str, Any]:
            call: dict[str, Any] = dict(
                arm=arm, frame=kwargs["frame"], stop_on_stall=kwargs["stop_on_stall"],
                stall_steps=2, compact=True, max_steps=steps_left,
                reserve_steps=kwargs["reserve_steps"], max_linear_m=kwargs["max_linear_m"],
                max_angular_deg=kwargs["max_angular_deg"])
            if arm == "both":
                call.update({name: dict(spec) for name, spec in specs.items()})
            else:
                call.update(specs[arm])
            try:
                payload = self._stateful("nudge", call, lambda p: p)
            except ToolError as exc:
                return {"status": "rejected", "stop_reason": "invalid_delta", "steps_used": 0,
                        "ik_error": str(exc)}
            last.clear()
            last.update(payload)
            return payload

        out = vd.run_visual_delta_loop(
            goal=kwargs["goal"], arm=arm, frame=kwargs["frame"], policy=chosen,
            observe=observe, execute=execute, step_allowance=kwargs["max_steps"],
            max_rounds=kwargs["max_rounds"], max_linear_m=kwargs["max_linear_m"],
            max_angular_deg=kwargs["max_angular_deg"],
            stop_on_contact_complete=kwargs["stop_on_contact_complete"],
            model=kwargs.get("model"))
        state = self.state()
        out.update(local=True, reserve_steps=kwargs["reserve_steps"], cameras=list(views),
                   stalled=any((r.get("feedback") or {}).get("stalled") for r in out["rounds"]))
        if arm != "both":
            out.update(final_xyz=list(state.arm(arm).tcp_pos),
                       holding=bool(last.get("holding")) if last else False,
                       opening=state.arm(arm).gripper)
        return out

    def _align_result(self, p: dict[str, Any]) -> VisualAlign:
        return VisualAlign(
            goal=str(p.get("goal", "")),
            arm=str(p.get("arm", "")),
            status=str(p.get("status") or "rejected"),
            reached=bool(p.get("reached")),
            done=bool(p.get("done")),
            converged=bool(p.get("converged")),
            contact_complete=bool(p.get("contact_complete")),
            stalled=bool(p.get("stalled")),
            stop_reason=p.get("stop_reason"),
            rounds_used=int(p.get("rounds_used", 0)),
            steps_used=int(p.get("steps_used", 0)),
            step_allowance=int(p.get("step_allowance", 0)),
            final_xyz=_tuple3(p.get("final_xyz")),
            holding=bool(p.get("holding")),
            policy=str(p["policy"]) if p.get("policy") else None,
            rounds=list(p.get("rounds") or []),
            last_feedback=p.get("last_feedback"),
            policy_error=str(p["policy_error"]) if p.get("policy_error") else None,
            truncated=self._latest_state().truncated,
        )

    def _state_from_envelope(self, envelope: dict[str, Any]) -> State:
        summary = envelope.get("state") or {}
        raw = summary.get("state") or {}
        obs = envelope.get("observation") or {}
        obs_id = obs.get("observation_id") if isinstance(obs, Mapping) else None
        return State(
            step=int(envelope.get("step", -1)),
            task=str(envelope.get("task_language") or summary.get("instruction") or ""),
            left=_arm_state(raw, "left"),
            right=_arm_state(raw, "right"),
            truncated=bool(envelope.get("truncated")),
            observation_id=str(obs_id) if obs_id else None,
        )

    def _absorb(self, envelope: dict[str, Any] | None) -> None:
        """Latch ``truncated`` only.

        RPent records ``terminated=False`` on purpose (official success is read
        by its runner after the planner); nothing an envelope says may end
        this episode as a success either.
        """
        if envelope is None:
            return
        state = self._state_from_envelope(envelope)
        self._last_state = state
        if state.truncated:
            self._truncated = True

    def _summary_dict(self) -> dict[str, Any]:
        """Compact state for the per-turn tool feedback (host-facing)."""
        state = self.state()
        out: dict[str, Any] = {"step": state.step}
        for name in self.ARMS:
            arm = state.arm(name)
            out[f"{name}_tcp"] = [round(v, 4) for v in arm.tcp_pos]
            out[f"{name}_pitch_yaw_roll"] = [
                round(arm.pitch, 1),
                round(arm.yaw, 1),
                round(arm.roll, 1),
            ]
            out[f"{name}_gripper"] = round(arm.gripper, 3)
        out["truncated"] = state.truncated
        return out


ADAPTER = RobotAdapter(
    name="robodojo",
    robot_cls=RobodojoRobot,
    host=f"{__package__ or 'codeaspolicy'}.hosts.rpent_robodojo",
    knowledge="robodojo",
    blurb="a dual-arm ARX-X5 robot in the RoboDojo benchmark",
    guides_subdir="",
    guide_names=(),
    show_examples=(
        "`robo.show('cam_head')`, `robo.show('cam_left_wrist')` or `robo.show('cam_right_wrist')`"
    ),
    services="a frozen Pi0.5 VLA and a SAM3 segmentation service",
    services_novla="a SAM3 segmentation service",
    services_nosam="",
)


__all__ = [
    "ADAPTER",
    "ArmState",
    "Blocked",
    "CameraRay",
    "DeltaGrasp",
    "Dropped",
    "DualIKSolution",
    "FeatureAlignment",
    "Gripper",
    "HOME_MAX_ACTIONS",
    "HOME_TOL_RAD",
    "Home",
    "IKSolution",
    "MOVE_TOL_DEG",
    "MOVE_TOL_M",
    "Move",
    "NotExecuted",
    "Nudge",
    "ObjectPose",
    "Pick",
    "PixelPoint",
    "PlaneCloud",
    "PlanePoint",
    "RobodojoRobot",
    "STATEFUL_TOOLS",
    "Segment",
    "ShapeMatch",
    "ElevationMap",
    "CavityMatch",
    "CavityFit",
    "State",
    "TCP_OFFSET",
    "TriangulatedPoint",
    "VLA_CHUNK_ACTIONS",
    "ViewSolution",
    "VisualAlign",
    "Wait",
    "WorldPoint",
    "WorldSpot",
    "gripper_angles",
]
