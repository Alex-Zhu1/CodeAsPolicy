# Copyright 2026 CodeAsPolicy Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RoboDojo tools of this library's own, registered on RPent's toolkit at boot.

RPent's RoboDojo toolset moves an arm only by position (``move_to``) and grips one native
action at a time (``set_gripper``); its perception returns one mask centroid and one surface
point.  The tools here are what a program needs on top of that, computed in the host from the
same observations and commanded through the same action path:

``move_pose``    the grasp point to a position AND an orientation, along a straight line,
                 with the host's own IK (:mod:`.robodojo_kinematics`);
``grip``         a full gripper stroke, repeated until the fingers stop, with what they hold;
``locate``       an object's 3D extent, heading and top from its mask and the depth image;
``home``         the joints the episode started with (:func:`home`, kept from before).

``register`` also adds the staged grasp tools and the guarded ``nudge`` /
``align_feature`` / ``visual_align_and_insert`` tools of :mod:`.robodojo_visual_delta`.

Every tool is registered as a stateful (not read-only) tool, so RPent's toolkit records a step
after it like after its own motions.  Each native action is one ``env.step`` and counts against
the episode's budget; a tool stops at the step limit.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from functools import partial
from typing import Any

import numpy as np

from ..motion import MOTION_SCHEMA
from ..robodojo import HOME_MAX_ACTIONS, HOME_TOL_RAD
from . import robodojo_kinematics as kin
from . import robodojo_sight as sight
from . import robodojo_trajectory as trajectory_tools
from .robodojo_feedback import MAX_CORRECTIONS, ProgressTracker, TrackingLimits

ARMS = kin.ARMS
#: Extra native actions at the end of a motion while the joints settle on the target.
SETTLE_ACTIONS = MAX_CORRECTIONS
#: The motion has arrived when the grasp point is this close (metres) and turned this little.
ARRIVE_M = 0.01
ARRIVE_DEG = 5.0
#: A gripper stroke stops when the opening changes less than this in one action.
GRIP_STILL = 0.004
GRIP_MAX_ACTIONS = 10
#: Largest joint change commanded in one action of a joint-space swing (radians).
JOINT_STEP_RAD = 0.15
#: A pose the IK misses by no more than this is taken (the closest one), with a note: in the
#: first sweep 11 of 17 refused targets were within 2 cm and 7 degrees of a reachable pose.
NEAR_M = 0.02
NEAR_DEG = 8.0
#: ``home`` first lifts a grasp point lower than this straight up (by up to HOME_LIFT_M) so the
#: swing back does not sweep across the table: one swing knocked a placed board off.
HOME_LIFT_BELOW = 1.0
HOME_LIFT_M = 0.06
RELEASE_WITHDRAW_M = 0.06
RELEASE_NEAR_M = 0.12
#: ``locate`` measures a footprint on a grid this fine (metres), one point per occupied cell:
#: an oblique camera sees an object's sides edge-on, and counted pixel by pixel they outweigh
#: its top (a cube's sides pulled its long axis onto the diagonal).
FOOTPRINT_CELL_M = 0.002
#: A footprint spread at least this many times further along its principal axis than across it
#: (variances) is measured along its principal axes; one nearer to a square or a circle has no
#: axis of its own and takes the sides of the smallest rectangle around it.
LONG_FOOTPRINT = 1.4
#: The extents of a footprint leave this percentage of its cells outside at either end: a few
#: stray cells at the mask's edge do not stretch it, and a thin end (a brush's head) stays in.
FOOTPRINT_TRIM = 0.5
#: The lowest points of a mask are as often what the object stands on as the object (a pad
#: under a cube, 5 mm high, added 1.5 cm to its footprint): for an object taller than
#: FOOT_MIN_HEIGHT_M the footprint is taken from the points more than FOOT_M above its lowest.
FOOT_M = 0.003
FOOT_MIN_HEIGHT_M = 0.012
#: ``locate`` completes a round object's hidden far side: a slice this thick (metres) whose
#: points lie on an arc of a circle of a graspable size, within this fraction of the radius
#: (the two sides of a box corner miss their best circle by a tenth of it) and over at least
#: this much of the circle, counts as round.
SLICE_M = 0.01
ROUND_MIN_RADIUS_M = 0.008
ROUND_MAX_RADIUS_M = 0.12
ROUND_FIT = 0.04
ROUND_MIN_ARC_DEG = 100.0
#: ... and, of three or more such slices, one whose centre is further than this (metres) from
#: the median of their centres is dropped: a sparse slice of a doll once fitted a circle twice
#: too large.  More than half of them have to be that close, or none is used.
ROUND_AXIS_M = 0.006
#: The gripper beyond the arm's links, in the end-effector link's frame (x the pointing
#: direction, y the closing axis; metres), as the head camera saw it at five openings: the rail
#: the fingers run on, 9 cm to either side at 7.5 cm out, and the two fingers from 9 cm out to
#: the tips, 1.3 cm off the axis closed and 5.8 cm open.  ``locate`` drops mask pixels on them.
RAIL_AT_M = 0.075
RAIL_HALF_M = 0.09
RAIL_RADIUS_M = 0.04
FINGER_FROM_M = 0.09
FINGER_CLOSED_M = 0.013
FINGER_TRAVEL_M = 0.045
FINGER_RADIUS_M = 0.035
#: Without a depth image an object is looked for in the other cameras at pixels at least this
#: far apart (pixels), and a pixel asked about lies on a measured object when one of that
#: object's measured pixels is this near.  A mask over more than PROBE_TABLE_SHARE of the image
#: is the table.
SEED_APART_PX = 6
#: Without depth, a mask is the robot's own arm when the segmenter was this unsure of it and
#: this share of it lies on the robot's outline in the picture (a block under an open gripper
#: lies on that outline too, but is found with a high score).
ROBOT_MASK_SCORE = 0.5
ROBOT_MASK_SHARE = 0.5
#: ... and a measured centre this far outside the table top is not an object on the table.
OFF_TABLE_M = 0.02
#: The robot is in front of part of an object when this share of the rim just outside its mask
#: (RIM_PX wide) lies on the robot's outline.
HIDDEN_RIM_SHARE = 0.15
RIM_PX = 3
#: Two cameras whose masks fit the measured solid less well than this (F1) agree only roughly:
#: over 260 objects the height was then off by 7 mm at the median and 35 mm at the worst tenth,
#: against 3 and 15 above it.
ROUGH_MATCH = 0.9
PROBE_REACH_PX = 2.5
PROBE_TABLE_SHARE = 0.25
#: ``move_pose`` may take the half-turned pose (fingers swapped) only with a gripper this open.
OPEN_FOR_HALF_TURN = 0.9
#: A gripper closed on nothing reads an opening of 0.0 (448 closes in the sweeps read under
#: 0.0025 and six more under 0.01); above HOLD_MIN_OPENING (~3.4 mm jaw gap), finger separation
#: alone indicates an obstruction, whereas thin <3.5 mm parts (key shafts, coins, cards) also
#: settle in 0.00..0.01 and require post-probe visual confirmation rather than opening gating.
HOLD_MIN_OPENING = 0.01
#: Collapse floor for thin held parts (0.015 <= initial_open < 0.03, e.g. key bow at ~0.021):
#: requiring opening <= 0.005 for 2 steps catches unambiguous drops (0.021 -> 0.000) without
#: false-triggering on minor jaw compliance.
HOLD_THIN_DROP_FLOOR = 0.005
#: Minimum initial opening (~3.9 mm jaw gap) from which a collapse during
#: ``retain`` / ``probe`` / ``handoff`` / transport unambiguously indicates that the held object slipped.
HOLD_COLLAPSE_FROM_OPENING = 0.015
#: Gentle carry / rotation profile: keeps low-impact acceleration (3.0) and jerk (40.0)
#: unchanged while allowing 1.2 rad/s steady cruise so large rotations don't exhaust step budgets.
GENTLE_MOTION: dict[str, float] = {"velocity": 1.2, "acceleration": 3.0, "jerk": 40.0}
#: Joint-knot simplification tolerance (rad) for C2 line trajectories: merges redundant 2 cm
#: collinear IK knots that otherwise trigger artificial jerk spikes, while every 4 ms substep
#: remains strictly validated against the 3 mm Cartesian line and 1 deg orientation tolerances
#: (with automatic 1e-10 refit if any substep ever leaves tolerance).
LINE_SIMPLIFY_TOL_RAD = 0.01
#: The width of what is held at a measured opening, metres: GRIP_ZERO_M + GRIP_SPAN_M x
#: opening.  Fitted in the simulator to cubes of 3.0 and 3.5 cm held across two faces
#: (openings 0.254 and 0.300) and across the diagonal (0.368 and 0.433) and to an 8 cm bottle
#: (0.711): all five within 0.5 mm.  The fingers' travel in the URDF, 0.088 m, is not the
#: span: with it a 3.5 cm cube read 2.6 cm.
GRIP_ZERO_M = 0.0023
GRIP_SPAN_M = 0.1091


# ---------------------------------------------------------------------------
# observation and action plumbing
# ---------------------------------------------------------------------------


def _obs(primitives: Any) -> dict[str, Any]:
    obs = primitives.env.get_obs()
    primitives._last_obs = obs
    return obs


def _joints(state: dict[str, Any], arm: str) -> list[float]:
    return [float(v) for v in state[f"{arm}_arm_joint_state"]]


def _opening(state: dict[str, Any], arm: str) -> float:
    value = state.get(f"{arm}_ee_joint_state")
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
        return 0.0


def _command(gripper: Any) -> float | None:
    """1 (close) -> 0.0, -1 (open) -> 1.0, 0 / None (keep) -> None."""

    if gripper is None:
        return None
    g = float(gripper)
    if g > 0:
        return 0.0
    if g < 0:
        return 1.0
    return None


def _drop_floor(initial_opening: float | None) -> float | None:
    """Return opening threshold indicating slip from ``initial_opening``, or ``None`` if too thin/empty."""
    if (
        initial_opening is None
        or not math.isfinite(initial_opening)
        or not (HOLD_COLLAPSE_FROM_OPENING <= initial_opening < 0.85)
    ):
        return None
    return HOLD_THIN_DROP_FLOOR if initial_opening < 0.03 else HOLD_MIN_OPENING


def retained_closure(
    command: float,
    opening: float,
    initial_opening: float | None = None,
) -> bool:
    """Return whether a commanded-closed gripper satisfies ``retain`` without thin-part false negatives.

    Parts thinner than ~3.5 mm (e.g. key shafts, coins, cards) settle at
    ``0.0 <= opening <= HOLD_MIN_OPENING`` just like an empty close, so joint
    opening alone cannot reject them; possession is verified visually after
    ``probe``. A collapse from an initial hold at or above
    ``HOLD_COLLAPSE_FROM_OPENING`` down to ``<= _drop_floor(initial_opening)``
    still triggers immediate slip loss.
    """
    if not (math.isfinite(command) and math.isfinite(opening)):
        return False
    if not (command <= 0.05 and 0.0 <= opening < 0.95):
        return False
    floor = _drop_floor(initial_opening)
    if floor is not None and opening <= floor:
        return False
    return True


def _act(
    primitives: Any,
    state: dict[str, Any],
    joints: dict[str, Sequence[float]],
    grips: dict[str, float | None],
    trajectory: dict | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """One native action: the arms named in ``joints`` to those angles, the others held."""

    action: dict[str, Any] = {}
    for arm in ARMS:
        q = joints.get(arm)
        action[f"{arm}_arm_joint_state"] = [
            float(v) for v in (q if q is not None else _joints(state, arm))
        ]
        g = grips.get(arm)
        if g is None:
            g = _keep(primitives, state, arm)
        action[f"{arm}_ee_joint_state"] = [float(g)]
    if trajectory is not None:
        clock = trajectory_tools.backend(primitives)
        if (clock is None or trajectory.get("schema") != clock["schema"]
                or trajectory.get("physics_dt_s") != clock["physics_dt_s"]
                or len(trajectory.get("positions", [])) != clock["substeps"]):
            raise ValueError("trajectory backend/clock changed before dispatch")
        action[trajectory_tools.TRAJECTORY_KEY] = trajectory
    for arm in ARMS:
        command = action[f"{arm}_ee_joint_state"][0]
        last = (getattr(primitives, "_grip_commands", None) or {}).get(arm)
        # Keep the release frame, not a boolean "retreated" flag: a partial
        # retreat/resume must compute only the distance still missing.
        releases = getattr(primitives, "_release_poses", None)
        if releases is None:
            releases = {}
            try:
                primitives._release_poses = releases
            except AttributeError:
                pass
        staging = getattr(primitives, "_home_after_release", None)
        if staging is None:
            staging = set()
            try:
                primitives._home_after_release = staging
            except AttributeError:
                pass
        if command <= .05:
            releases.pop(arm, None)
            staging.discard(arm)
        elif last is not None and last <= .05 and _opening(state, arm) > HOLD_MIN_OPENING:
            releases[arm] = _pose_of(arm, _joints(state, arm))
            # Finger withdrawal alone does not clear the arm's return sweep.
            # Retain this until homed or grasping again, even after the release
            # plane no longer needs an additional retreat.
            staging.add(arm)
        _remember(primitives, arm, command)
    primitives._motion_revision = getattr(primitives, "_motion_revision", 0) + 1
    _obs_step, _reward, _done, info = primitives.env.step(action)
    obs = _obs(primitives)
    observer = getattr(primitives, '_visual_observer', None)
    if observer is not None:
        observer(obs)  # Read-only; the native host isolates perception failures.
    for arm, release in list((getattr(primitives, "_release_poses", None) or {}).items()):
        offset = _pose_of(arm, _joints(obs["state"], arm))[:3, 3] - release[:3, 3]
        lifted_clear = (
            float(release[2, 0]) <= 0.25 and float(offset[2]) >= RELEASE_WITHDRAW_M - .001
        )
        if (np.linalg.norm(offset) >= RELEASE_NEAR_M
                or float(np.dot(offset, -release[:3, 0])) >= RELEASE_WITHDRAW_M - .001
                or lifted_clear):
            primitives._release_poses.pop(arm, None)
    return obs["state"], (info.get("status") or {}) if isinstance(info, dict) else {}


def _remember(primitives: Any, arm: str, command: float) -> None:
    commands = getattr(primitives, "_grip_commands", None)
    if commands is None:
        commands = {}
        try:
            primitives._grip_commands = commands
        except AttributeError:  # an object that takes no attributes: KEEP measures, as before
            return
    if commands.get(arm) != float(command):
        epochs = getattr(primitives, "_grip_command_epochs", None)
        if epochs is None:
            epochs = {}
            try:
                primitives._grip_command_epochs = epochs
            except AttributeError:  # legacy slots adapter: history stays unavailable
                commands[arm] = float(command)
                return
        epochs[arm] = epochs.get(arm, 0) + 1
    commands[arm] = float(command)


def _keep(primitives: Any, state: dict[str, Any], arm: str) -> float:
    """The opening to command for a gripper that keeps what it has.

    The last command again, not the measured opening: commanding the opening a held object
    leaves takes the squeeze off (a held object was lost after the OTHER arm's motions 9.6 % of
    the time, after its own 6.1 %).  Unless the gripper is no longer where that command put it
    (e.g. an external VLA opened a closed gripper fully in between -> follow it).  When the
    last command was an open (``last > 0.05``), keep ``last`` even if ``measured < last``
    (e.g. fingers partially blocked by a slot wall while opening) so a subsequent ``KEEP``
    motion never commands ``0.0`` (close) onto a released object.
    """

    measured = _opening(state, arm)
    last = (getattr(primitives, "_grip_commands", None) or {}).get(arm)
    if last is None:
        return measured
    if last <= 0.05:  # last told to close
        return 0.0 if measured < 0.95 else measured
    if measured > last + 0.08:
        return measured
    return last


def _spent(status: dict[str, Any]) -> bool:
    if status.get("over"):
        return True
    try:
        return int(status.get("step", 0)) >= int(status.get("step_limit", 1 << 30))
    except (TypeError, ValueError):
        return False


def _episode_stop_reason(status: dict[str, Any]) -> str | None:
    if not _spent(status):
        return None
    limit = status.get("native_step_limit", status.get("step_limit"))
    if status.get("over") and (limit is None or int(status.get("step", 0)) < int(limit)):
        return "episode_ended"
    return "episode_native_step_budget"


def _tcp(arm: str, q: Sequence[float]) -> list[float]:
    return [round(float(v), 4) for v in kin.tcp(kin.fk(arm, q))]


def _pose_summary(arm: str, q: Sequence[float]) -> dict[str, Any]:
    pose = kin.fk(arm, q)
    pitch, yaw, roll = kin.angles(pose[:3, :3])
    return {
        "xyz": [round(float(v), 4) for v in kin.tcp(pose)],
        "pitch": round(pitch, 1),
        "yaw": round(yaw, 1),
        "roll": round(roll, 1),
    }


# ---------------------------------------------------------------------------
# motion
# ---------------------------------------------------------------------------


def _target(arm: str, q: Sequence[float], xyz, pitch, yaw, roll) -> tuple[np.ndarray, tuple]:
    cur = kin.angles(kin.fk(arm, q)[:3, :3])
    want = tuple(
        float(v) if v is not None else c for v, c in zip((pitch, yaw, roll), cur, strict=True)
    )
    t = np.eye(4)
    t[:3, :3] = kin.orientation(*want)
    t[:3, 3] = [float(v) for v in xyz]
    return t, want


def _joint_path_clear(arm: str, q0: Sequence[float], q1: Sequence[float]) -> bool:
    a, b = np.asarray(q0, float), np.asarray(q1, float)
    return all(
        not kin.clearance_violations(arm, a + (b - a) * t) for t in np.linspace(0, 1, 11)[1:]
    )


def _joint_swing_stays_high(arm: str, q0: Sequence[float], q1: Sequence[float], min_z: float) -> bool:
    """True when a joint-space swing keeps the TCP at or above ``min_z`` throughout."""
    a, b = np.asarray(q0, float), np.asarray(q1, float)
    return all(
        float(kin.tcp(kin.fk(arm, a + (b - a) * t))[2]) >= min_z
        for t in np.linspace(0.0, 1.0, 11)[1:-1]
    )


def _pose_of(arm: str, q: Sequence[float]) -> np.ndarray:
    """The grasp-point pose (rotation of link6, position of the grasp point) of joints ``q``."""

    t = kin.fk(arm, q)
    out = np.eye(4)
    out[:3, :3] = t[:3, :3]
    out[:3, 3] = kin.tcp(t)
    return out


def _plan(
    arm: str, q: Sequence[float], target: np.ndarray, path: str, start_joints
) -> tuple[list, str | None, str | None, str | None]:
    """(joint waypoints, the path taken, why nothing can be done, a note) for one target pose.

    The pose itself is solved first, so a refusal says whether the TARGET is out of reach or
    only the straight line to it.  A target missed by at most NEAR_M / NEAR_DEG is replaced by
    the closest reachable pose, and the note says so.
    """

    res = kin.best_solution(arm, target, q, extra_seeds=[start_joints[arm]])
    near = res.pos_err_m <= NEAR_M and res.rot_err_deg <= NEAR_DEG
    if not res.ok and not near:
        return [], None, _unreachable(res), None
    if res.collides:
        return [], None, "every solution puts part of the arm into the table", None
    note = None
    goal = target
    if not res.ok:
        goal = _pose_of(arm, res.q)
        note = (
            f"the exact pose is out of reach; selected the closest one, {res.pos_err_m:.3f} m "
            f"and {res.rot_err_deg:.0f} deg from it"
        )
    if path in ("line", "auto"):
        ways, why = kin.line_path(arm, q, goal)
        if why is None:
            return _followable(q, ways), "line", None, note
        if path == "line":
            return [], "line", why + " (the target itself is reachable: path='auto' swings)", None
    if not _joint_path_clear(arm, q, res.q):
        return [], "joint", "the joint-space swing to this pose passes through the table", None
    return _followable(q, [res.q]), "joint", None, note


def _unreachable(res: kin.IKResult) -> str:
    return (
        f"out of reach: the closest pose the arm can take is {res.pos_err_m:.3f} m and "
        f"{res.rot_err_deg:.0f} deg away"
    )


def _alternatives(
    arm: str, q: Sequence[float], xyz: Sequence[float], want: tuple, start_joints
) -> list[str]:
    """Nearby poses that ARE reachable: a less steep pitch here, or this pose higher / lower."""

    def ok(p: tuple[float, float, float], angles: tuple[float, float, float]) -> bool:
        t = np.eye(4)
        t[:3, :3] = kin.orientation(*angles)
        t[:3, 3] = p
        res = kin.best_solution(arm, t, q, extra_seeds=[start_joints[arm]])
        return res.ok and not res.collides

    out = []
    pitch, yaw, roll = want
    for p in (60.0, 45.0, 30.0, 0.0):
        if p < pitch - 5.0 and ok(tuple(xyz), (p, yaw, roll)):
            out.append(f"pitch={p:.0f} at this position")
            break
    for dz in (-0.03, -0.06, -0.10, 0.03, 0.06):
        z = xyz[2] + dz
        if z > kin.TABLE_Z + 0.015 and ok((xyz[0], xyz[1], z), want):
            out.append(f"z={z:.3f} with this orientation")
            break
    return out


def _followable(q: Sequence[float], ways: Sequence[Sequence[float]]) -> list[list[float]]:
    """Waypoints split into steps the simulator can follow in one action each.

    Nominal joint changes stay within JOINT_STEP_RAD. This bounds target spacing,
    not measured speed or acceleration; tracking lag alone does not identify contact.
    """

    out: list[list[float]] = []
    a = np.asarray(q, float)
    for way in ways:
        b = np.asarray(way, float)
        n = max(1, math.ceil(float(np.max(np.abs(b - a))) / JOINT_STEP_RAD))
        out.extend(list(a + (b - a) * (i / n)) for i in range(1, n + 1))
        a = b
    return out


def move_pose(
    primitives: Any,
    start_joints: dict[str, list[float]],
    xyz: Sequence[float],
    arm: str = "right",
    gripper: float = 0,
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    path: str = "auto",
    motion: dict | None = None,
    *,
    opening: float | None = None,
    contact: bool = False,
    gentle: bool = False,
    empty_transit: bool = False,
    close_delta: bool = False,
    preview: bool = False,
) -> dict[str, Any]:
    """Move one arm's grasp point to ``xyz`` and an orientation: the tool behind ``move_to`` / ``goto``.

    ``pitch`` / ``yaw`` / ``roll`` in degrees (:mod:`.robodojo_kinematics`); an angle left None
    keeps its current value in the target. With an explicit
    orientation and an empty open gripper, the equivalent pose turned half a turn about the
    pointing axis is also considered. ``path``: ``"line"`` moves the
    grasp point along a straight line (nominal waypoints at most 2 cm / 8 degrees apart, solved
    from the last), ``"joint"`` swings the joints to the solution, ``"auto"`` takes the line and
    falls back to the swing when the line cannot be followed.  Nothing moves when the target is
    out of reach or the motion would take the arm into the table: the result says why.
    """

    if arm not in ARMS:
        return {"error": "arm must be 'left' or 'right'"}
    if path not in ("auto", "line", "joint"):
        return {"error": "path must be 'auto', 'line' or 'joint'"}
    try:
        xyz = [float(v) for v in xyz]
    except (TypeError, ValueError):
        return {"error": "xyz must be three numbers"}
    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
        return {"error": "xyz must be three finite numbers"}
    grip = _command(gripper)
    if opening is not None:
        if isinstance(opening, bool):
            return {"error": "opening must be a number between 0 and 1"}
        try:
            op_val = float(opening)
        except (TypeError, ValueError):
            return {"error": "opening must be a number between 0 and 1"}
        if not (math.isfinite(op_val) and 0.0 <= op_val <= 1.0):
            return {"error": "opening must be between 0 and 1"}
        grip = op_val
    state = _obs(primitives)["state"]
    q = _joints(state, arm)
    start = _tcp(arm, q)
    initial_open = _opening(state, arm)
    last_cmd = (getattr(primitives, "_grip_commands", None) or {}).get(arm)
    squeezing = (grip is not None and grip <= 0.05) or (
        grip is None and last_cmd is not None and last_cmd <= 0.05
    )
    # Accelerate ONLY verified empty-hand free-space moves (wide-open jaws, not squeezing,
    # not gentle, not contact). Held, thin-part, gentle, and contact moves keep the exact
    # conservative profiles unchanged so grasp/carry stability is unaffected.
    verified_empty = bool(
        empty_transit
        and motion is None
        and not gentle
        and not contact
        and not squeezing
        and initial_open >= 0.40
    )
    target, want = _target(arm, q, xyz, pitch, yaw, roll)
    flipped, _ = _target(arm, q, xyz, want[0], want[1], want[2] + 180.0)
    dist_m = float(np.linalg.norm(np.asarray(xyz) - np.asarray(start)))
    rot_deg = float(kin.rotation_error(kin.fk(arm, q)[:3, :3], target[:3, :3]))
    # Option A: sink compact close-range delta stepping (3-5 mm native waypoints + stall
    # stop + tabletop pad touch) right into short `goto(..., contact=True)` calls.
    want_compact_delta = bool(
        close_delta
        and contact
        and motion is None
        and path != "joint"
        and dist_m <= 0.065 + 1e-9
        and rot_deg <= 25.0 + 1e-9
    )
    allow_table_touch = bool(
        want_compact_delta
        and float(xyz[2]) <= kin.TABLE_Z + 0.025
        and float(xyz[2]) <= float(start[2]) + 0.002
    )
    if gentle and motion is None and not want_compact_delta:
        motion = dict(GENTLE_MOTION)
    elif verified_empty:
        motion = {"velocity": 3.0, "acceleration": 18.0, "jerk": 180.0, "phase": "transit"}
    elif (
        close_delta
        and contact
        and not want_compact_delta
        and motion is None
        and not gentle
        and not squeezing
        and (initial_open >= 0.30 or (grip is not None and grip >= 0.30))
    ):
        # Longer empty-hand contact approach: cruise fast in free air, slow to approach
        # in the final 4 cm before contact.
        motion = {
            "window": {
                "far": {"velocity": 3.0, "acceleration": 18.0, "jerk": 180.0, "phase": "transit"},
                "near": {"velocity": 1.0, "acceleration": 6.0, "jerk": 90.0, "phase": "approach"},
                "distance_m": 0.04,
                "at": "end",
            }
        }
    # The fingers are interchangeable only while they hold nothing: with an object in the hand
    # the half-turned pose turns the object (172 of 3373 moves made holding something arrived
    # turned 180 degrees: pours tipped the wrong way, a laptop stood up upside down).
    empty = initial_open >= OPEN_FOR_HALF_TURN and grip != 0.0
    # A position-only target keeps the current orientation, including after release.
    may_flip = empty and any(angle is not None for angle in (pitch, yaw, roll))
    # For long empty transit above tabletop (>= 4 cm above table, >= 12 cm travel),
    # prefer a single-segment joint swing when it stays within 5 mm of the lower endpoint,
    # avoiding 15+ Cartesian IK knots that choke the C2 jerk limit on free-space moves.
    high_empty_swing = bool(
        verified_empty
        and path == "auto"
        and start[2] >= 0.805
        and xyz[2] >= 0.805
        and dist_m >= 0.12
    )
    compact_delta_used = False
    options = []
    first_why: str | None = None
    for t in (target, flipped) if may_flip else (target,):
        ways, taken, why, note = None, None, None, None
        used_delta = False
        if want_compact_delta:
            delta_step_m = 0.003 if (allow_table_touch or gentle) else 0.005
            delta_step_deg = 2.4 if delta_step_m <= 0.003 else 4.0
            d_ways, d_why = kin.line_path(
                arm, q, t, step_m=delta_step_m, step_deg=delta_step_deg,
                allow_table_touch=allow_table_touch,
            )
            if d_why is None and d_ways:
                ways, taken, why, note = _followable(q, d_ways), "line", None, None
                used_delta = True
            elif allow_table_touch and d_why is not None:
                first_why = d_why
        if ways is None and high_empty_swing:
            j_ways, j_taken, j_why, j_note = _plan(arm, q, t, "joint", start_joints)
            if j_why is None and _joint_swing_stays_high(
                arm, q, j_ways[-1], min(start[2], xyz[2]) - 0.005
            ):
                ways, taken, why, note = j_ways, j_taken, j_why, j_note
        if ways is None:
            ways, taken, why, note = _plan(arm, q, t, path, start_joints)
        if why is None:
            travel = float(np.sum(np.abs(np.asarray(ways[-1]) - np.asarray(q))))
            # an exact solution beats a near miss
            options.append((note is not None, travel, ways, taken, t, note, used_delta))
        elif first_why is None or first_why.startswith("out of reach"):
            first_why = why
    result: dict[str, Any] = {
        "arm": arm,
        "target_xyz": [round(v, 4) for v in xyz],
        "target_angles": {
            "pitch": round(want[0], 1),
            "yaw": round(want[1], 1),
            "roll": round(want[2], 1),
        },
        "start_xyz": start,
        "steps_used": 0,
        "path": None,
        "planned_path": None,
        "status": "rejected",
        "recoverable": True,
    }
    if not options:
        if first_why and first_why.startswith("out of reach"):
            alts = _alternatives(arm, q, xyz, want, start_joints)
            first_why += (
                "; reachable instead: " + ", or ".join(alts)
                if alts
                else "; nothing close is reachable either: use the other arm or move the object"
            )
        now = _pose_summary(arm, q)
        result.update(
            final_xyz=now["xyz"],
            final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
            dist_to_target_m=round(float(np.linalg.norm(np.asarray(now["xyz"]) - xyz)), 4),
            orientation_error_deg=round(
                kin.rotation_error(kin.fk(arm, q)[:3, :3], target[:3, :3]), 1
            ),
            reached=False,
            ik_error=first_why,
            stop_reason="ik_path_rejected",
        )
        return result
    _near, _travel, ways, taken, goal, note, compact_delta_used = min(
        options, key=lambda o: (o[0], o[1])
    )
    result["planned_path"] = taken
    if goal is flipped:
        half = (
            "selected the pose turned half a turn about the pointing direction (the empty "
            "fingers are interchangeable): yaw / roll read 180 off"
        )
        note = f"{note}; {half}" if note else half
    timed = None
    native = (motion == {"mode": "native"}) or compact_delta_used
    clock = None if native else trajectory_tools.backend(primitives)
    if not native and (clock is not None or motion is not None):
        try:
            if clock is None:
                raise ValueError("backend has no timed joint trajectory support")
            status = primitives.env.get_status()
            remaining = min(10000, status.get("step_limit", 10000) - status.get("step", 0))
            initial = {a: _joints(state, a) for a in ARMS}

            def _parameterize_ways(cur_ways, cur_taken):
                line_end = _pose_of(arm, cur_ways[-1])

                def check(joints):
                    primitives._check_cancelled()
                    trajectory_tools.check_joints(joints, start=initial)
                    if cur_taken == "line":
                        # Smoothing may blend joints, but cannot silently turn a requested
                        # Cartesian line into an unchecked curve.
                        pose = _pose_of(arm, joints[arm])
                        begin = _pose_of(arm, initial[arm])
                        vector = line_end[:3, 3] - begin[:3, 3]
                        fraction = np.clip(np.dot(pose[:3, 3] - begin[:3, 3], vector)
                                           / max(np.dot(vector, vector), 1e-12), 0, 1)
                        if np.linalg.norm(pose[:3, 3] - begin[:3, 3] - fraction * vector) > 0.003:
                            raise ValueError("smoothed trajectory leaves Cartesian line tolerance")

                return trajectory_tools.parameterize(
                    initial, [{**initial, arm: way} for way in cur_ways], clock, motion,
                    max_actions=remaining, check=check,
                    line_tolerance_m=0.003 if cur_taken == "line" else None,
                    _simplify_tolerance=LINE_SIMPLIFY_TOL_RAD if cur_taken == "line" else 1e-4,
                )

            try:
                timed, result["trajectory"] = _parameterize_ways(ways, taken)
            except ValueError as line_exc:
                if (
                    path == "auto"
                    and taken == "line"
                    and "Cartesian line tolerance" in str(line_exc)
                ):
                    j_ways, j_taken, j_why, j_note = _plan(arm, q, goal, "joint", start_joints)
                    if j_why is None:
                        ways, taken = j_ways, j_taken
                        result["planned_path"] = taken
                        if j_note:
                            note = f"{note}; {j_note}" if note else j_note
                        timed, result["trajectory"] = _parameterize_ways(ways, taken)
                    else:
                        raise
                else:
                    raise
        except ValueError as exc:
            if isinstance(exc, trajectory_tools.TrajectoryBudgetError):
                result["trajectory"] = exc.trajectory
            now = _pose_summary(arm, q)
            reason = ("unsupported_timed_trajectory" if clock is None else
                      "timed_path_exceeds_native_step_budget" if str(exc) ==
                      "timed_path_exceeds_native_step_budget" else "trajectory_validation_failed")
            result.update(final_xyz=now["xyz"],
                          final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
                          reached=False, ik_error=None, stop_reason=reason, note=str(exc),
                          dist_to_target_m=float(np.linalg.norm(np.asarray(start) - xyz)),
                          orientation_error_deg=kin.rotation_error(
                              kin.fk(arm, q)[:3, :3], goal[:3, :3]))
            return result
    if native:
        getter = getattr(primitives.env, "get_status", None)
        status = getter() if callable(getter) else {}
        remaining = status.get("step_limit", 10000) - status.get("step", 0)
        result["execution_mode"] = "native"
        if len(ways) > remaining:
            result.update(reached=False, accepted=False, planned_steps=len(ways),
                          stop_reason="planned_path_exceeds_native_step_budget")
            return result
    if preview:
        status = primitives.env.get_status()
        result.update(status="planned", accepted=True, reached=False, preview=True,
                      planned_steps=result.get("trajectory", {}).get("planned_steps", len(ways)),
                      remaining_episode_steps=(status.get("step_limit", 10000)
                                               - status.get("step", 0)),
                      settle_reserve_steps=SETTLE_ACTIONS,
                      replan_before_dispatch=True)
        return result
    if note:
        result["note"] = note
    steps = settle_steps = 0
    status_getter = getattr(primitives.env, "get_status", None)
    status = status_getter() if callable(status_getter) else {}
    tracking_failed = False
    dropped = False
    contact_stalled = False
    contact_stall_streak = 0
    drop_floor = None if (contact or not squeezing) else _drop_floor(initial_open)
    descent = float(xyz[2]) < float(start[2]) - 0.01
    drop_streak = 0
    tracker = ProgressTracker()
    planned_endpoint = _pose_of(arm, ways[-1])
    commands = timed if timed is not None else [dict(joints={arm: way}) for way in ways]
    for index, command in enumerate(commands):
        endpoint = index == len(commands) - 1
        limits = TrackingLimits(ARRIVE_M, ARRIVE_DEG, joint=.01 if endpoint else None)
        corrective = False
        while not _spent(status):
            primitives._check_cancelled()
            before_q = {arm: _joints(state, arm)}
            before = {arm: _pose_of(arm, before_q[arm])}
            block = command.get("trajectory")
            if corrective:
                tracker.corrected()
                settle_steps += int(endpoint)
                block = trajectory_tools.hold(command["joints"], clock) if timed else None
            state, status = _act(primitives, state, command["joints"], {arm: grip}, block)
            steps += 1
            actual_q = {arm: _joints(state, arm)}
            actual_pose = _pose_of(arm, actual_q[arm])
            if drop_floor is not None:
                cur_z = float(kin.tcp(kin.fk(arm, actual_q[arm]))[2])
                near_descent_bottom = descent and (cur_z - float(xyz[2])) <= 0.02
                if not near_descent_bottom and _opening(state, arm) <= drop_floor:
                    drop_streak += 1
                    if drop_streak >= 2:
                        dropped = True
                        break
                else:
                    drop_streak = 0
            if compact_delta_used:
                cmd_pose = planned_endpoint if endpoint else _pose_of(arm, command["joints"][arm])
                exp_lin = float(np.linalg.norm(cmd_pose[:3, 3] - before[arm][:3, 3]))
                exp_rot = float(kin.rotation_error(before[arm][:3, :3], cmd_pose[:3, :3]))
                got_lin = float(np.linalg.norm(actual_pose[:3, 3] - before[arm][:3, 3]))
                got_rot = float(kin.rotation_error(before[arm][:3, :3], actual_pose[:3, :3]))
                if (exp_lin >= 0.0015 or exp_rot >= 1.0) and got_lin < 0.0004 and got_rot < 0.3:
                    contact_stall_streak += 1
                    if contact_stall_streak >= 2:
                        contact_stalled = True
                        break
                else:
                    contact_stall_streak = 0
            decision = tracker.assess(
                before, {arm: actual_pose},
                {arm: planned_endpoint if endpoint else _pose_of(arm, command["joints"][arm])}, limits,
                can_correct=(timed is None or endpoint) and not contact,
                spare_steps=(status.get("step_limit", 10000) - status.get("step", 0)
                             - (len(commands) - index - 1)),
                joints_before=before_q, joints_actual=actual_q,
                joints_expected=command["joints"],
            )
            if contact and decision == "stop":
                decision = "advance"
            tracking_failed = decision == "stop"
            if decision != "correct":
                break
            corrective = True
        if dropped:
            result["note"] = (
                f"held object slipped from {arm} gripper during transport "
                f"(opening {initial_open:.3f} -> {_opening(state, arm):.3f})"
            )
            break
        if contact_stalled:
            result["note"] = "compact contact move stopped cleanly on resistance"
            break
        if tracking_failed:
            mode = "timed trajectory" if timed is not None else "native waypoint path"
            result["note"] = f"{mode} interrupted by measured tracking error"
            break
        if _spent(status):
            break
    if (
        compact_delta_used
        and not contact_stalled
        and not dropped
        and not _spent(status)
        and float(np.linalg.norm(kin.tcp(kin.fk(arm, _joints(state, arm))) - planned_endpoint[:3, 3]))
        > 0.003
    ):
        state, status = _act(primitives, state, {arm: ways[-1]}, {arm: grip}, None)
        steps += 1
    final_q = ways[-1]
    result["tracking"] = tracker.summary()
    if timed is not None:
        result["trajectory"]["settle_steps"] = settle_steps
    q_now = _joints(state, arm)
    now = _pose_summary(arm, q_now)
    dist = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(arm, q_now))) - np.asarray(xyz)))
    turn = kin.rotation_error(kin.fk(arm, q_now)[:3, :3], goal[:3, :3])
    reached = bool(not dropped and not tracking_failed and dist <= ARRIVE_M and turn <= ARRIVE_DEG)
    rem_steps = (
        max(0, int(status["step_limit"]) - int(status["step"]))
        if isinstance(status, dict)
        and status.get("step_limit") is not None
        and status.get("step") is not None
        else None
    )
    result.update(
        final_xyz=now["xyz"],
        final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
        dist_to_target_m=round(dist, 4),
        orientation_error_deg=round(turn, 1),
        reached=reached,
        dropped=dropped,
        status="completed" if reached else "partial",
        path=taken,
        recoverable=False,
        stop_reason=(None if reached else "dropped" if dropped else
                     "contact_stall" if contact_stalled else
                     _episode_stop_reason(status) if _spent(status) else
                     "tracking_error" if tracking_failed else
                     "final_target_not_reached"),
        steps_used=steps,
        remaining_episode_steps=rem_steps,
        ik_error=None,
    )
    # behind the planned pose by more than a few mm: a joint lag of 0.03 rad is already ~1 cm
    # at the grasp point (a press stalled 1.5 cm short read as no lag at all)
    planned = kin.tcp(kin.fk(arm, final_q))
    lag_m = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(arm, q_now))) - planned))
    result["lag_mm"] = round(lag_m * 1000.0, 1)
    if lag_m > 0.005 and not _spent(status) and not dropped:
        result["blocked"] = (
            "measured TCP is over 5 mm from the planned endpoint after execution; "
            "tracking lag, contact not established"
        )
    return result


def _resample_arm_ways(
    q0: Sequence[float], ways: list[list[float]], n: int
) -> list[list[float]]:
    """Resample one arm's joint waypoints linearly in index to length ``n``."""
    if not ways:
        return [list(q0) for _ in range(n)]
    if len(ways) == n:
        return [list(w) for w in ways]
    seq = [np.asarray(q0, dtype=float), *[np.asarray(w, dtype=float) for w in ways]]
    m = len(ways)
    out: list[list[float]] = []
    for i in range(1, n + 1):
        u = (i / n) * m
        lo = min(m - 1, int(math.floor(u)))
        hi = min(m, lo + 1)
        alpha = u - lo
        out.append((seq[lo] + alpha * (seq[hi] - seq[lo])).tolist())
    return out


def move_pose_both(
    primitives: Any,
    start_joints: dict[str, list[float]],
    left: dict[str, Any] | None = None,
    right: dict[str, Any] | None = None,
    *,
    keep_relative: bool = False,
    preview: bool = False,
) -> dict[str, Any]:
    """Move both arms together on one native action clock (the tool behind ``robo.both``).

    Each of ``left`` / ``right`` is either ``None`` (hold) or a ``move_pose``-style dict
    (``xyz``, ``pitch``, ``yaw``, ``roll``, ``gripper``, ``opening``, ``path``, ``contact``,
    ``gentle``, ``empty_transit``, ``close_delta``, ``grip_only``). Both arms are validated
    for IK, table clearance, and 3D inter-arm envelope clearance BEFORE either moves; total
    steps scale with ``max(left_steps, right_steps)`` instead of their sum. When
    ``keep_relative=True``, both arms follow synchronized Cartesian lines that preserve
    their initial relative TCP transform (within 10 mm / 5 deg planned, 15 mm / 7.5 deg live).
    """
    if type(keep_relative) is not bool:
        return {"error": "keep_relative must be bool"}
    specs_in: dict[str, dict[str, Any] | None] = {"left": left, "right": right}
    if left is None and right is None:
        return {"error": "move_pose_both requires at least one of left or right"}
    for arm, sp in specs_in.items():
        if sp is not None and not isinstance(sp, dict):
            return {"error": f"{arm} must be a mapping or None"}

    state = _obs(primitives)["state"]
    initial = {a: _joints(state, a) for a in ARMS}
    initial_open = {a: _opening(state, a) for a in ARMS}
    rel0 = np.linalg.inv(_pose_of("left", initial["left"])) @ _pose_of("right", initial["right"])

    def _rel_drift(pose_l: np.ndarray, pose_r: np.ndarray) -> tuple[float, float]:
        actual = np.linalg.inv(pose_l) @ pose_r
        return (
            float(np.linalg.norm(actual[:3, 3] - rel0[:3, 3])),
            float(kin.rotation_error(actual[:3, :3], rel0[:3, :3])),
        )
    last_cmds = getattr(primitives, "_grip_commands", None) or {}
    getter = getattr(primitives.env, "get_status", None)
    status = getter() if callable(getter) else {}
    status = status if isinstance(status, dict) else {}
    remaining = max(0, status.get("step_limit", 10000) - status.get("step", 0))

    # Per-arm parsed specs and plans.
    moving: dict[str, bool] = {}
    grip_only: dict[str, bool] = {}
    contact: dict[str, bool] = {}
    gentle: dict[str, bool] = {}
    path_req: dict[str, str] = {}
    grip_cmd: dict[str, float | None] = {}
    squeezing: dict[str, bool] = {}
    start_xyz: dict[str, list[float]] = {a: _tcp(a, initial[a]) for a in ARMS}
    target_xyz: dict[str, list[float]] = {}
    want_angles: dict[str, tuple[float, float, float]] = {}
    arm_profile: dict[str, dict[str, Any]] = {}
    arm_ways: dict[str, list[list[float]]] = {}
    arm_taken: dict[str, str] = {}
    arm_goal: dict[str, np.ndarray] = {}
    arm_note: dict[str, str | None] = {}
    compact_delta: dict[str, bool] = {}
    allow_touch: dict[str, bool] = {}
    arm_results: dict[str, dict[str, Any]] = {}
    any_native_req = False
    reject_reason: str | None = None
    reject_arm: str | None = None

    for arm in ARMS:
        sp = specs_in[arm]
        q_a = initial[arm]
        now_a = _pose_summary(arm, q_a)
        if sp is None:
            moving[arm] = False
            grip_only[arm] = False
            contact[arm] = False
            gentle[arm] = False
            path_req[arm] = "auto"
            grip_cmd[arm] = None
            last_c = last_cmds.get(arm)
            squeezing[arm] = bool(last_c is not None and last_c <= 0.05)
            target_xyz[arm] = list(start_xyz[arm])
            want_angles[arm] = (now_a["pitch"], now_a["yaw"], now_a["roll"])
            arm_profile[arm] = {"velocity": 3.0, "acceleration": 18.0, "jerk": 180.0}
            arm_ways[arm] = [list(q_a)]
            arm_taken[arm] = "hold"
            arm_goal[arm] = _pose_of(arm, q_a)
            arm_note[arm] = None
            compact_delta[arm] = False
            allow_touch[arm] = False
            arm_results[arm] = {
                "arm": arm,
                "target_xyz": [round(v, 4) for v in start_xyz[arm]],
                "target_angles": {k: now_a[k] for k in ("pitch", "yaw", "roll")},
                "start_xyz": start_xyz[arm],
                "steps_used": 0,
                "path": "hold",
                "planned_path": "hold",
                "status": "rejected",
                "recoverable": True,
            }
            continue

        p_str = "line" if keep_relative else str(sp.get("path", "auto"))
        if p_str not in ("auto", "line", "joint"):
            return {"error": f"{arm}: path must be 'auto', 'line' or 'joint'"}
        path_req[arm] = p_str
        g_val = _command(sp.get("gripper", 0))
        op_raw = sp.get("opening")
        if op_raw is not None:
            if isinstance(op_raw, bool):
                return {"error": f"{arm}: opening must be a number between 0 and 1"}
            try:
                op_f = float(op_raw)
            except (TypeError, ValueError):
                return {"error": f"{arm}: opening must be a number between 0 and 1"}
            if not (math.isfinite(op_f) and 0.0 <= op_f <= 1.0):
                return {"error": f"{arm}: opening must be between 0 and 1"}
            g_val = op_f
        grip_cmd[arm] = g_val
        contact[arm] = bool(sp.get("contact", False))
        gentle[arm] = bool(sp.get("gentle", False))
        empty_tr = bool(sp.get("empty_transit", False))
        close_d = bool(sp.get("close_delta", False))
        mot_a = sp.get("motion")
        if mot_a == {"mode": "native"}:
            any_native_req = True
            mot_a = None
        last_c = last_cmds.get(arm)
        squeezing[arm] = bool(
            (g_val is not None and g_val <= 0.05)
            or (g_val is None and last_c is not None and last_c <= 0.05)
        )
        raw_xyz = sp.get("xyz")
        pitch_a, yaw_a, roll_a = sp.get("pitch"), sp.get("yaw"), sp.get("roll")
        is_grip_only = bool(
            sp.get("grip_only")
            or (raw_xyz is None and pitch_a is None and yaw_a is None and roll_a is None)
        )
        grip_only[arm] = is_grip_only
        if raw_xyz is None:
            xyz_a = list(start_xyz[arm])
        else:
            try:
                xyz_a = [float(v) for v in raw_xyz]
            except (TypeError, ValueError):
                return {"error": f"{arm}: xyz must be three numbers"}
            if len(xyz_a) != 3 or not all(math.isfinite(v) for v in xyz_a):
                return {"error": f"{arm}: xyz must be three finite numbers"}
        target_xyz[arm] = xyz_a

        if is_grip_only:
            moving[arm] = False
            want_angles[arm] = (now_a["pitch"], now_a["yaw"], now_a["roll"])
            arm_profile[arm] = {"velocity": 3.0, "acceleration": 18.0, "jerk": 180.0}
            arm_ways[arm] = [list(q_a)]
            arm_taken[arm] = "hold"
            arm_goal[arm] = _pose_of(arm, q_a)
            arm_note[arm] = None
            compact_delta[arm] = False
            allow_touch[arm] = False
            arm_results[arm] = {
                "arm": arm,
                "target_xyz": [round(v, 4) for v in xyz_a],
                "target_angles": {k: now_a[k] for k in ("pitch", "yaw", "roll")},
                "start_xyz": start_xyz[arm],
                "steps_used": 0,
                "path": "hold",
                "planned_path": "hold",
                "status": "rejected",
                "recoverable": True,
            }
            continue

        moving[arm] = True
        verified_empty = bool(
            empty_tr
            and mot_a is None
            and not gentle[arm]
            and not contact[arm]
            and not squeezing[arm]
            and initial_open[arm] >= 0.40
        )
        target_mat, want_a = _target(arm, q_a, xyz_a, pitch_a, yaw_a, roll_a)
        flipped_mat, _ = _target(arm, q_a, xyz_a, want_a[0], want_a[1], want_a[2] + 180.0)
        want_angles[arm] = want_a
        dist_m = float(np.linalg.norm(np.asarray(xyz_a) - np.asarray(start_xyz[arm])))
        rot_deg = float(kin.rotation_error(kin.fk(arm, q_a)[:3, :3], target_mat[:3, :3]))
        want_cd = bool(
            close_d
            and contact[arm]
            and mot_a is None
            and p_str != "joint"
            and dist_m <= 0.065 + 1e-9
            and rot_deg <= 25.0 + 1e-9
        )
        touch_a = bool(
            want_cd
            and float(xyz_a[2]) <= kin.TABLE_Z + 0.025
            and float(xyz_a[2]) <= float(start_xyz[arm][2]) + 0.002
        )
        allow_touch[arm] = touch_a
        if mot_a is not None:
            arm_profile[arm] = mot_a
        elif gentle[arm] and not want_cd:
            arm_profile[arm] = dict(GENTLE_MOTION)
        elif verified_empty:
            arm_profile[arm] = {"velocity": 3.0, "acceleration": 18.0, "jerk": 180.0, "phase": "transit"}
        elif (
            close_d
            and contact[arm]
            and not want_cd
            and not gentle[arm]
            and not squeezing[arm]
            and (initial_open[arm] >= 0.30 or (g_val is not None and g_val >= 0.30))
        ):
            arm_profile[arm] = {
                "window": {
                    "far": {"velocity": 3.0, "acceleration": 18.0, "jerk": 180.0, "phase": "transit"},
                    "near": {"velocity": 1.0, "acceleration": 6.0, "jerk": 90.0, "phase": "approach"},
                    "distance_m": 0.04,
                    "at": "end",
                }
            }
        else:
            arm_profile[arm] = {"velocity": 1.0, "acceleration": 4.0, "jerk": 40.0}

        empty_a = initial_open[arm] >= OPEN_FOR_HALF_TURN and g_val != 0.0
        may_flip = (
            not keep_relative
            and empty_a
            and any(angle is not None for angle in (pitch_a, yaw_a, roll_a))
        )
        high_empty_swing = bool(
            not keep_relative
            and verified_empty
            and p_str == "auto"
            and start_xyz[arm][2] >= 0.805
            and xyz_a[2] >= 0.805
            and dist_m >= 0.12
        )
        options = []
        first_why: str | None = None
        for t_mat in (target_mat, flipped_mat) if may_flip else (target_mat,):
            w_cand, tk_cand, why_cand, nt_cand = None, None, None, None
            used_cd = False
            if want_cd:
                d_step_m = 0.003 if (touch_a or gentle[arm]) else 0.005
                d_step_deg = 2.4 if d_step_m <= 0.003 else 4.0
                d_ways, d_why = kin.line_path(
                    arm, q_a, t_mat, step_m=d_step_m, step_deg=d_step_deg,
                    allow_table_touch=touch_a,
                )
                if d_why is None and d_ways:
                    w_cand, tk_cand, why_cand, nt_cand = _followable(q_a, d_ways), "line", None, None
                    used_cd = True
                elif touch_a and d_why is not None:
                    first_why = d_why
            if w_cand is None and high_empty_swing:
                jw, jt, jwhy, jnt = _plan(arm, q_a, t_mat, "joint", start_joints)
                if jwhy is None and _joint_swing_stays_high(
                    arm, q_a, jw[-1], min(start_xyz[arm][2], xyz_a[2]) - 0.005
                ):
                    w_cand, tk_cand, why_cand, nt_cand = jw, jt, jwhy, jnt
            if w_cand is None:
                w_cand, tk_cand, why_cand, nt_cand = _plan(arm, q_a, t_mat, p_str, start_joints)
            if why_cand is None:
                travel = float(np.sum(np.abs(np.asarray(w_cand[-1]) - np.asarray(q_a))))
                options.append((nt_cand is not None, travel, w_cand, tk_cand, t_mat, nt_cand, used_cd))
            elif first_why is None or first_why.startswith("out of reach"):
                first_why = why_cand

        arm_results[arm] = {
            "arm": arm,
            "target_xyz": [round(v, 4) for v in xyz_a],
            "target_angles": {
                "pitch": round(want_a[0], 1),
                "yaw": round(want_a[1], 1),
                "roll": round(want_a[2], 1),
            },
            "start_xyz": start_xyz[arm],
            "steps_used": 0,
            "path": None,
            "planned_path": None,
            "status": "rejected",
            "recoverable": True,
        }
        if not options:
            if first_why and first_why.startswith("out of reach"):
                alts = _alternatives(arm, q_a, xyz_a, want_a, start_joints)
                first_why += (
                    "; reachable instead: " + ", or ".join(alts)
                    if alts
                    else "; nothing close is reachable either: use the other arm or move the object"
                )
            arm_results[arm].update(
                final_xyz=now_a["xyz"],
                final_angles={k: now_a[k] for k in ("pitch", "yaw", "roll")},
                dist_to_target_m=round(dist_m, 4),
                orientation_error_deg=round(rot_deg, 1),
                reached=False,
                ik_error=first_why,
                stop_reason="ik_path_rejected",
            )
            if reject_reason is None:
                reject_reason = f"{arm}: {first_why}"
                reject_arm = arm
            continue

        _near, _travel, w_sel, tk_sel, g_sel, nt_sel, cd_sel = min(
            options, key=lambda o: (o[0], o[1])
        )
        if g_sel is flipped_mat:
            half = (
                "selected the pose turned half a turn about the pointing direction (the empty "
                "fingers are interchangeable): yaw / roll read 180 off"
            )
            nt_sel = f"{nt_sel}; {half}" if nt_sel else half
        arm_ways[arm] = w_sel
        arm_taken[arm] = tk_sel
        arm_goal[arm] = g_sel
        arm_note[arm] = nt_sel
        compact_delta[arm] = cd_sel
        arm_results[arm]["planned_path"] = tk_sel
        if nt_sel:
            arm_results[arm]["note"] = nt_sel

    def _reject_both(reason: str, *, stop_reason: str = "ik_path_rejected", traj: dict | None = None) -> dict[str, Any]:
        for a in ARMS:
            now_x = _pose_summary(a, initial[a])
            ar = arm_results[a]
            ar.setdefault("final_xyz", now_x["xyz"])
            ar.setdefault("final_angles", {k: now_x[k] for k in ("pitch", "yaw", "roll")})
            ar.setdefault("dist_to_target_m", round(float(np.linalg.norm(np.asarray(now_x["xyz"]) - np.asarray(target_xyz[a]))), 4))
            ar.setdefault("orientation_error_deg", round(kin.rotation_error(kin.fk(a, initial[a])[:3, :3], arm_goal.get(a, _pose_of(a, initial[a]))[:3, :3]), 1))
            ar["reached"] = False
            ar["status"] = "rejected"
            ar.setdefault("stop_reason", stop_reason)
            ar.setdefault("ik_error", reason)
            ar["remaining_episode_steps"] = remaining
        out_r: dict[str, Any] = {
            "arms": arm_results,
            "steps_used": 0,
            "status": "rejected",
            "accepted": False,
            "reached": False,
            "stop_reason": stop_reason,
            "note": reason,
            "ik_error": reason,
            "remaining_episode_steps": remaining,
        }
        if traj is not None:
            out_r["trajectory"] = traj
        return out_r

    if reject_reason is not None:
        return _reject_both(reject_reason, stop_reason="ik_path_rejected")

    if keep_relative:
        end_dm, end_ddeg = _rel_drift(
            _pose_of("left", arm_ways["left"][-1]),
            _pose_of("right", arm_ways["right"][-1]),
        )
        if end_dm > 0.01 or end_ddeg > 5.0:
            return _reject_both(
                f"relative_pose_constraint: targets change initial inter-arm pose by "
                f"{end_dm * 1000.0:.1f} mm / {end_ddeg:.1f} deg (limit 10 mm / 5 deg)",
                stop_reason="relative_pose_constraint",
            )

    clock = None if any_native_req else trajectory_tools.backend(primitives)
    any_moving = any(moving.values())
    any_compact = any(compact_delta.values())
    all_compact = all(compact_delta[a] for a in ARMS if moving[a]) if any_moving else False
    commands: list[dict[str, Any]] = []
    traj_meta: dict[str, Any] | None = None

    if any_moving:
        if clock is not None and not any_compact:
            def _param_dual() -> tuple[list[dict[str, Any]], dict[str, Any]]:
                n_knots = max(len(arm_ways["left"]), len(arm_ways["right"]))
                wl = _resample_arm_ways(initial["left"], arm_ways["left"], n_knots)
                wr = _resample_arm_ways(initial["right"], arm_ways["right"], n_knots)
                comb = [{"left": wl[i], "right": wr[i]} for i in range(n_knots)]
                l_arms = tuple(a for a in ARMS if moving[a] and arm_taken[a] == "line")
                line_ends = {a: _pose_of(a, arm_ways[a][-1]) for a in l_arms}

                def check(joints: dict[str, Sequence[float]]) -> None:
                    primitives._check_cancelled()
                    trajectory_tools.check_joints(joints, start=initial)
                    if keep_relative:
                        dm, ddeg = _rel_drift(
                            _pose_of("left", joints["left"]),
                            _pose_of("right", joints["right"]),
                        )
                        if dm > 0.01 or ddeg > 5.0:
                            raise ValueError(
                                "relative_pose_constraint: timed substep changes arm relationship"
                            )
                    for a in l_arms:
                        pose = _pose_of(a, joints[a])
                        begin = _pose_of(a, initial[a])
                        vec = line_ends[a][:3, 3] - begin[:3, 3]
                        frac = np.clip(
                            np.dot(pose[:3, 3] - begin[:3, 3], vec)
                            / max(np.dot(vec, vec), 1e-12),
                            0.0,
                            1.0,
                        )
                        if np.linalg.norm(pose[:3, 3] - begin[:3, 3] - frac * vec) > 0.003:
                            raise ValueError(f"{a}: smoothed trajectory leaves Cartesian line tolerance")

                return trajectory_tools.parameterize(
                    initial,
                    comb,
                    clock,
                    None,
                    max_actions=remaining,
                    check=check,
                    line_tolerance_m=0.003 if l_arms else None,
                    arm_profiles=arm_profile,
                    line_arms=l_arms,
                    _simplify_tolerance=LINE_SIMPLIFY_TOL_RAD if l_arms else 1e-4,
                )

            try:
                commands, traj_meta = _param_dual()
            except ValueError as exc:
                msg = str(exc)
                retried = False
                if "tolerance" in msg and not keep_relative:
                    for a in ARMS:
                        if moving[a] and path_req[a] == "auto" and arm_taken[a] == "line":
                            jw, jt, jwhy, jnt = _plan(a, initial[a], arm_goal[a], "joint", start_joints)
                            if jwhy is None:
                                arm_ways[a], arm_taken[a] = jw, jt
                                arm_results[a]["planned_path"] = jt
                                if jnt:
                                    arm_note[a] = f"{arm_note[a]}; {jnt}" if arm_note[a] else jnt
                                retried = True
                if retried:
                    try:
                        commands, traj_meta = _param_dual()
                    except ValueError as exc2:
                        tb = exc2.trajectory if isinstance(exc2, trajectory_tools.TrajectoryBudgetError) else None
                        sr = (
                            "timed_path_exceeds_native_step_budget"
                            if str(exc2) == "timed_path_exceeds_native_step_budget"
                            else "relative_pose_constraint"
                            if "relative_pose_constraint" in str(exc2)
                            else "trajectory_validation_failed"
                        )
                        return _reject_both(str(exc2), stop_reason=sr, traj=tb)
                else:
                    tb = exc.trajectory if isinstance(exc, trajectory_tools.TrajectoryBudgetError) else None
                    sr = (
                        "timed_path_exceeds_native_step_budget"
                        if msg == "timed_path_exceeds_native_step_budget"
                        else "relative_pose_constraint"
                        if "relative_pose_constraint" in msg
                        else "trajectory_validation_failed"
                    )
                    return _reject_both(msg, stop_reason=sr, traj=tb)
        elif clock is not None and any_compact and not all_compact:
            # Hybrid: one arm uses compact native delta steps, the other uses timed C2.
            c_arm = "left" if compact_delta["left"] else "right"
            t_arm = "right" if c_arm == "left" else "left"
            try:
                t_line = (t_arm,) if arm_taken[t_arm] == "line" else ()
                t_end = _pose_of(t_arm, arm_ways[t_arm][-1])

                def check_t(joints: dict[str, Sequence[float]]) -> None:
                    primitives._check_cancelled()
                    trajectory_tools.check_joints(joints, start=initial)
                    if t_line:
                        pose = _pose_of(t_arm, joints[t_arm])
                        begin = _pose_of(t_arm, initial[t_arm])
                        vec = t_end[:3, 3] - begin[:3, 3]
                        frac = np.clip(
                            np.dot(pose[:3, 3] - begin[:3, 3], vec)
                            / max(np.dot(vec, vec), 1e-12),
                            0.0,
                            1.0,
                        )
                        if np.linalg.norm(pose[:3, 3] - begin[:3, 3] - frac * vec) > 0.003:
                            raise ValueError(f"{t_arm}: smoothed trajectory leaves Cartesian line tolerance")

                timed_t, traj_meta = trajectory_tools.parameterize(
                    initial,
                    [{**initial, t_arm: w} for w in arm_ways[t_arm]],
                    clock,
                    arm_profile[t_arm],
                    max_actions=remaining,
                    check=check_t,
                    line_tolerance_m=0.003 if t_line else None,
                    line_arms=t_line,
                    _simplify_tolerance=LINE_SIMPLIFY_TOL_RAD if t_line else 1e-4,
                )
            except ValueError as exc:
                tb = exc.trajectory if isinstance(exc, trajectory_tools.TrajectoryBudgetError) else None
                sr = (
                    "timed_path_exceeds_native_step_budget"
                    if str(exc) == "timed_path_exceeds_native_step_budget"
                    else "trajectory_validation_failed"
                )
                return _reject_both(str(exc), stop_reason=sr, traj=tb)

            substeps = int(clock["substeps"])
            dt = float(clock["physics_dt_s"])
            native_dt = dt * substeps
            n_total = max(len(arm_ways[c_arm]), len(timed_t))
            prev_c = np.asarray(initial[c_arm], dtype=float)
            c_slice = slice(0, 6) if c_arm == "left" else slice(6, 12)
            t_slice = slice(6, 12) if c_arm == "left" else slice(0, 6)
            for i in range(n_total):
                next_c = np.asarray(
                    arm_ways[c_arm][min(i, len(arm_ways[c_arm]) - 1)], dtype=float
                )
                if i < len(timed_t):
                    tb_block = timed_t[i]["trajectory"]
                    pos = np.asarray(tb_block["positions"], dtype=float)
                    vel = np.asarray(tb_block["velocities"], dtype=float)
                    next_t = timed_t[i]["joints"][t_arm]
                else:
                    hold_b = trajectory_tools.hold(
                        {c_arm: next_c.tolist(), t_arm: arm_ways[t_arm][-1]}, clock
                    )
                    pos = np.asarray(hold_b["positions"], dtype=float)
                    vel = np.asarray(hold_b["velocities"], dtype=float)
                    next_t = arm_ways[t_arm][-1]
                alphas = np.linspace(1.0 / substeps, 1.0, substeps)[:, None]
                pos[:, c_slice] = prev_c[None, :] + alphas * (next_c - prev_c)[None, :]
                vel[:, c_slice] = ((next_c - prev_c) / native_dt)[None, :]
                commands.append(
                    dict(
                        joints={c_arm: next_c.tolist(), t_arm: list(next_t)},
                        trajectory=dict(
                            schema=trajectory_tools.BACKEND,
                            physics_dt_s=dt,
                            positions=pos.tolist(),
                            velocities=vel.tolist(),
                        ),
                    )
                )
                prev_c = next_c
        else:
            n_total = max(len(arm_ways["left"]), len(arm_ways["right"]))
            for i in range(n_total):
                commands.append(
                    dict(
                        joints={
                            a: arm_ways[a][min(i, len(arm_ways[a]) - 1)]
                            for a in ARMS
                        }
                    )
                )

    if len(commands) > remaining:
        return _reject_both(
            "planned_path_exceeds_native_step_budget",
            stop_reason="planned_path_exceeds_native_step_budget",
            traj=traj_meta,
        )

    # Pre-dispatch relative-pose validation on native/hybrid waypoints as well.
    if keep_relative and commands:
        for cmd in commands:
            samples = []
            blk = cmd.get("trajectory")
            if blk:
                for row in blk["positions"]:
                    samples.append((row[:6], row[6:12]))
            samples.append((cmd["joints"]["left"], cmd["joints"]["right"]))
            for ql_s, qr_s in samples:
                dm, ddeg = _rel_drift(_pose_of("left", ql_s), _pose_of("right", qr_s))
                if dm > 0.01 or ddeg > 5.0:
                    return _reject_both(
                        f"relative_pose_constraint: planned path changes inter-arm pose by "
                        f"{dm * 1000.0:.1f} mm / {ddeg:.1f} deg (limit 10 mm / 5 deg)",
                        stop_reason="relative_pose_constraint",
                        traj=traj_meta,
                    )

    # Pre-dispatch 3D inter-arm envelope clearance check over every waypoint & substep.
    if commands and callable(getattr(kin, "inter_arm_violations", None)):
        from .robodojo_coordination import check_inter_arm_ways

        snap_inter = {"joints": initial, "opening": initial_open}
        grips_label = {
            a: (
                "open"
                if (grip_cmd[a] is not None and grip_cmd[a] > 0.05)
                else "close"
                if grip_cmd[a] is not None
                else "keep"
            )
            for a in ARMS
        }
        inter_reason, inter_viols = check_inter_arm_ways(
            snap_inter, commands, grippers=grips_label
        )
        if inter_reason is not None:
            rej = _reject_both(inter_reason, stop_reason="inter_arm_collision", traj=traj_meta)
            rej["inter_arm_violations"] = inter_viols
            return rej

    if preview:
        planned_n = len(commands)
        if planned_n == 0 and any(grip_only.values()):
            planned_n = 3
        for a in ARMS:
            ar = arm_results[a]
            ar.update(
                status="planned",
                accepted=True,
                reached=False,
                preview=True,
                planned_steps=planned_n,
                remaining_episode_steps=remaining,
                replan_before_dispatch=True,
            )
        return {
            "arms": arm_results,
            "status": "planned",
            "accepted": True,
            "reached": False,
            "preview": True,
            "planned_steps": planned_n,
            "remaining_episode_steps": remaining,
            "replan_before_dispatch": True,
            "trajectory": traj_meta,
        }

    # Execute synchronized dual-arm commands on one native clock.
    steps = settle_steps = 0
    tracking_failed = False
    rel_failed = False
    dropped_arms: set[str] = set()
    stalled_arms: set[str] = set()
    drop_floors = {
        a: (None if (contact[a] or not squeezing[a]) else _drop_floor(initial_open[a]))
        for a in ARMS
    }
    descent = {
        a: bool(moving[a] and float(target_xyz[a][2]) < float(start_xyz[a][2]) - 0.01)
        for a in ARMS
    }
    drop_streak = {"left": 0, "right": 0}
    stall_streak = {"left": 0, "right": 0}
    tracker = ProgressTracker()
    planned_endpoints = {a: _pose_of(a, arm_ways[a][-1]) for a in ARMS}
    tracked_arms = [a for a in ARMS if moving[a] and not contact[a]]
    has_timed = any(c.get("trajectory") is not None for c in commands)

    for index, command in enumerate(commands):
        endpoint = index == len(commands) - 1
        limits = TrackingLimits(ARRIVE_M, ARRIVE_DEG, joint=0.01 if endpoint else None)
        corrective = False
        while not _spent(status):
            primitives._check_cancelled()
            before_q = {a: _joints(state, a) for a in ARMS}
            before_p = {a: _pose_of(a, before_q[a]) for a in ARMS}
            block = command.get("trajectory")
            if corrective:
                tracker.corrected()
                settle_steps += int(endpoint)
                block = trajectory_tools.hold(command["joints"], clock) if (has_timed and clock) else None
            state, status = _act(primitives, state, command["joints"], grip_cmd, block)
            steps += 1
            actual_q = {a: _joints(state, a) for a in ARMS}
            actual_p = {a: _pose_of(a, actual_q[a]) for a in ARMS}
            # 2-step Dropped fuse on BOTH arms (thin and thick objects alike).
            for a in ARMS:
                fl = drop_floors[a]
                if fl is None:
                    continue
                cur_z = float(kin.tcp(kin.fk(a, actual_q[a]))[2])
                near_bot = descent[a] and (cur_z - float(target_xyz[a][2])) <= 0.02
                if not near_bot and _opening(state, a) <= fl:
                    drop_streak[a] += 1
                    if drop_streak[a] >= 2:
                        dropped_arms.add(a)
                else:
                    drop_streak[a] = 0
            if dropped_arms:
                break
            # 2-step kinematic contact_stall fuse on compact_delta arms.
            for a in ARMS:
                if not compact_delta[a]:
                    continue
                cmd_p = planned_endpoints[a] if endpoint else _pose_of(a, command["joints"][a])
                exp_lin = float(np.linalg.norm(cmd_p[:3, 3] - before_p[a][:3, 3]))
                exp_rot = float(kin.rotation_error(before_p[a][:3, :3], cmd_p[:3, :3]))
                got_lin = float(np.linalg.norm(actual_p[a][:3, 3] - before_p[a][:3, 3]))
                got_rot = float(kin.rotation_error(before_p[a][:3, :3], actual_p[a][:3, :3]))
                if (exp_lin >= 0.0015 or exp_rot >= 1.0) and got_lin < 0.0004 and got_rot < 0.3:
                    stall_streak[a] += 1
                    if stall_streak[a] >= 2:
                        stalled_arms.add(a)
                else:
                    stall_streak[a] = 0
            if stalled_arms:
                break
            if keep_relative:
                dm_live, ddeg_live = _rel_drift(actual_p["left"], actual_p["right"])
                if dm_live > 0.015 or ddeg_live > 7.5:
                    rel_failed = True
                    break
            if not tracked_arms:
                break
            decision = tracker.assess(
                {a: before_p[a] for a in tracked_arms},
                {a: actual_p[a] for a in tracked_arms},
                {
                    a: (planned_endpoints[a] if endpoint else _pose_of(a, command["joints"][a]))
                    for a in tracked_arms
                },
                limits,
                can_correct=(not has_timed or endpoint),
                spare_steps=(
                    status.get("step_limit", 10000)
                    - status.get("step", 0)
                    - (len(commands) - index - 1)
                ),
                joints_before={a: before_q[a] for a in tracked_arms},
                joints_actual={a: actual_q[a] for a in tracked_arms},
                joints_expected={a: command["joints"][a] for a in tracked_arms},
            )
            tracking_failed = decision == "stop"
            if decision != "correct":
                break
            corrective = True
        if dropped_arms or stalled_arms or rel_failed or tracking_failed or _spent(status):
            break

    # Parity with single-arm move_pose: one settle tick if any compact_delta arm is > 3 mm shy.
    if (
        not dropped_arms
        and not stalled_arms
        and not rel_failed
        and not tracking_failed
        and not _spent(status)
        and any(
            compact_delta[a]
            and float(
                np.linalg.norm(
                    kin.tcp(kin.fk(a, _joints(state, a))) - planned_endpoints[a][:3, 3]
                )
            )
            > 0.003
            for a in ARMS
        )
    ):
        state, status = _act(
            primitives,
            state,
            {a: arm_ways[a][-1] for a in ARMS},
            grip_cmd,
            None,
        )
        steps += 1

    # Finish any grip-only arm stroke if the motion finished before the fingers settled.
    if (
        not dropped_arms
        and not stalled_arms
        and not rel_failed
        and not tracking_failed
        and not _spent(status)
    ):
        pending_grips = {
            a: grip_cmd[a]
            for a in ARMS
            if grip_only[a]
            and grip_cmd[a] is not None
            and not _grip_already_at(primitives, state, a, grip_cmd[a])
        }
        if pending_grips:
            hold_q = {a: _joints(state, a) for a in ARMS}
            last_ops = {a: _opening(state, a) for a in pending_grips}
            g_steps = 0
            for _ in range(GRIP_MAX_ACTIONS):
                primitives._check_cancelled()
                state, status = _act(primitives, state, hold_q, grip_cmd, None)
                steps += 1
                g_steps += 1
                done_all = True
                for a, cmd_a in pending_grips.items():
                    now_op = _opening(state, a)
                    if not _arm_grip_done(now_op, last_ops[a], cmd_a, g_steps):
                        done_all = False
                    last_ops[a] = now_op
                if done_all or _spent(status):
                    break

    rem_steps = (
        max(0, int(status["step_limit"]) - int(status["step"]))
        if isinstance(status, dict)
        and status.get("step_limit") is not None
        and status.get("step") is not None
        else None
    )
    all_reached = True
    for a in ARMS:
        q_now = _joints(state, a)
        now_a = _pose_summary(a, q_now)
        dist = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(a, q_now))) - np.asarray(target_xyz[a])))
        turn = kin.rotation_error(kin.fk(a, q_now)[:3, :3], arm_goal[a][:3, :3])
        a_dropped = a in dropped_arms
        a_stalled = a in stalled_arms
        if moving[a]:
            a_reached = bool(
                not dropped_arms
                and not rel_failed
                and not tracking_failed
                and dist <= ARRIVE_M
                and turn <= ARRIVE_DEG
            )
        else:
            a_reached = bool(not dropped_arms and not rel_failed and not tracking_failed)
        if specs_in[a] is not None and not a_reached:
            all_reached = False
        planned_pt = kin.tcp(kin.fk(a, arm_ways[a][-1]))
        lag_m = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(a, q_now))) - planned_pt))
        a_note = arm_note[a]
        if a_dropped:
            a_note = (
                f"held object slipped from {a} gripper during dual transport "
                f"(opening {initial_open[a]:.3f} -> {_opening(state, a):.3f})"
            )
        elif a_stalled:
            a_note = "compact contact move stopped cleanly on resistance"
        elif rel_failed:
            a_note = "dual trajectory interrupted: relative inter-arm pose drifted beyond tolerance"
        elif tracking_failed:
            a_note = "dual trajectory interrupted by measured tracking error"
        arm_results[a].update(
            final_xyz=now_a["xyz"],
            final_angles={k: now_a[k] for k in ("pitch", "yaw", "roll")},
            dist_to_target_m=round(dist, 4),
            orientation_error_deg=round(turn, 1),
            reached=a_reached,
            dropped=a_dropped,
            status="completed" if a_reached else "partial",
            path=arm_taken[a],
            recoverable=False,
            stop_reason=(
                None
                if a_reached
                else "dropped"
                if dropped_arms
                else "contact_stall"
                if stalled_arms
                else "relative_pose_constraint"
                if rel_failed
                else _episode_stop_reason(status)
                if _spent(status)
                else "tracking_error"
                if tracking_failed
                else "final_target_not_reached"
            ),
            steps_used=steps,
            remaining_episode_steps=rem_steps,
            ik_error=None,
            lag_mm=round(lag_m * 1000.0, 1),
            opening=round(_opening(state, a), 3),
        )
        if a_note:
            arm_results[a]["note"] = a_note
        if moving[a] and lag_m > 0.005 and not _spent(status) and not dropped_arms:
            arm_results[a]["blocked"] = (
                "measured TCP is over 5 mm from the planned endpoint after execution; "
                "tracking lag, contact not established"
            )

    if traj_meta is not None:
        traj_meta["settle_steps"] = settle_steps
    return {
        "arms": arm_results,
        "steps_used": steps,
        "reached": all_reached,
        "dropped": bool(dropped_arms),
        "status": "completed" if all_reached else "partial",
        "stop_reason": (
            None
            if all_reached
            else "dropped"
            if dropped_arms
            else "contact_stall"
            if stalled_arms
            else "relative_pose_constraint"
            if rel_failed
            else _episode_stop_reason(status)
            if _spent(status)
            else "tracking_error"
            if tracking_failed
            else "final_target_not_reached"
        ),
        "remaining_episode_steps": rem_steps,
        "tracking": tracker.summary(),
        "trajectory": traj_meta,
    }


def preview_move_pose_both(primitives, start_joints, **kwargs):
    """Plan/validate the same synchronized dual-arm route as move_pose_both without moving."""
    result = move_pose_both(primitives, start_joints, **kwargs, preview=True)
    status = primitives.env.get_status()
    result.update(
        preview=True,
        replan_before_dispatch=True,
        remaining_episode_steps=status.get("step_limit", 10000) - status.get("step", 0),
    )
    result.setdefault("accepted", False)
    return result


preview_move_pose_both._readonly = True


def _parse_grip_spec(
    raw: Any,
    where: str,
    *,
    allow_keep: bool,
    opening: float | None = None,
) -> tuple[float | None, str | None]:
    """Parse one arm's gripper command (1 close -> 0.0, -1 open -> (0..1], 0/None keep -> None)."""

    op_raw = opening
    if isinstance(raw, dict):
        extra = sorted(set(raw) - {"gripper", "opening"})
        if extra:
            return None, f"{where} has unknown keys {extra}"
        if op_raw is not None:
            return None, f"opening goes with uniform gripper, not {where}"
        g_raw = raw.get("gripper", 0)
        op_raw = raw.get("opening")
    else:
        g_raw = raw
    if g_raw is None:
        if not allow_keep:
            return None, "gripper must be 1 (close) or -1 (open)"
        if op_raw is not None:
            return None, f"{where}.opening requires an open command (-1)"
        return None, None
    if isinstance(g_raw, bool):
        return None, (
            f"{where}.gripper must be 1 (close), -1 (open) or 0 (keep)"
            if allow_keep
            else "gripper must be 1 (close) or -1 (open)"
        )
    try:
        g_val = float(g_raw)
    except (TypeError, ValueError):
        return None, (
            f"{where}.gripper must be 1 (close), -1 (open) or 0 (keep)"
            if allow_keep
            else "gripper must be 1 (close) or -1 (open)"
        )
    if not math.isfinite(g_val) or (allow_keep and g_val not in (-1.0, 0.0, 1.0)):
        return None, f"{where}.gripper must be 1 (close), -1 (open) or 0 (keep)"
    command = _command(g_val)
    if command is None:
        if not allow_keep:
            return None, "gripper must be 1 (close) or -1 (open)"
        if op_raw is not None:
            return None, f"{where}.opening requires an open command (-1)"
        return None, None
    if op_raw is not None:
        if isinstance(op_raw, bool):
            return None, "opening must be a number between 0 and 1"
        try:
            op_val = float(op_raw)
        except (TypeError, ValueError):
            return None, "opening must be a number between 0 and 1"
        if command < 0.5 or not (math.isfinite(op_val) and 0.0 < op_val <= 1.0):
            return None, "opening is for an open command, between 0 (excluded) and 1"
        command = op_val
    return command, None


def _grip_already_at(primitives: Any, state: dict[str, Any], arm: str, cmd: float) -> bool:
    cmds = getattr(primitives, "_grip_commands", None) or {}
    last = cmds.get(arm)
    return (
        last is not None
        and abs(float(last) - cmd) < 1e-6
        and abs(_opening(state, arm) - cmd) < GRIP_STILL
    )


def _arm_grip_done(now: float, last: float, cmd: float, steps: int) -> bool:
    if steps < 2:
        return False
    if abs(now - last) < GRIP_STILL or abs(now - cmd) < GRIP_STILL:
        return True
    return cmd == 1.0 and now >= 0.985 and abs(now - last) < 0.015


def grip(
    primitives: Any,
    arm: str = "right",
    gripper: float | None = 1,
    opening: float | None = None,
    *,
    left: dict[str, Any] | float | None = None,
    right: dict[str, Any] | float | None = None,
) -> dict[str, Any]:
    """Close (1) or open (-1) one or both grippers: repeat the command until the fingers stop.

    ``opening`` (0..1, with an open command only) opens to that reading instead of all the
    way, e.g. to reach between close neighbours. With ``arm="both"``, pass either a uniform
    ``gripper`` (+ optional ``opening``) or per-arm ``left`` / ``right`` commands (each ``1``,
    ``-1``, ``0``/``None`` to keep, or ``{"gripper": cmd, "opening": op}``).
    """

    if arm not in (*ARMS, "both"):
        return {"error": "arm must be 'left', 'right' or 'both'"}
    if arm != "both":
        if left is not None or right is not None:
            return {"error": "left= / right= gripper specs go with arm='both'"}
        command, err = _parse_grip_spec(gripper, arm, allow_keep=False, opening=opening)
        if err is not None:
            return {"error": err}
        assert command is not None
        state = _obs(primitives)["state"]
        hold = {a: _joints(state, a) for a in ARMS}  # both arms keep the joints they had
        before = _opening(state, arm)
        steps = 0
        getter = getattr(primitives.env, "get_status", None)
        status = getter() if callable(getter) else {}
        status = status if isinstance(status, dict) else {}
        if not _grip_already_at(primitives, state, arm, command):
            last = before
            for _ in range(GRIP_MAX_ACTIONS):
                primitives._check_cancelled()
                state, status = _act(primitives, state, hold, {arm: command})
                steps += 1
                now = _opening(state, arm)
                if _arm_grip_done(now, last, command, steps):
                    break
                last = now
                if _spent(status):
                    break
        measured = _opening(state, arm)
        closing = command == 0.0
        holding = bool(closing and measured > HOLD_MIN_OPENING)
        width = GRIP_ZERO_M + GRIP_SPAN_M * measured if holding else 0.0
        arm_summary = {
            "gripper": "closed" if closing else "open",
            "opening": round(measured, 3),
            "opening_before": round(before, 3),
            "holding": holding,
            "width_m": round(width, 4) if closing else None,
        }
        return {
            "arm": arm,
            "gripper": arm_summary["gripper"],
            "opening": arm_summary["opening"],
            "opening_before": arm_summary["opening_before"],
            "holding": arm_summary["holding"],
            "width_m": arm_summary["width_m"],
            "steps_used": steps,
            "status": {k: status[k] for k in ("step", "step_limit") if k in status},
            "arms": {arm: arm_summary},
        }

    # Bimanual grip (arm == "both")
    active_commands: dict[str, float] = {}
    if left is not None or right is not None:
        if opening is not None:
            return {"error": "opening goes with uniform gripper, not left/right"}
        for name, raw in (("left", left), ("right", right)):
            cmd, err = _parse_grip_spec(raw, name, allow_keep=True)
            if err is not None:
                return {"error": err}
            if cmd is not None:
                active_commands[name] = cmd
    else:
        cmd, err = _parse_grip_spec(gripper, "both", allow_keep=False, opening=opening)
        if err is not None:
            return {"error": err}
        assert cmd is not None
        active_commands = {a: cmd for a in ARMS}

    state = _obs(primitives)["state"]
    hold = {a: _joints(state, a) for a in ARMS}
    before_all = {a: _opening(state, a) for a in ARMS}
    steps = 0
    getter = getattr(primitives.env, "get_status", None)
    status = getter() if callable(getter) else {}
    status = status if isinstance(status, dict) else {}
    if active_commands and not all(
        _grip_already_at(primitives, state, a, cmd) for a, cmd in active_commands.items()
    ):
        last_all = {a: before_all[a] for a in active_commands}
        for _ in range(GRIP_MAX_ACTIONS):
            primitives._check_cancelled()
            state, status = _act(primitives, state, hold, active_commands)
            steps += 1
            now_all = {a: _opening(state, a) for a in active_commands}
            if all(
                _arm_grip_done(now_all[a], last_all[a], active_commands[a], steps)
                for a in active_commands
            ):
                break
            last_all = now_all
            if _spent(status):
                break

    per_arm: dict[str, dict[str, Any]] = {}
    for name in ARMS:
        measured = _opening(state, name)
        cmd = active_commands.get(name)
        if cmd is None:
            last_cmd = (getattr(primitives, "_grip_commands", None) or {}).get(name)
            was_closed = last_cmd is not None and last_cmd <= 0.05
            a_holding = bool(was_closed and measured > HOLD_MIN_OPENING)
            a_width = round(GRIP_ZERO_M + GRIP_SPAN_M * measured, 4) if a_holding else None
            per_arm[name] = {
                "gripper": "keep",
                "opening": round(measured, 3),
                "opening_before": round(before_all[name], 3),
                "holding": a_holding,
                "width_m": a_width,
            }
        else:
            closing = cmd == 0.0
            a_holding = bool(closing and measured > HOLD_MIN_OPENING)
            a_width = (
                round(GRIP_ZERO_M + GRIP_SPAN_M * measured if a_holding else 0.0, 4)
                if closing
                else None
            )
            per_arm[name] = {
                "gripper": "closed" if closing else "open",
                "opening": round(measured, 3),
                "opening_before": round(before_all[name], 3),
                "holding": a_holding,
                "width_m": a_width,
            }

    closing_arms = [a for a in ARMS if active_commands.get(a) == 0.0]
    opening_arms = [a for a in ARMS if active_commands.get(a, 0.0) > 0.0]
    if not active_commands:
        top_gripper = "keep"
    elif len(closing_arms) == len(active_commands):
        top_gripper = "closed"
    elif len(opening_arms) == len(active_commands):
        top_gripper = "open"
    else:
        top_gripper = "mixed"
    closing_widths = [
        per_arm[a]["width_m"]
        for a in closing_arms
        if per_arm[a]["holding"] and per_arm[a]["width_m"] is not None
    ]
    top_width = (
        round(min(closing_widths), 4)
        if closing_widths
        else (0.0 if closing_arms else None)
    )
    return {
        "arm": "both",
        "gripper": top_gripper,
        "opening": round(min(per_arm[a]["opening"] for a in ARMS), 3),
        "opening_before": round(min(per_arm[a]["opening_before"] for a in ARMS), 3),
        "holding": bool(all(per_arm[a]["holding"] for a in closing_arms))
        if closing_arms
        else False,
        "width_m": top_width,
        "steps_used": steps,
        "status": {k: status[k] for k in ("step", "step_limit") if k in status},
        "arms": {"left": per_arm["left"], "right": per_arm["right"]},
    }


def wait(
    primitives: Any,
    steps: int = 10,
    *,
    until_scene_still: bool = False,
    min_steps: int = 1,
    still_steps: int = 12,
    pixel_tol: float = 3.0,
    roi: Sequence[int] | None = None,
    camera: str = "cam_head",
    reserve_steps: int = 0,
) -> dict[str, Any]:
    """Hold current arm poses and grippers for up to ``steps`` native actions in one call.

    When ``until_scene_still=True``, watches ``camera`` (optionally cropped to ``roi``
    ``(r0, c0, r1, c1)``) and exits early after ``steps_used >= min_steps`` and
    ``still_steps`` consecutive still frames.
    """

    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        return {"error": "steps must be a non-negative integer"}
    if not isinstance(until_scene_still, bool):
        return {"error": "until_scene_still must be a boolean"}
    if isinstance(min_steps, bool) or not isinstance(min_steps, int) or min_steps < 0:
        return {"error": "min_steps must be a non-negative integer"}
    if isinstance(still_steps, bool) or not isinstance(still_steps, int) or still_steps < 1:
        return {"error": "still_steps must be an integer >= 1"}
    if isinstance(reserve_steps, bool) or not isinstance(reserve_steps, int) or reserve_steps < 0:
        return {"error": "reserve_steps must be a non-negative integer"}
    if isinstance(pixel_tol, bool):
        return {"error": "pixel_tol must be a positive finite number"}
    try:
        tol_val = float(pixel_tol)
    except (TypeError, ValueError):
        return {"error": "pixel_tol must be a positive finite number"}
    if not math.isfinite(tol_val) or tol_val <= 0.0:
        return {"error": "pixel_tol must be a positive finite number"}
    if not isinstance(camera, str) or not camera.strip():
        return {"error": "camera must be a non-empty string"}

    roi_box: tuple[int, int, int, int] | None = None
    if roi is not None:
        if isinstance(roi, (str, bytes)):
            return {"error": "roi must be a 4-element integer sequence (r0, c0, r1, c1)"}
        try:
            roi_raw = list(roi)
        except TypeError:
            return {"error": "roi must be a 4-element integer sequence (r0, c0, r1, c1)"}
        if len(roi_raw) != 4 or any(
            isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in roi_raw
        ):
            return {"error": "roi must be 4 integers (r0, c0, r1, c1)"}
        r0, c0, r1, c1 = (int(v) for v in roi_raw)
        if not (0 <= r0 < r1 and 0 <= c0 < c1):
            return {"error": "roi must satisfy 0 <= r0 < r1 and 0 <= c0 < c1"}
        roi_box = (r0, c0, r1, c1)

    obs = _obs(primitives)
    state = obs["state"]

    def _extract_frame(obs_dict: dict[str, Any]) -> tuple[np.ndarray | None, str | None]:
        cam = _camera(obs_dict, camera)
        color = cam.get("color") if cam else None
        if color is None:
            return None, f"camera {camera!r} color image not in observation"
        arr = np.asarray(color, dtype=np.int16)
        if arr.ndim < 2:
            return None, f"camera {camera!r} color image has invalid shape {arr.shape!r}"
        if roi_box is not None:
            r0, c0, r1, c1 = roi_box
            if r1 > arr.shape[0] or c1 > arr.shape[1]:
                return None, (
                    f"roi {roi_box!r} exceeds image shape {arr.shape[:2]!r} for {camera!r}"
                )
            arr = arr[r0:r1, c0:c1]
        return arr, None

    prev_rgb: np.ndarray | None = None
    if until_scene_still:
        prev_rgb, err = _extract_frame(obs)
        if err is not None:
            return {"error": err}

    getter = getattr(primitives.env, "get_status", None)
    status = getter() if callable(getter) else {}
    status = status if isinstance(status, dict) else {}

    def _remaining_of(st: dict[str, Any]) -> int | None:
        s_step, s_limit = st.get("step"), st.get("step_limit")
        if (
            isinstance(s_step, int)
            and not isinstance(s_step, bool)
            and isinstance(s_limit, int)
            and not isinstance(s_limit, bool)
        ):
            return max(0, int(s_limit) - int(s_step))
        return None

    remaining = _remaining_of(status)
    if steps == 0:
        return {
            "steps_used": 0,
            "still": not until_scene_still,
            "motion_detected": False,
            "still_streak": 0,
            "peak_pixel_diff": 0.0,
            "camera": camera,
            "status": "completed",
            "stop_reason": "zero_steps",
            "step": status.get("step"),
            "step_limit": status.get("step_limit"),
            "remaining_episode_steps": remaining,
        }
    if remaining is not None and remaining <= reserve_steps:
        return {
            "steps_used": 0,
            "still": False,
            "motion_detected": False,
            "still_streak": 0,
            "peak_pixel_diff": 0.0,
            "camera": camera,
            "status": "rejected",
            "stop_reason": "reserve_steps_exhausted",
            "step": status.get("step"),
            "step_limit": status.get("step_limit"),
            "remaining_episode_steps": remaining,
        }

    allowance = steps if remaining is None else min(steps, max(0, remaining - reserve_steps))
    hold = {a: _joints(state, a) for a in ARMS}
    steps_used = 0
    still = False
    motion_detected = False
    still_streak = 0
    peak_pixel_diff = 0.0

    for _ in range(allowance):
        if _spent(status):
            break
        primitives._check_cancelled()
        state, status = _act(primitives, state, hold, {})
        steps_used += 1
        if until_scene_still:
            curr_obs = getattr(primitives, "_last_obs", None) or _obs(primitives)
            curr_rgb, err = _extract_frame(curr_obs)
            if err is not None:
                return {"error": err}
            assert prev_rgb is not None and curr_rgb is not None
            diff = np.abs(curr_rgb - prev_rgb)
            if diff.ndim == 3:
                diff = diff.max(axis=-1)
            p995 = float(np.percentile(diff, 99.5))
            changed_px = int((diff > max(tol_val * 3.0, 10.0)).sum())
            px_cap = max(8, int(0.0001 * diff.size))
            frame_still = (p995 <= tol_val) and (changed_px <= px_cap)
            peak_pixel_diff = max(peak_pixel_diff, p995)
            if not frame_still:
                motion_detected = True
                still_streak = 0
            else:
                still_streak += 1
            prev_rgb = curr_rgb
            if steps_used >= min_steps and still_streak >= still_steps:
                still = True
                break
        if _spent(status):
            break

    if _spent(status) and not still and (until_scene_still or steps_used < steps):
        out_status = "partial"
        stop_reason = _episode_stop_reason(status) or "episode_ended"
    elif still:
        out_status = "completed"
        stop_reason = "scene_still"
    elif allowance < steps and steps_used == allowance:
        out_status = "completed"
        stop_reason = "reserve_steps_reached"
    else:
        out_status = "completed"
        stop_reason = "max_steps" if until_scene_still else "completed"

    return {
        "steps_used": steps_used,
        "still": bool(still),
        "motion_detected": bool(motion_detected),
        "still_streak": int(still_streak),
        "peak_pixel_diff": round(peak_pixel_diff, 3),
        "camera": camera,
        "status": out_status,
        "stop_reason": stop_reason,
        "step": status.get("step"),
        "step_limit": status.get("step_limit"),
        "remaining_episode_steps": _remaining_of(status),
    }


def _check_home_inter_arm(
    start_left: Sequence[float],
    start_right: Sequence[float],
    pairs: Sequence[tuple[Sequence[float], Sequence[float]]],
    *,
    left_opening: float,
    right_opening: float,
) -> str | None:
    """Inter-arm envelope check for synchronized ``home('both')`` phases, allowing separating retreats."""

    inter_fn = getattr(kin, "inter_arm_violations", None)
    if not callable(inter_fn) or not pairs:
        return None
    lo, ro = float(left_opening), float(right_opening)
    start_violations = list(inter_fn(start_left, start_right, left_opening=lo, right_opening=ro))
    min_dist_fn = getattr(
        kin, "inter_arm_min_distance", getattr(kin, "_inter_arm_min_distance", None)
    )
    start_dist: float | None = None
    if start_violations and callable(min_dist_fn):
        start_dist = float(min_dist_fn(start_left, start_right, left_opening=lo, right_opening=ro))
        final_left, final_right = pairs[-1]
        final_violations = list(
            inter_fn(final_left, final_right, left_opening=lo, right_opening=ro)
        )
        if final_violations:
            final_dist = float(
                min_dist_fn(final_left, final_right, left_opening=lo, right_opening=ro)
            )
            if final_dist <= start_dist + 0.002:
                return f"inter-arm collision ({', '.join(str(v) for v in final_violations)})"
    for lq, rq in pairs:
        bad = list(inter_fn(lq, rq, left_opening=lo, right_opening=ro))
        if not bad:
            continue
        if start_dist is None:
            return f"inter-arm collision ({', '.join(str(v) for v in bad)})"
        dist = float(min_dist_fn(lq, rq, left_opening=lo, right_opening=ro))
        if dist < start_dist - 0.001:
            return f"inter-arm collision ({', '.join(str(v) for v in bad)})"
    return None


def _sync_home_pairs(
    q_start: dict[str, list[float]], phase_ways: dict[str, list[list[float]]]
) -> list[tuple[Sequence[float], Sequence[float]]]:
    if not phase_ways:
        return []
    n = max(len(w) for w in phase_ways.values())
    l_ways = phase_ways.get("left")
    r_ways = phase_ways.get("right")
    return [
        (
            l_ways[min(idx, len(l_ways) - 1)] if l_ways else q_start["left"],
            r_ways[min(idx, len(r_ways) - 1)] if r_ways else q_start["right"],
        )
        for idx in range(n)
    ]


def _with_episode_note(out: dict[str, Any]) -> dict[str, Any]:
    if out.get("stop_reason") == "episode_ended" and not out.get("note"):
        out["note"] = "environment ended the episode before step_limit during home"
    return out


def _plan_release_clearance(
    name: str,
    q: Sequence[float],
    pose: np.ndarray,
    release: np.ndarray,
) -> dict[str, Any] | None:
    withdrawal = -release[:3, 0]
    offset = pose[:3, 3] - release[:3, 3]
    can_clear_up = float(release[2, 0]) <= 0.25
    lifted_up = float(offset[2])
    missing = RELEASE_WITHDRAW_M - float(np.dot(offset, withdrawal))
    if (
        np.linalg.norm(offset) >= RELEASE_NEAR_M
        or missing <= 0.001
        or (can_clear_up and lifted_up >= RELEASE_WITHDRAW_M - 0.001)
    ):
        return None
    target = pose.copy()
    target[:3, 3] += withdrawal * missing
    ways, why = kin.line_path(name, q, target)
    used_up_fallback = False
    min_axial = RELEASE_WITHDRAW_M - 0.005
    if why is not None and can_clear_up:
        missing_up = RELEASE_WITHDRAW_M - max(0.0, lifted_up)
        if missing_up > 0.001:
            up_target = pose.copy()
            up_target[2, 3] += missing_up
            ways_up, why_up = kin.line_path(name, q, up_target)
            if why_up is None:
                ways, why = ways_up, None
                used_up_fallback = True
    if why is not None:
        diag = pose.copy()
        diag[:3, 3] += withdrawal * (0.65 * missing)
        diag[2, 3] += 0.04
        ways_d, why_d = kin.line_path(name, q, diag)
        if why_d is None:
            ways, why = ways_d, None
            min_axial = (
                min(
                    RELEASE_WITHDRAW_M,
                    float(np.dot(diag[:3, 3] - release[:3, 3], withdrawal)),
                )
                - 0.005
            )
    if why is not None:
        req_m = max(0.035, 0.6 * missing)
        short = pose.copy()
        short[:3, 3] += withdrawal * req_m
        ways_s, why_s = kin.line_path(name, q, short)
        if why_s is None:
            ways, why = ways_s, None
            min_axial = (
                min(
                    RELEASE_WITHDRAW_M,
                    float(np.dot(short[:3, 3] - release[:3, 3], withdrawal)),
                )
                - 0.005
            )
    return {
        "pose": pose,
        "release": release,
        "withdrawal": withdrawal,
        "can_clear_up": can_clear_up,
        "used_up_fallback": used_up_fallback,
        "min_axial": min_axial,
        "ways": ways,
        "why": why,
        "follow": _followable(q, ways) if why is None else [],
        "end_q": ways[-1] if why is None and ways else list(q),
    }


def _plan_home_staging(
    name: str,
    q: Sequence[float],
    start_joints: dict[str, list[float]],
) -> tuple[np.ndarray, list[list[float]], str | None]:
    pose = _pose_of(name, q)
    origin = _pose_of(name, start_joints[name])
    origin_z = float(origin[2, 3])
    above = origin.copy()
    above[2, 3] = max(origin_z, float(pose[2, 3]))
    ways, why = kin.line_path(name, q, above)
    if why is None:
        return above, ways, None
    for z_cap in (1.00, 0.96, origin_z):
        cand = above.copy()
        cand[2, 3] = max(origin_z, min(float(pose[2, 3]), z_cap))
        ways_c, why_c = kin.line_path(name, q, cand)
        if why_c is None:
            return cand, ways_c, None
    return above, ways, why


def _emergency_direct_swing_ok(
    primitives: Any,
    state: dict[str, Any],
    status: dict[str, Any],
    start_joints: dict[str, list[float]],
    arm: str,
    arms: tuple[str, ...],
) -> bool:
    st = status or (
        primitives.env.get_status()
        if callable(getattr(primitives.env, "get_status", None))
        else {}
    )
    if not isinstance(st, dict):
        return False
    s_step, s_limit = st.get("step"), st.get("step_limit")
    if (
        isinstance(s_step, bool)
        or not isinstance(s_step, int)
        or isinstance(s_limit, bool)
        or not isinstance(s_limit, int)
        or int(s_limit) <= 5
    ):
        return False
    rem = int(s_limit) - int(s_step)
    if not (0 < rem <= 18):
        return False
    q_cur = {a: _joints(state, a) for a in ARMS}
    if not all(_joint_path_clear(n, q_cur[n], start_joints[n]) for n in arms):
        return False
    if arm == "both":
        pairs = _sync_home_pairs(
            q_cur,
            {n: _followable(q_cur[n], [start_joints[n]]) for n in arms},
        )
        if (
            _check_home_inter_arm(
                q_cur["left"],
                q_cur["right"],
                pairs,
                left_opening=_opening(state, "left"),
                right_opening=_opening(state, "right"),
            )
            is not None
        ):
            return False
    return True


def home(
    primitives: Any,
    start_joints: dict[str, list[float]],
    arm: str = "both",
    tol: float = HOME_TOL_RAD,
    max_steps: int = HOME_MAX_ACTIONS,
    lift: bool = True,
    *,
    open_gripper: bool = False,
) -> dict[str, Any]:
    """Drive one arm or both back to ``start_joints``: the tool behind ``robo.home``.

    With ``lift``, an arm away from its start whose grasp point is below HOME_LIFT_BELOW first
    goes straight up by HOME_LIFT_M (or less, where the line ends sooner), orientation kept.
    With ``open_gripper=True``, opens any non-open or closed-commanded grippers first so
    opening, release clearance, and homing run in one call.

    The same joint action as ``move_pose``, the other arm held where it is and each gripper
    retaining its last command, with the joint target given instead of solved for. The
    simulator moves a joint about 0.2 rad in one action: a return from a short reach took 5,
    and of 135 returns in one sweep half were still under way after 10 (the limit then).
    """

    if arm not in (*ARMS, "both"):
        return {"error": "arm must be 'left', 'right' or 'both'"}
    if not isinstance(open_gripper, bool):
        return {"error": "open_gripper must be a boolean"}
    arms = ARMS if arm == "both" else (arm,)

    def error_of(state: dict[str, Any]) -> float:
        gaps = [0.0]
        for name in arms:
            gaps += [
                abs(a - b) for a, b in zip(_joints(state, name), start_joints[name], strict=True)
            ]
        return max(gaps)

    state = _obs(primitives)["state"]
    error = error_of(state)
    steps_used = 0
    status: dict[str, Any] = {}
    lifted: dict[str, float] = {}
    retreated: dict[str, float] = {}
    staged: dict[str, float] = {}

    if open_gripper:
        grip_cmds = getattr(primitives, "_grip_commands", None) or {}
        if not all(_opening(state, a) >= 0.985 and grip_cmds.get(a, 1.0) >= 0.95 for a in arms):
            hold = {a: _joints(state, a) for a in ARMS}
            open_cmd = {a: 1.0 for a in arms}
            last_open = {a: _opening(state, a) for a in arms}
            open_steps = 0
            for _ in range(GRIP_MAX_ACTIONS):
                if _spent(status):
                    break
                primitives._check_cancelled()
                state, status = _act(primitives, state, hold, open_cmd)
                steps_used += 1
                open_steps += 1
                now_open = {a: _opening(state, a) for a in arms}
                if _spent(status) or (
                    open_steps >= 2
                    and (
                        all(abs(now_open[a] - last_open[a]) < GRIP_STILL for a in arms)
                        or all(now_open[a] >= 0.96 for a in arms)
                    )
                ):
                    break
                last_open = now_open
            error = error_of(state)
            if _spent(status):
                out_open = {
                    "arm": arm,
                    "reached": error <= tol,
                    "max_joint_error_rad": round(error, 4),
                    "steps_used": steps_used,
                }
                if error > tol:
                    out_open["status"] = "partial"
                    out_open["stop_reason"] = _episode_stop_reason(status) or "episode_ended"
                    return _with_episode_note(out_open)
                return out_open

    if arm == "both":
        # Phase 1: synchronized release_clearance for all arms that need withdrawal
        release_plans: dict[str, dict[str, Any]] = {}
        for name in arms if error > tol else ():
            release = (getattr(primitives, "_release_poses", None) or {}).get(name)
            if release is None:
                continue
            q = _joints(state, name)
            plan = _plan_release_clearance(name, q, _pose_of(name, q), release)
            if plan is None:
                continue
            if plan["why"] is not None:
                return _with_episode_note(dict(
                    arm=arm, reached=False, max_joint_error_rad=round(error_of(state), 4),
                    steps_used=steps_used, stop_reason="release_clearance_required",
                    status="partial" if steps_used else "rejected",
                    note=f"{name}: cannot withdraw from the last release before homing: {plan['why']}",
                ))
            release_plans[name] = plan
        if release_plans:
            q_start = {a: _joints(state, a) for a in ARMS}
            phase_ways = {name: p["follow"] for name, p in release_plans.items()}
            inter_why = _check_home_inter_arm(
                q_start["left"],
                q_start["right"],
                _sync_home_pairs(q_start, phase_ways),
                left_opening=_opening(state, "left"),
                right_opening=_opening(state, "right"),
            )
            if inter_why is not None:
                return _with_episode_note(dict(
                    arm=arm, reached=False, max_joint_error_rad=round(error_of(state), 4),
                    steps_used=steps_used, stop_reason="release_clearance_required",
                    status="partial" if steps_used else "rejected",
                    note=f"both: cannot withdraw from the last release before homing: {inter_why}",
                ))
            max_len = max(len(w) for w in phase_ways.values())
            for idx in range(max_len):
                primitives._check_cancelled()
                cmd = {
                    name: phase_ways[name][min(idx, len(phase_ways[name]) - 1)]
                    for name in phase_ways
                }
                state, status = _act(primitives, state, cmd, {})
                steps_used += 1
                if _spent(status):
                    break
            for _ in range(SETTLE_ACTIONS):
                if _spent(status) or all(
                    max(
                        abs(a - b)
                        for a, b in zip(_joints(state, name), p["end_q"], strict=True)
                    ) < tol
                    for name, p in release_plans.items()
                ):
                    break
                primitives._check_cancelled()
                state, status = _act(
                    primitives, state, {name: p["end_q"] for name, p in release_plans.items()}, {}
                )
                steps_used += 1
            all_clear = True
            for name, p in release_plans.items():
                actual = _pose_of(name, _joints(state, name))
                if p["used_up_fallback"]:
                    retreated[name] = round(float(actual[2, 3] - p["pose"][2, 3]), 4)
                else:
                    retreated[name] = round(
                        float(np.dot(actual[:3, 3] - p["pose"][:3, 3], p["withdrawal"])), 4
                    )
                axial_done = (
                    float(np.dot(actual[:3, 3] - p["release"][:3, 3], p["withdrawal"]))
                    >= p["min_axial"]
                )
                up_done = (
                    p["can_clear_up"]
                    and float(actual[2, 3] - p["release"][2, 3]) >= RELEASE_WITHDRAW_M - .005
                )
                if not (axial_done or up_done):
                    all_clear = False
            if _spent(status) or not all_clear:
                return _with_episode_note(dict(
                    arm=arm, reached=False, max_joint_error_rad=round(error_of(state), 4),
                    steps_used=steps_used, clearance_retreat_m=retreated,
                    status="partial",
                    stop_reason=_episode_stop_reason(status) if _spent(status)
                                else "release_clearance_incomplete",
                ))

        emergency_direct = False
        if lift and error_of(state) > tol and not _spent(status):
            emergency_direct = _emergency_direct_swing_ok(
                primitives, state, status, start_joints, arm, arms
            )
            if emergency_direct:
                pending_rel = getattr(primitives, "_home_after_release", None)
                if pending_rel is not None:
                    for n in arms:
                        pending_rel.discard(n)

        # Phase 2: synchronized lift for all arms below HOME_LIFT_BELOW
        if lift and not emergency_direct and error_of(state) > tol and not _spent(status):
            lift_cands: dict[str, list[tuple[float, list[list[float]]]]] = {}
            q_start = {a: _joints(state, a) for a in ARMS}
            for name in arms:
                q = q_start[name]
                if max(abs(a - b) for a, b in zip(q, start_joints[name], strict=True)) <= tol:
                    continue
                pose = _pose_of(name, q)
                if pose[2, 3] >= HOME_LIFT_BELOW:
                    continue
                cands: list[tuple[float, list[list[float]]]] = []
                for dz in (HOME_LIFT_M, HOME_LIFT_M * 2 / 3, HOME_LIFT_M / 3):
                    up = pose.copy()
                    up[2, 3] += dz
                    ways, why = kin.line_path(name, q, up)
                    if why is None:
                        cands.append((dz, _followable(q, ways)))
                if cands:
                    lift_cands[name] = cands
            chosen_lift: dict[str, tuple[float, list[list[float]]]] = {}
            lo, ro = _opening(state, "left"), _opening(state, "right")
            if len(lift_cands) == 2:
                found = False
                for dz_l, w_l in lift_cands["left"]:
                    for dz_r, w_r in lift_cands["right"]:
                        if _check_home_inter_arm(
                            q_start["left"],
                            q_start["right"],
                            _sync_home_pairs(q_start, {"left": w_l, "right": w_r}),
                            left_opening=lo,
                            right_opening=ro,
                        ) is None:
                            chosen_lift = {"left": (dz_l, w_l), "right": (dz_r, w_r)}
                            found = True
                            break
                    if found:
                        break
                if not found:
                    for name in ARMS:
                        for dz, w in lift_cands[name]:
                            if _check_home_inter_arm(
                                q_start["left"],
                                q_start["right"],
                                _sync_home_pairs(q_start, {name: w}),
                                left_opening=lo,
                                right_opening=ro,
                            ) is None:
                                chosen_lift[name] = (dz, w)
                                break
                        if chosen_lift:
                            break
            elif len(lift_cands) == 1:
                (only_name,) = lift_cands.keys()
                for dz, w in lift_cands[only_name]:
                    if _check_home_inter_arm(
                        q_start["left"],
                        q_start["right"],
                        _sync_home_pairs(q_start, {only_name: w}),
                        left_opening=lo,
                        right_opening=ro,
                    ) is None:
                        chosen_lift[only_name] = (dz, w)
                        break
            if chosen_lift:
                lift_ways = {name: item[1] for name, item in chosen_lift.items()}
                max_len = max(len(w) for w in lift_ways.values())
                for idx in range(max_len):
                    primitives._check_cancelled()
                    cmd = {
                        name: lift_ways[name][min(idx, len(lift_ways[name]) - 1)]
                        for name in lift_ways
                    }
                    state, status = _act(primitives, state, cmd, {})
                    steps_used += 1
                    if _spent(status):
                        break
                for name, (dz, _w) in chosen_lift.items():
                    lifted[name] = round(dz, 3)

        # Phase 3: synchronized home_staging above origin after release
        if lift and not emergency_direct and not _spent(status):
            staging_plans: dict[str, dict[str, Any]] = {}
            for name in arms:
                if name not in (getattr(primitives, "_home_after_release", None) or ()):
                    continue
                q = _joints(state, name)
                if max(abs(a - b) for a, b in zip(q, start_joints[name], strict=True)) <= tol:
                    continue
                above, ways, why = _plan_home_staging(name, q, start_joints)
                if why is not None:
                    q_cur = {a: _joints(state, a) for a in ARMS}
                    table_ok = _joint_path_clear(name, q, start_joints[name])
                    inter_ok = (
                        _check_home_inter_arm(
                            q_cur["left"],
                            q_cur["right"],
                            _sync_home_pairs(
                                q_cur, {name: _followable(q, [start_joints[name]])}
                            ),
                            left_opening=_opening(state, "left"),
                            right_opening=_opening(state, "right"),
                        )
                        is None
                    )
                    if table_ok and inter_ok:
                        pending_rel = getattr(primitives, "_home_after_release", None)
                        if pending_rel is not None:
                            pending_rel.discard(name)
                        continue
                    return _with_episode_note(dict(
                        arm=arm, reached=False, max_joint_error_rad=round(error_of(state), 4),
                        steps_used=steps_used, status="partial" if steps_used else "rejected",
                        stop_reason="home_staging_required",
                        note=f"{name}: cannot return above the origin at the cleared height: {why}",
                    ))
                staging_plans[name] = {
                    "above": above,
                    "follow": _followable(q, ways),
                    "end_q": ways[-1],
                }
            if staging_plans:
                q_start = {a: _joints(state, a) for a in ARMS}
                phase_ways = {name: p["follow"] for name, p in staging_plans.items()}
                inter_why = _check_home_inter_arm(
                    q_start["left"],
                    q_start["right"],
                    _sync_home_pairs(q_start, phase_ways),
                    left_opening=_opening(state, "left"),
                    right_opening=_opening(state, "right"),
                )
                if inter_why is not None:
                    return _with_episode_note(dict(
                        arm=arm, reached=False, max_joint_error_rad=round(error_of(state), 4),
                        steps_used=steps_used, status="partial" if steps_used else "rejected",
                        stop_reason="home_staging_required",
                        note=f"both: cannot return above the origin at the cleared height: {inter_why}",
                    ))
                max_len = max(len(w) for w in phase_ways.values())
                for idx in range(max_len):
                    primitives._check_cancelled()
                    cmd = {
                        name: phase_ways[name][min(idx, len(phase_ways[name]) - 1)]
                        for name in phase_ways
                    }
                    state, status = _act(primitives, state, cmd, {})
                    steps_used += 1
                    if _spent(status):
                        break
                for _ in range(SETTLE_ACTIONS):
                    if _spent(status) or all(
                        max(
                            abs(a - b)
                            for a, b in zip(_joints(state, name), p["end_q"], strict=True)
                        ) < tol
                        for name, p in staging_plans.items()
                    ):
                        break
                    primitives._check_cancelled()
                    state, status = _act(
                        primitives, state, {name: p["end_q"] for name, p in staging_plans.items()}, {}
                    )
                    steps_used += 1
                all_staged = True
                for name, p in staging_plans.items():
                    actual = _pose_of(name, _joints(state, name))
                    above = p["above"]
                    if (np.linalg.norm(actual[:3, 3] - above[:3, 3]) > ARRIVE_M
                            or kin.rotation_error(actual[:3, :3], above[:3, :3]) > ARRIVE_DEG):
                        all_staged = False
                    else:
                        staged[name] = round(float(above[2, 3]), 4)
                if _spent(status) or not all_staged:
                    return _with_episode_note(dict(
                        arm=arm, reached=False, max_joint_error_rad=round(error_of(state), 4),
                        steps_used=steps_used, status="partial",
                        stop_reason=_episode_stop_reason(status) if _spent(status)
                                    else "home_staging_incomplete",
                    ))
    else:
        for name in arms if error > tol else ():
            release = (getattr(primitives, "_release_poses", None) or {}).get(name)
            if release is None:
                continue
            q = _joints(state, name)
            plan = _plan_release_clearance(name, q, _pose_of(name, q), release)
            if plan is None:
                continue
            if plan["why"] is not None:
                return _with_episode_note(dict(
                    arm=arm, reached=False, max_joint_error_rad=round(error_of(state), 4),
                    steps_used=steps_used, stop_reason="release_clearance_required",
                    status="partial" if steps_used else "rejected",
                    note=f"{name}: cannot withdraw from the last release before homing: {plan['why']}",
                ))
            ways = plan["ways"]
            for way in plan["follow"]:
                primitives._check_cancelled()
                state, status = _act(primitives, state, {name: way}, {})
                steps_used += 1
                if _spent(status):
                    break
            for _ in range(SETTLE_ACTIONS):
                if _spent(status) or max(abs(a - b) for a, b in
                        zip(_joints(state, name), ways[-1], strict=True)) < tol:
                    break
                primitives._check_cancelled()
                state, status = _act(primitives, state, {name: ways[-1]}, {})
                steps_used += 1
            actual = _pose_of(name, _joints(state, name))
            if plan["used_up_fallback"]:
                retreated[name] = round(float(actual[2, 3] - plan["pose"][2, 3]), 4)
            else:
                retreated[name] = round(
                    float(np.dot(actual[:3, 3] - plan["pose"][:3, 3], plan["withdrawal"])), 4
                )
            axial_done = (
                float(np.dot(actual[:3, 3] - release[:3, 3], plan["withdrawal"]))
                >= plan["min_axial"]
            )
            up_done = (
                plan["can_clear_up"]
                and float(actual[2, 3] - release[2, 3]) >= RELEASE_WITHDRAW_M - .005
            )
            if _spent(status) or not (axial_done or up_done):
                return _with_episode_note(dict(
                    arm=arm, reached=False, max_joint_error_rad=round(error_of(state), 4),
                    steps_used=steps_used, clearance_retreat_m=retreated,
                    status="partial",
                    stop_reason=_episode_stop_reason(status) if _spent(status)
                                else "release_clearance_incomplete",
                ))
        emergency_direct = False
        if lift and error_of(state) > tol and not _spent(status):
            emergency_direct = _emergency_direct_swing_ok(
                primitives, state, status, start_joints, arm, arms
            )
            if emergency_direct:
                pending_rel = getattr(primitives, "_home_after_release", None)
                if pending_rel is not None:
                    for n in arms:
                        pending_rel.discard(n)

        for name in arms if lift and not emergency_direct and error_of(state) > tol and not _spent(status) else ():
            q = _joints(state, name)
            if max(abs(a - b) for a, b in zip(q, start_joints[name], strict=True)) <= tol:
                continue
            pose = _pose_of(name, q)
            if pose[2, 3] >= HOME_LIFT_BELOW:
                continue
            for dz in (HOME_LIFT_M, HOME_LIFT_M * 2 / 3, HOME_LIFT_M / 3):
                up = pose.copy()
                up[2, 3] += dz
                ways, why = kin.line_path(name, q, up)
                if why is None:
                    for way in _followable(q, ways):
                        primitives._check_cancelled()
                        state, status = _act(primitives, state, {name: way}, {})
                        steps_used += 1
                        if _spent(status):
                            break
                    lifted[name] = round(dz, 3)
                    break
            if _spent(status):
                break
        # After placing an object, a joint return can dip through it even after
        # finger withdrawal. Stage that arm above the origin first. Ordinary home
        # keeps its original lift/joint route: changing every return perturbs later
        # contact motions even when all Cartesian endpoints remain within tolerance.
        for name in arms if lift and not emergency_direct and not _spent(status) else ():
            if name not in (getattr(primitives, "_home_after_release", None) or ()):
                continue
            q = _joints(state, name)
            if max(abs(a - b) for a, b in zip(q, start_joints[name], strict=True)) <= tol:
                continue
            above, ways, why = _plan_home_staging(name, q, start_joints)
            if why is not None:
                if _joint_path_clear(name, q, start_joints[name]):
                    pending_rel = getattr(primitives, "_home_after_release", None)
                    if pending_rel is not None:
                        pending_rel.discard(name)
                    continue
                return _with_episode_note(dict(
                    arm=arm, reached=False, max_joint_error_rad=round(error_of(state), 4),
                    steps_used=steps_used, status="partial" if steps_used else "rejected",
                    stop_reason="home_staging_required",
                    note=f"{name}: cannot return above the origin at the cleared height: {why}",
                ))
            for way in _followable(q, ways):
                primitives._check_cancelled()
                state, status = _act(primitives, state, {name: way}, {})
                steps_used += 1
                if _spent(status):
                    break
            for _ in range(SETTLE_ACTIONS):
                if _spent(status) or max(abs(a - b) for a, b in
                        zip(_joints(state, name), ways[-1], strict=True)) < tol:
                    break
                primitives._check_cancelled()
                state, status = _act(primitives, state, {name: ways[-1]}, {})
                steps_used += 1
            actual = _pose_of(name, _joints(state, name))
            if (_spent(status) or np.linalg.norm(actual[:3, 3] - above[:3, 3]) > ARRIVE_M
                    or kin.rotation_error(actual[:3, :3], above[:3, :3]) > ARRIVE_DEG):
                return _with_episode_note(dict(
                    arm=arm, reached=False, max_joint_error_rad=round(error_of(state), 4),
                    steps_used=steps_used, status="partial",
                    stop_reason=_episode_stop_reason(status) if _spent(status)
                                else "home_staging_incomplete",
                ))
            staged[name] = round(float(above[2, 3]), 4)
    error = error_of(state)
    swing = 0
    while error > tol and swing < max_steps and not _spent(status):
        primitives._check_cancelled()
        state, status = _act(primitives, state, {name: start_joints[name] for name in arms}, {})
        steps_used += 1
        swing += 1
        error = error_of(state)
    out = {
        "arm": arm,
        "reached": error <= tol,
        "max_joint_error_rad": round(error, 4),
        "steps_used": steps_used,
    }
    if error > tol:
        out["stop_reason"] = _episode_stop_reason(status) or "home_action_limit"
        _with_episode_note(out)
    if lifted:
        out["lifted_m"] = lifted
    if retreated:
        out["clearance_retreat_m"] = retreated
    if staged:
        out["staging_height_m"] = staged
    pending = getattr(primitives, "_home_after_release", None)
    if pending is not None:
        for name in arms:
            if max(abs(a - b) for a, b in
                   zip(_joints(state, name), start_joints[name], strict=True)) <= tol:
                pending.discard(name)
    return out


# ---------------------------------------------------------------------------
# perception
# ---------------------------------------------------------------------------


def _on_robot(state: dict[str, Any], points: np.ndarray, radius: float = 0.045) -> np.ndarray:
    """Which world points lie on either arm: within ``radius`` of its links (base to the tips),
    on the rail of its gripper or on one of its fingers, wherever those stand open."""

    hit = np.zeros(len(points), dtype=bool)

    def near(a: np.ndarray, b: np.ndarray, within: float) -> np.ndarray:
        ab = b - a
        n = float(ab @ ab)
        t = np.clip(((points - a) @ ab) / n, 0.0, 1.0) if n > 1e-12 else np.zeros(len(points))
        return np.linalg.norm(points - (a + t[:, None] * ab), axis=1) < within

    for arm in ARMS:
        try:
            q = _joints(state, arm)
        except (KeyError, TypeError, ValueError):
            continue
        if len(q) != 6:
            continue
        fr = kin.frames(arm, q)
        chain = [f[:3, 3] for f in fr]
        chain.append(fr[-1][:3, 3] + fr[-1][:3, 0] * kin.TIP_OFFSET)
        for a, b in zip(chain, chain[1:], strict=False):
            hit |= near(a, b, radius)
        origin, forward, side = fr[-1][:3, 3], fr[-1][:3, 0], fr[-1][:3, 1]
        rail = origin + forward * RAIL_AT_M
        hit |= near(rail - side * RAIL_HALF_M, rail + side * RAIL_HALF_M, RAIL_RADIUS_M)
        opening = min(max(_opening(state, arm), 0.0), 1.0)
        for sign in (1.0, -1.0):
            off = side * sign * (FINGER_CLOSED_M + FINGER_TRAVEL_M * opening)
            hit |= near(
                origin + forward * FINGER_FROM_M + off,
                origin + forward * kin.TIP_OFFSET + off,
                FINGER_RADIUS_M,
            )
    return hit


def _camera(obs: dict[str, Any], camera: str) -> dict[str, Any] | None:
    return (obs.get("vision") or {}).get(camera)


def depth_image(cam: dict[str, Any]) -> np.ndarray | None:
    """A camera's depth along its optical axis, metres (H x W), or None when it has none.

    RoboDojo's simulator gives it as ``depth`` (float metres; RPent's bridge calls the same
    array ``distance_to_image_plane``) or as ``approximate_depth`` (whole millimetres, the
    form its released data has), whichever its configuration switches on.
    """

    for key, scale in (
        ("distance_to_image_plane", 1.0),
        ("depth", 1.0),
        ("approximate_depth", 1e-3),
    ):
        raw = cam.get(key)
        if raw is None:
            continue
        depth = np.asarray(raw)
        scale = 1e-3 if depth.dtype.kind in "iu" else scale  # integers are millimetres
        depth = depth.astype(np.float64) * scale
        return depth[..., 0] if depth.ndim == 3 else depth
    return None


def extrinsic_of(cam: dict[str, Any]) -> Any:
    """A camera's pose in the world (4 x 4): RoboDojo names it ``extrinsic_matrix``,
    XPolicyLab's observation format ``extrinsics_matrix``."""

    pose = cam.get("extrinsic_matrix")
    return cam.get("extrinsics_matrix") if pose is None else pose


def world_points(
    cam: dict[str, Any], rows: np.ndarray, cols: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """World points of pixels through the depth image, and which pixels had a valid depth.

    The same projection as RPent's ``back_project``: Isaac cameras look along -Z and the
    depth (``distance_to_image_plane``) is along the optical axis.
    """

    depth = depth_image(cam)
    if depth is None:
        raise KeyError("no depth image in the observation")
    k = np.asarray(cam["intrinsic_matrix"], dtype=np.float64)
    t = np.asarray(extrinsic_of(cam), dtype=np.float64)
    if not _valid_calibration(k, t):
        raise ValueError(
            "camera calibration must be finite 3x3 K / 4x4 T with positive focal lengths"
        )
    d = depth[rows, cols]
    valid = np.isfinite(d) & (d > 0)
    r, c, d = rows[valid], cols[valid], d[valid]
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    p = np.stack([(c - cx) / fx * d, -(r - cy) / fy * d, -d, np.ones_like(d)])
    return (t @ p)[:3].T, valid


def _cells(xy: np.ndarray, cell: float = FOOTPRINT_CELL_M) -> np.ndarray:
    """One point per occupied grid cell (the mean of the points in it): the footprint with
    the same weight everywhere."""

    _, cell_of, count = np.unique(
        np.floor(xy / cell).astype(np.int64), axis=0, return_inverse=True, return_counts=True
    )
    cell_of = cell_of.reshape(-1)
    sums = np.stack([np.bincount(cell_of, weights=xy[:, i]) for i in (0, 1)], axis=1)
    return sums / count[:, None]


def _footprint(xy: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """A footprint's rectangle: the heading of its long side (degrees from +x, -90 .. 90), its
    length and width, and its centre.

    Every occupied cell counts once, so the answer does not depend on how densely each part
    of the object was seen.  A footprint clearly longer one way lies along its principal
    axes (a T, a hammer, a shoe: their smallest rectangle can sit askew).  A square or a
    circle has no principal axis: there the rectangle of least area over all headings is
    taken, which finds the sides of a square.
    """

    cells = _cells(xy)
    trim = [FOOTPRINT_TRIM, 100.0 - FOOTPRINT_TRIM]

    def extents(deg: float) -> tuple[float, float, float, float, float, np.ndarray, np.ndarray]:
        a = math.radians(deg)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-u[1], u[0]])
        (ul, uh), (vl, vh) = np.percentile(cells @ u, trim), np.percentile(cells @ v, trim)
        return float((uh - ul) * (vh - vl)), ul, uh, vl, vh, u, v

    spread, axes = np.linalg.eigh(np.cov((cells - cells.mean(axis=0)).T))
    if spread[1] >= LONG_FOOTPRINT * max(float(spread[0]), 1e-12):
        heading = math.degrees(math.atan2(axes[1, 1], axes[0, 1]))
    else:
        coarse = min(np.arange(0.0, 90.0, 2.0), key=lambda d: extents(d)[0])
        heading = min(np.arange(coarse - 2.0, coarse + 2.01, 0.25), key=lambda d: extents(d)[0])
    _, ul, uh, vl, vh, u, v = extents(heading)
    centre = u * (ul + uh) / 2 + v * (vl + vh) / 2
    length, width = uh - ul, vh - vl
    if width > length:
        length, width, heading = width, length, heading + 90.0
    return (heading + 90.0) % 180.0 - 90.0, float(length), float(width), centre


def _far_side(pts: np.ndarray) -> np.ndarray:
    """Footprint points (N x 2) of what the camera cannot see of a round object.

    A camera sees the near half of an upright bottle, cup or doll, so its visible points end
    at the middle and their footprint sits towards the camera: against the scenes' true poses
    the centre of an upright bottle was 6 to 14 mm off and its far edge up to 2 cm short.
    Each horizontal slice whose visible points lie on a circular arc is completed to the full
    circle, provided the circles of the object share one upright axis.  Flat-sided objects are
    left alone: their slices are not arcs, and their tops, which the camera does see, cover
    them.  So is a rounded body that is not round about an upright axis.
    """

    circles = []
    for low in np.arange(kin.TABLE_Z + 0.004, float(pts[:, 2].max()), SLICE_M):
        xy = pts[(pts[:, 2] >= low) & (pts[:, 2] < low + SLICE_M), :2]
        if len(xy) < 15:
            continue
        # algebraic circle fit: |p|^2 = 2 c.p + (r^2 - |c|^2)
        sol, *_ = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], (xy**2).sum(axis=1), rcond=None)
        centre = sol[:2]
        radius = math.sqrt(max(float(sol[2] + centre @ centre), 0.0))
        if not ROUND_MIN_RADIUS_M <= radius <= ROUND_MAX_RADIUS_M:
            continue
        rms = float(np.sqrt(((np.linalg.norm(xy - centre, axis=1) - radius) ** 2).mean()))
        angles = np.sort(np.arctan2(xy[:, 1] - centre[1], xy[:, 0] - centre[0]))
        gaps = np.diff(np.r_[angles, angles[0] + 2 * math.pi])
        arc = 360.0 - math.degrees(float(gaps.max()))  # what the points cover of the circle
        if rms <= ROUND_FIT * radius and arc >= ROUND_MIN_ARC_DEG:
            circles.append((centre, radius))
    if len(circles) >= 3:
        # The slices of a round object share an axis: a circle off it is a misfit.  And when no
        # more than half of them share one, the object is not round about an upright axis: the
        # body of a piggy bank lying on its feet gave four circles, two of them alike, and the
        # two put 2 cm on its width.
        axis = np.median(np.array([c for c, _ in circles]), axis=0)
        alike = [(c, r) for c, r in circles if np.linalg.norm(c - axis) <= ROUND_AXIS_M]
        circles = alike if 2 * len(alike) > len(circles) else []
    turn = np.linspace(0.0, 2 * math.pi, 90, endpoint=False)
    ring = np.c_[np.cos(turn), np.sin(turn)]
    return np.vstack([c + r * ring for c, r in circles]) if circles else np.zeros((0, 2))


def object_geometry(points: np.ndarray) -> dict[str, Any] | None:
    """Extent, heading and heights of an object from its visible surface points (N x 3)."""

    pts = points[points[:, 2] > kin.TABLE_Z + 0.004]  # the table seen through gaps in the mask
    if len(pts) < 12:
        return None
    med = np.median(pts[:, :2], axis=0)
    spread = np.median(np.linalg.norm(pts[:, :2] - med, axis=1))
    keep = np.linalg.norm(pts[:, :2] - med, axis=1) <= max(4.0 * spread, 0.03)
    pts = pts[keep]  # pixels of other things at the mask's edge
    top = float(np.percentile(pts[:, 2], 97))
    low = float(pts[:, 2].min())
    standing = pts[pts[:, 2] > low + FOOT_M] if top - low > FOOT_MIN_HEIGHT_M else pts
    heading, length, width, mid = _footprint(np.vstack([standing[:, :2], _far_side(pts)]))
    across_heading = (heading + 180.0) % 180.0 - 90.0
    return {
        "center_xyz": [
            round(float(mid[0]), 4),
            round(float(mid[1]), 4),
            round((top + kin.TABLE_Z) / 2, 4),
        ],
        "top_z": round(top, 4),
        "height_m": round(top - kin.TABLE_Z, 4),
        "length_m": round(length, 4),
        "width_m": round(width, 4),
        "long_axis_deg": round(heading, 1),
        # pointing straight down, this yaw closes the fingers across the narrow side
        "grasp_yaw": round(across_heading, 1),
        "points": int(len(pts)),
    }


# ---------------------------------------------------------------------------
# perception without a depth image (RoboDojo's evaluation client sends none by default)
# ---------------------------------------------------------------------------

_WRISTS = {"cam_left_wrist": "left", "cam_right_wrist": "right"}


def colour_only(primitives: Any, cam: dict[str, Any] | None = None) -> bool:
    """Whether perception works from colour images alone.

    Always when the host says so (``primitives.colour_only``, which the host for RoboDojo's
    own evaluation client sets), and whenever the observation simply carries no depth image.
    """

    if getattr(primitives, "colour_only", False):
        return True
    if cam is None:
        return False
    return depth_image(cam) is None


def _shown(obs: dict[str, Any]) -> dict[str, Any]:
    """The robot state an observation's pictures show.

    RoboDojo's evaluation client before its commit 6e3190f hands out each picture one
    observation late: the state is the robot's now, the pictures are of the state before the
    last action (measured in that client: a wrist camera's picture fits the previous
    end-effector pose to a millimetre and the current one not at all while the arm moves).  A
    host that knows this puts the state the pictures belong to under ``image_state``; without
    it they are taken to be current.
    """

    shown = obs.get("image_state")
    return shown if isinstance(shown, dict) and shown else (obs.get("state") or {})


def _view(camera: str, state: dict[str, Any]) -> sight.View | None:
    """A camera's pose from the state alone: the head camera is fixed, a wrist camera rides on
    its arm's end-effector link."""

    if camera == "cam_head":
        return sight.head_view()
    arm = _WRISTS.get(camera)
    pose = state.get(f"{arm}_ee_pose") if arm else None
    if pose is None:
        return None
    return sight.wrist_view([float(v) for v in np.ravel(pose)[:7]])


def _snapshot_bound(primitives: Any) -> bool:
    return isinstance(getattr(primitives, "_snapshot_context", None), dict)


def _valid_calibration(k: np.ndarray, t: np.ndarray) -> bool:
    return bool(
        k.shape == (3, 3)
        and t.shape == (4, 4)
        and np.isfinite(k).all()
        and np.isfinite(t).all()
        and k[0, 0] > 0
        and k[1, 1] > 0
    )


def _perception_view(
    primitives: Any, obs: dict[str, Any], camera: str
) -> sight.View | None:
    """Use the frozen camera calibration; legacy callers retain their model calibration."""

    cam = _camera(obs, camera) or {}
    if _snapshot_bound(primitives):
        intrinsic, extrinsic = cam.get("intrinsic_matrix"), extrinsic_of(cam)
        if intrinsic is not None or extrinsic is not None:
            try:
                k, t = np.asarray(intrinsic, dtype=float), np.asarray(extrinsic, dtype=float)
            except (TypeError, ValueError):
                return None
            color = cam.get("color")
            shape = np.asarray(color).shape[:2] if color is not None else sight.IMAGE_SHAPE
            if len(shape) != 2 or not _valid_calibration(k, t):
                return None  # present but invalid calibration must not silently become a model
            return sight.View(k, t, shape)
    return _view(camera, _shown(obs))


def _geometry_provenance(
    primitives: Any,
    obs: dict[str, Any],
    camera: str,
    method: str,
    seen: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Describe the actual numerical basis, independently of the host's source references."""

    seen = seen or {}
    cameras = list(dict.fromkeys([camera, *seen.get("used_cameras", [])]))
    depth = method.startswith("depth_")
    calibration = {}
    for name in cameras:
        cam = _camera(obs, name) or {}
        packet_calibration = (
            cam.get("intrinsic_matrix") is not None or extrinsic_of(cam) is not None
        )
        calibration[name] = (
            "observation_camera_matrices"
            if depth or (_snapshot_bound(primitives) and packet_calibration)
            else "robodojo_camera_model_from_image_state"
        )
    out: dict[str, Any] = {
        "method": method,
        "basis": "depth_image" if depth else "inferred_rgb",
        "world_frame": "robodojo_world",
        "length_unit": "metre",
        "used_cameras": cameras,
        "calibration_basis": calibration,
        "assumptions": ["pinhole_camera_optical_axis_minus_z"],
    }
    if method != "depth_back_projection":
        out["table_z_m"] = kin.TABLE_Z
        out["assumptions"].append("support_plane_at_table_z")
    if not depth:
        out["depth_is_measured"] = False
        out["prior_scope"] = "same_snapshot" if _snapshot_bound(primitives) else "legacy_history"
        out["agreement_view_count"] = int(seen.get("views", 1))
        out["height_prior_used"] = bool(seen.get("remembered", False))
        if method != "ray_table_intersection":
            out["assumptions"].append("mask_fitted_to_upright_prism_or_hanging_solid")
        else:
            out["assumptions"].append("pixel_surface_assumed_to_be_table")
        if "kind" in seen:
            out["shape_model"] = seen["kind"]
        if "match" in seen:
            out["multiview_match"] = seen["match"]
        if seen.get("guess") or seen.get("hidden"):
            out["uncertainty_note"] = seen.get("guess") or seen["hidden"]
    return out


def _scene_key(primitives: Any, obs: dict[str, Any]) -> str:
    """Identity includes every pixel, calibration and image-time state, not just arm motion."""

    digest = hashlib.sha256()

    def add(value: Any) -> None:
        if isinstance(value, dict):
            digest.update(b"{")
            for name in sorted(value):
                add(str(name))
                add(value[name])
            digest.update(b"}")
        elif isinstance(value, (list, tuple)):
            digest.update(b"[")
            for item in value:
                add(item)
            digest.update(b"]")
        elif isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            add((str(array.dtype), array.shape))
            digest.update(array.tobytes())
        else:
            digest.update(repr(value).encode("utf-8"))
            digest.update(b";")

    context = getattr(primitives, "_snapshot_context", None) or {}
    add({name: context.get(name) for name in ("session_id", "observation_id", "source_id")})
    add(obs.get("codeaspolicy_observation"))
    add(_shown(obs))
    add(obs.get("vision") or {})
    return digest.hexdigest()


def _scene(primitives: Any, obs: dict[str, Any]) -> dict[str, Any]:
    """What has been measured in the images of this observation (kept until they change)."""

    key = _scene_key(primitives, obs)
    scene = getattr(primitives, "_scene", None)
    if not isinstance(scene, dict) or scene.get("key") != key:
        scene = {"key": key, "regions": []}
        try:
            primitives._scene = scene
        except AttributeError:
            pass
    return scene


def _heights(primitives: Any) -> dict[str, tuple[float, str, float | None]]:
    known = getattr(primitives, "_measured_heights", None)
    if known is None:
        known = {}
        try:
            primitives._measured_heights = known
        except AttributeError:
            pass
    return known


def _height_prior(
    primitives: Any, obs: dict[str, Any]
) -> dict[str, tuple[float, str, float | None]]:
    # A frozen historical lookup must neither consume nor overwrite measurements from another
    # capture. Within one snapshot repeated tools may reuse the same measured geometry.
    if _snapshot_bound(primitives):
        return _scene(primitives, obs).setdefault("heights", {})
    return _heights(primitives)


def _behind_robot(mask: np.ndarray, outline: np.ndarray) -> bool:
    """Whether the robot's outline runs along the mask's edge: it then hides part of the object."""

    grown = mask.copy()
    for _ in range(RIM_PX):
        wider = grown.copy()
        wider[1:] |= grown[:-1]
        wider[:-1] |= grown[1:]
        wider[:, 1:] |= grown[:, :-1]
        wider[:, :-1] |= grown[:, 1:]
        grown = wider
    rim = grown & ~mask
    return bool(rim.any()) and float(outline[rim].mean()) >= HIDDEN_RIM_SHARE


def _measure_in_colour(
    primitives: Any,
    obs: dict[str, Any],
    camera: str,
    mask: np.ndarray,
    text_prompt: str | None,
    min_score: float,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """An object's geometry from its mask in ``camera`` and whatever the other cameras show of it.

    The other cameras are asked for the object twice: by the same words, and by the pixels
    where points of the first mask's rays fall in their image (:func:`.robodojo_sight.seeds`);
    :func:`.robodojo_sight.measure` takes of those masks the one that is the same object.
    Returns the geometry (``object_geometry`` of the surface points) and what was seen.
    """

    state = _shown(obs)
    vision = obs.get("vision") or {}
    seen: dict[str, Any] = {"views": 1, "used_cameras": [camera]}
    view = _perception_view(primitives, obs, camera)
    if view is None:
        return None, seen
    first = sight.Sight(view, mask)
    sam3 = getattr(primitives, "sam3_client", None)
    others = []
    spots = sight.seeds(first)
    for name in vision:
        if name == camera or sam3 is None:
            continue
        other = _perception_view(primitives, obs, name)
        color = (vision[name] or {}).get("color")
        if other is None or color is None:
            continue
        seen["used_cameras"].append(name)
        robot = sight.robot_pixels(other, state, own=_WRISTS.get(name))
        masks = []
        if text_prompt:
            res = sam3.segment(color, text_prompt=text_prompt, min_score=min_score)
            if res.found:
                masks.append(np.asarray(res.mask, dtype=bool))
        tried: list[tuple[int, int]] = []
        if len(spots):
            r, c, depth = other.project(spots)
            for ri, ci, di in zip(r, c, depth, strict=True):
                at = (int(round(float(ri))), int(round(float(ci))))
                inside = 0 <= at[0] < other.shape[0] and 0 <= at[1] < other.shape[1]
                if di <= 0.02 or not inside or robot[at]:
                    continue
                if any(abs(at[0] - a) + abs(at[1] - b) < SEED_APART_PX for a, b in tried):
                    continue
                if any(m[at] for m in masks):
                    continue  # the mask there is already a candidate
                tried.append(at)
                res = sam3.segment(color, point=[at[0], at[1]], min_score=min_score)
                if res.found:
                    masks.append(np.asarray(res.mask, dtype=bool))
        if masks:
            others.append([sight.Sight(other, m, robot) for m in masks])
    key = " ".join(str(text_prompt or "").lower().split())
    known = _height_prior(primitives, obs).get(key) if key else None
    res = sight.measure(first, others, known=known)
    if res is None:
        return None, seen
    seen["views"] = int(res["views"])
    seen.update({name: res.get(name) for name in ("remembered", "kind", "match")})
    if res["views"] == 1 and not res.get("remembered"):
        # one camera, nothing to check it against: has the robot got in front of the object?
        outline = sight.robot_pixels(view, state, own=_WRISTS.get(camera), scale=1.0, between=False)
        if _behind_robot(np.asarray(mask, dtype=bool), outline):
            if res.get("outgrown"):
                # two cameras measured it taller than what shows now: the rest is behind the arm
                seen["hidden"] = (
                    "the robot's arm hides part of it now (move the arm away and locate again)"
                )
                return None, seen
            seen["guess"] = (
                "one camera sees it and the robot's arm is in front of part of it: its size and "
                "place may be off (move the arm away and locate again)"
            )
    if res["views"] >= 2:
        rough = res["match"] is not None and res["match"] < ROUGH_MATCH
        if key and not rough:
            # only what the cameras agreed on well is kept: a rough reading (an object in the
            # gripper read as a column down to the table) would spoil every later one
            _height_prior(primitives, obs)[key] = (
                float(res["height_m"]), str(res["kind"]), res["match"]
            )
        if rough:
            seen["guess"] = (
                "the cameras agree only roughly: its height may be centimetres off "
                "(locate it again from above before a grasp)"
            )
    elif res.get("remembered"):
        seen["guess"] = "its height as measured before"
    elif not seen.get("guess"):
        seen["guess"] = (
            "one camera sees it: its height is a guess (locate it again from above before a grasp)"
        )
    points = np.asarray(res["points"], dtype=np.float64)
    _scene(primitives, obs)["regions"].append(
        {
            "camera": camera,
            "rows": res["rows"],
            "cols": res["cols"],
            "points": points,
            "seen": seen,
        }
    )
    return object_geometry(points), seen


def probe(primitives: Any, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
    """The world point a pixel shows, without a depth image.

    The object under the pixel is segmented from that pixel and measured as ``locate`` measures
    one; the answer is where the pixel's ray meets it.  A pixel on nothing that stands out
    (the table, or something too flat to measure) is where its ray meets the table.
    """

    return _probe_at_observation(primitives, _obs(primitives), row, col, camera)


def _probe_at_observation(
    primitives: Any, obs: dict[str, Any], row: int, col: int, camera: str
) -> dict[str, Any]:
    """Resolve every mask and ray against the same packet selected by the caller."""

    cam = _camera(obs, camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    color = cam.get("color")
    if color is None:
        return {"error": "camera color image missing"}
    view = _perception_view(primitives, obs, camera)
    if view is None:
        return {"error": f"no valid calibration or camera pose for {camera!r}"}
    row, col = int(row), int(col)
    if not (0 <= row < view.shape[0] and 0 <= col < view.shape[1]):
        return {
            "error": f"pixel [{row}, {col}] is outside the {view.shape[0]} x {view.shape[1]} image"
        }

    def answer(
        xyz: np.ndarray, surface: str, seen: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        depth = float(-((xyz - view.pos) @ view.rot)[2])
        out = {
            "camera": camera,
            "pixel": [row, col],
            "world_xyz": [round(float(v), 4) for v in xyz],
            "depth_m": round(depth, 4),
            "surface": surface,
        }
        if _snapshot_bound(primitives):
            out["geometry_provenance"] = _geometry_provenance(
                primitives,
                obs,
                camera,
                "ray_table_intersection" if surface == "table" else "rgb_inferred_surface",
                seen,
            )
        return out

    def on_table(seen: dict[str, Any] | None = None) -> dict[str, Any]:
        xy, ok = view.on_plane(np.array([row]), np.array([col]), kin.TABLE_Z)
        x, y = float(xy[0, 0]), float(xy[0, 1])
        on = kin.TABLE_X[0] - 0.01 <= x <= kin.TABLE_X[1] + 0.01
        on = on and kin.TABLE_Y[0] - 0.01 <= y <= kin.TABLE_Y[1] + 0.01
        if not ok[0] or not on:
            return {"error": "the pixel looks past the table: there is no depth image to say where"}
        return answer(np.array([x, y, kin.TABLE_Z]), "table", seen)

    def in_region(region: dict[str, Any]) -> dict[str, Any] | None:
        if region["camera"] != camera or len(region["rows"]) == 0:
            return None
        gap = (region["rows"] - row) ** 2 + (region["cols"] - col) ** 2
        i = int(np.argmin(gap))
        if gap[i] > PROBE_REACH_PX**2:
            return None
        if gap[i] == 0:
            return answer(region["points"][i], "object", region.get("seen"))
        # between measured pixels: this pixel's own ray, as far out as its neighbour's point
        d = view.rays(np.array([row]), np.array([col]))[0]
        depth = float(-((region["points"][i] - view.pos) @ view.rot)[2])
        return answer(view.pos + d * depth, "object", region.get("seen"))

    scene = _scene(primitives, obs)
    for region in scene["regions"]:
        hit = in_region(region)
        if hit is not None:
            return hit
    for flat in scene.get("flat", ()):
        if flat["camera"] == camera and flat["mask"][row, col]:
            return on_table(flat.get("seen"))
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        return on_table()
    res = sam3.segment(color, point=[row, col], min_score=0.0)
    mask = np.asarray(res.mask, dtype=bool) if res.found else None
    if mask is None or not mask[row, col] or mask.sum() > PROBE_TABLE_SHARE * mask.size:
        if mask is not None and mask[row, col]:
            scene.setdefault("flat", []).append({"camera": camera, "mask": mask})
        return on_table()
    geo, seen = _measure_in_colour(primitives, obs, camera, mask, None, 0.0)
    if geo is not None:
        hit = in_region(scene["regions"][-1])
        if hit is not None:
            return hit
    scene.setdefault("flat", []).append({"camera": camera, "mask": mask, "seen": seen})
    return on_table(seen)


probe._readonly = True  # type: ignore[attr-defined]


def back_project(primitives: Any, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
    """The world point a pixel shows: through the depth image where there is one.

    With depth it is RPent's ``back_project`` (the same projection, the same answer and the
    same errors), for a host that runs without RPent; without depth it is :func:`probe`.
    """

    obs = _obs(primitives)
    cam = _camera(obs, camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    if colour_only(primitives, cam):
        return _probe_at_observation(primitives, obs, row, col, camera)
    depth = depth_image(cam)
    try:
        k = np.asarray(cam.get("intrinsic_matrix"), dtype=np.float64)
        t = np.asarray(extrinsic_of(cam), dtype=np.float64)
    except (TypeError, ValueError):
        return {"error": "calibration missing/invalid"}
    if not _valid_calibration(k, t):
        return {"error": f"calibration missing/invalid: K={k.shape} T={t.shape}"}
    h, w = int(depth.shape[0]), int(depth.shape[1])
    row, col = int(row), int(col)
    if not (0 <= row < h and 0 <= col < w):
        return {"error": f"pixel out of range: row 0..{h - 1}, col 0..{w - 1}"}
    d = float(depth[row, col])
    if not math.isfinite(d) or d <= 0:
        return {"error": f"invalid depth at pixel: {d}"}
    points, _valid = world_points(cam, np.array([row]), np.array([col]))
    out = {
        "camera": camera,
        "pixel": [row, col],
        "depth_m": round(d, 4),
        "world_xyz": [round(float(v), 4) for v in points[0]],
    }
    if _snapshot_bound(primitives):
        out["geometry_provenance"] = _geometry_provenance(
            primitives, obs, camera, "depth_back_projection"
        )
    return out


back_project._readonly = True  # type: ignore[attr-defined]


def locate(
    primitives: Any,
    text_prompt: str,
    camera: str = "cam_head",
    min_score: float = 0.2,
) -> dict[str, Any]:
    """Segment an object by text and measure it in 3D from the depth image."""

    if not isinstance(text_prompt, str) or not text_prompt.strip():
        return {"error": "text_prompt must be a non-empty string"}
    obs = _obs(primitives)
    cam = _camera(obs, camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    color = cam.get("color")
    if color is None:
        return {"error": "camera color image missing"}
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        return {"error": "sam3_client not configured"}
    res = sam3.segment(color, text_prompt=text_prompt, min_score=float(min_score))
    if not res.found:
        return {"camera": camera, "found": False, "text_prompt": text_prompt}
    mask = np.asarray(res.mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    out: dict[str, Any] = {
        "camera": camera,
        "found": True,
        "text_prompt": text_prompt,
        "score": round(float(res.score), 3),
        "area_px": int(mask.sum()),
        "centroid_rc": [int(rows.mean()), int(cols.mean())] if len(rows) else None,
    }
    if _snapshot_bound(primitives):
        out["geometry_provenance"] = _geometry_provenance(
            primitives,
            obs,
            camera,
            "rgb_shape_inference" if colour_only(primitives, cam) else "depth_mask_geometry",
        )
    if colour_only(primitives, cam):
        view = _perception_view(primitives, obs, camera)
        if view is not None:
            outline = sight.robot_pixels(
                view, _shown(obs), own=_WRISTS.get(camera), scale=1.0, between=False
            )
            share = float(outline[mask].mean()) if mask.any() else 0.0
            if share > 0:
                out["robot_px_fraction"] = round(share, 3)
            if share >= ROBOT_MASK_SHARE and float(res.score) < ROBOT_MASK_SCORE:
                out["views"] = 1
                out["geometry_error"] = "the mask lies on the robot's own arm or gripper"
                return out
        geo, seen = _measure_in_colour(primitives, obs, camera, mask, text_prompt, float(min_score))
        if _snapshot_bound(primitives):
            out["geometry_provenance"] = _geometry_provenance(
                primitives, obs, camera, "rgb_shape_inference", seen
            )
        out["views"] = seen["views"]
        if seen.get("guess"):
            out["height_guess"] = seen["guess"]
        if geo is None:
            out["geometry_error"] = (
                seen.get("hidden") or "too little of it above the table (flat, far or hidden)"
            )
            return out
        x, y = float(geo["center_xyz"][0]), float(geo["center_xyz"][1])
        if not (
            kin.TABLE_X[0] - OFF_TABLE_M <= x <= kin.TABLE_X[1] + OFF_TABLE_M
            and kin.TABLE_Y[0] - OFF_TABLE_M <= y <= kin.TABLE_Y[1] + OFF_TABLE_M
        ):
            out["geometry_error"] = "what the mask shows is not on the table"
            return out
        out.update(geo)
        return out
    try:
        points, _valid = world_points(cam, rows, cols)
    except Exception as exc:  # noqa: BLE001 - a missing depth image is a result, not a crash
        out["geometry_error"] = f"no depth: {exc}"
        return out
    on_robot = _on_robot(_shown(obs), points)
    if on_robot.any():
        out["robot_px_fraction"] = round(float(on_robot.mean()), 3)
        points = points[~on_robot]
    geo = object_geometry(points)
    if geo is None:
        out["geometry_error"] = (
            "the mask lies on the robot's own arm or gripper"
            if out.get("robot_px_fraction", 0) > 0.5
            else "too few points above the table (flat, far or hidden)"
        )
        return out
    out.update(geo)
    return out


#: Changes nothing in the scene: RPent's toolkit records no step after it (its ``readonly``).
locate._readonly = True  # type: ignore[attr-defined]


def preview_move_pose(primitives, start_joints, **kwargs):
    """Plan/validate the same route as move_pose, without dispatch or gripper changes."""
    result = move_pose(primitives, start_joints, **kwargs, preview=True)
    status = primitives.env.get_status()
    result.update(preview=True, replan_before_dispatch=True,
                  remaining_episode_steps=status.get("step_limit", 10000) - status.get("step", 0))
    result.setdefault("accepted", False)
    return result


preview_move_pose._readonly = True


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------

_ARM = {"type": "string", "enum": list(ARMS)}
SPECS: dict[str, dict[str, Any]] = {
    "move_pose": {
        "name": "move_pose",
        "description": "Move an arm's grasp point to a position and orientation (degrees) with "
        "the host's IK; angles left out keep their current value.",
        "input_schema": {
            "type": "object",
            "properties": {
                "xyz": {"type": "array", "items": {"type": "number"}},
                "arm": _ARM,
                "gripper": {"type": "number"},
                "pitch": {"type": "number"},
                "yaw": {"type": "number"},
                "roll": {"type": "number"},
                "path": {"type": "string", "enum": ["auto", "line", "joint"]},
                "motion": MOTION_SCHEMA,
            },
            "required": ["xyz"],
        },
    },
    "grip": {
        "name": "grip",
        "description": "Close (1) or open (-1) one or both grippers and report what they hold.",
        "input_schema": {
            "type": "object",
            "properties": {
                "arm": {"type": "string", "enum": [*ARMS, "both"]},
                "gripper": {"type": ["number", "null"]},
                "opening": {"type": ["number", "null"]},
                "left": {"type": ["object", "number", "null"]},
                "right": {"type": ["object", "number", "null"]},
            },
            "required": [],
        },
    },
    "locate": {
        "name": "locate",
        "description": "Segment an object by text and measure its extent, heading and height.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text_prompt": {"type": "string"},
                "camera": {"type": "string"},
                "min_score": {"type": "number"},
            },
            "required": ["text_prompt"],
        },
    },
    "back_project": {
        "name": "back_project",
        "description": "The world point a pixel shows: on the object under it, else on the table.",
        "input_schema": {
            "type": "object",
            "properties": {
                "row": {"type": "integer"},
                "col": {"type": "integer"},
                "camera": {"type": "string"},
            },
            "required": ["row", "col"],
        },
    },
    "home": {
        "name": "home",
        "description": "Return one arm or both to the joint angles the episode started with; "
        "optionally opens grippers first when open_gripper=True.",
        "input_schema": {
            "type": "object",
            "properties": {
                "arm": {"type": "string", "enum": [*ARMS, "both"]},
                "open_gripper": {"type": "boolean"},
            },
            "required": [],
        },
    },
    "wait": {
        "name": "wait",
        "description": "Hold current arm poses and grippers for up to steps native actions, "
        "optionally stopping early once camera stays still for still_steps.",
        "input_schema": {
            "type": "object",
            "properties": {
                "steps": {"type": "integer"},
                "until_scene_still": {"type": "boolean"},
                "min_steps": {"type": "integer"},
                "still_steps": {"type": "integer"},
                "pixel_tol": {"type": "number"},
                "roi": {"type": ["array", "null"], "items": {"type": "integer"}},
                "camera": {"type": "string"},
                "reserve_steps": {"type": "integer"},
            },
            "required": [],
        },
    },
}


SPECS["preview_move_pose"] = dict(SPECS["move_pose"], name="preview_move_pose",
    description="Read-only trajectory validation, timing and native-step estimate; never moves.")
SPECS["move_pose_both"] = {
    "name": "move_pose_both",
    "description": "Move both arms together on one native action clock with per-arm IK, "
    "table clearance, and 3D inter-arm envelope checks.",
    "input_schema": {
        "type": "object",
        "properties": {
            "left": {"type": ["object", "null"]},
            "right": {"type": ["object", "null"]},
            "keep_relative": {"type": "boolean"},
        },
        "required": [],
    },
}
SPECS["preview_move_pose_both"] = dict(
    SPECS["move_pose_both"],
    name="preview_move_pose_both",
    description="Read-only dual-arm trajectory validation, timing and native-step estimate; never moves.",
)


def register(toolkit: Any) -> None:
    """Add this module's tools to a freshly booted RoboDojo toolkit.

    The joint angles of ``home`` are read here: boot leaves both arms at their origin.  RPent's
    toolkit records a step after every handler except ``locate`` (marked read-only; RPent
    looks through the ``partial``).
    """

    primitives = toolkit._primitives
    state = primitives.env.get_obs().get("state", {})
    start = {arm: _joints(state, arm) for arm in ARMS}
    handlers = {
        "move_pose": partial(move_pose, primitives, start),
        "preview_move_pose": partial(preview_move_pose, primitives, start),
        "move_pose_both": partial(move_pose_both, primitives, start),
        "preview_move_pose_both": partial(preview_move_pose_both, primitives, start),
        "grip": partial(grip, primitives),
        "locate": partial(locate, primitives),
        "home": partial(home, primitives, start),
        "wait": partial(wait, primitives),
    }
    for name, handler in handlers.items():
        toolkit.add_tool(name, SPECS[name], handler)
    from .robodojo_coordination import register as register_coordination

    register_coordination(toolkit)
    from .robodojo_grasp import SPECS as grasp_specs
    from .robodojo_grasp import handlers as grasp_handlers

    for name, handler in grasp_handlers(primitives, start).items():
        toolkit.add_tool(name, grasp_specs[name], handler)
    from .robodojo_visual_delta import SPECS as delta_specs
    from .robodojo_visual_delta import handlers as delta_handlers

    # Guarded compact nudges, delta_grasp, feature alignment (with previews) and visual-delta loop.
    for name, handler in delta_handlers(primitives, start).items():
        toolkit.add_tool(name, delta_specs[name], handler)


__all__ = [
    "GENTLE_MOTION",
    "GRIP_SPAN_M",
    "GRIP_ZERO_M",
    "HOLD_COLLAPSE_FROM_OPENING",
    "HOLD_MIN_OPENING",
    "HOLD_THIN_DROP_FLOOR",
    "HOME_MAX_ACTIONS",
    "HOME_TOL_RAD",
    "SPECS",
    "back_project",
    "colour_only",
    "depth_image",
    "extrinsic_of",
    "grip",
    "home",
    "locate",
    "move_pose",
    "move_pose_both",
    "object_geometry",
    "preview_move_pose_both",
    "probe",
    "register",
    "retained_closure",
    "wait",
    "world_points",
]
