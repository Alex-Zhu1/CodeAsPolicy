"""Unit tests for MCP JPEG image transport guard and the Slim Orthogonal API."""

from __future__ import annotations

import base64
import io
import json
import re

import numpy as np
import pytest
from PIL import Image

from codeaspolicy import TaskCard, api_reference, get_adapter, knowledge_text, render_prompt
from codeaspolicy.arms import MAX_MCP_RESULT_BYTES, ArmResult, ArmToolkit
from codeaspolicy.play import build_prompt
from codeaspolicy.robodojo import Blocked, Dropped, Move, NotExecuted, WorldSpot
from tests.test_robodojo_trajectory import station


def _noisy_png_bytes(width: int = 640, height: int = 480, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_arm_result_transcodes_png_to_jpeg_and_stays_under_mcp_budget():
    # 4 textured 640x480 PNGs are > 3.5 MB as lossless PNG base64 (well above Codex's 1 MiB cliff).
    raw_pngs = [_noisy_png_bytes(640, 480, seed=i) for i in range(4)]
    assert sum(len(p) for p in raw_pngs) > 2_000_000

    res = ArmResult({"cell": 1, "stdout": "ok\n", "stderr": ""}, images=raw_pngs)
    blocks = res.content_blocks
    assert blocks[0]["type"] == "text"
    img_blocks = blocks[1:]
    assert len(img_blocks) == 4
    total_wire = len(json.dumps(blocks))
    assert total_wire < MAX_MCP_RESULT_BYTES, f"wire size {total_wire} exceeded {MAX_MCP_RESULT_BYTES}"
    for b in img_blocks:
        assert b["source"]["media_type"] == "image/jpeg"
        decoded = base64.b64decode(b["source"]["data"])
        assert decoded.startswith(b"\xff\xd8\xff")

    # Even 8 large 960x720 noisy images stay strictly below MAX_MCP_RESULT_BYTES (768 KiB).
    eight_huge = [_noisy_png_bytes(960, 720, seed=10 + i) for i in range(8)]
    blocks_8 = ArmResult({"cell": 2, "stdout": "many\n"}, images=eight_huge).content_blocks
    assert len(json.dumps(blocks_8)) < MAX_MCP_RESULT_BYTES

    # Non-image synthetic unit-test bytes fall back cleanly without crashing.
    synth = ArmResult({"cell": 3}, images=[b"png"]).content_blocks
    assert synth[1]["source"]["media_type"] == "image/png"
    assert base64.b64decode(synth[1]["source"]["data"]) == b"png"


def test_slim_api_surface_prunes_ceremony_and_cuts_prompt_size(monkeypatch):
    monkeypatch.delenv("CODEASPOLICY_API_PROFILE", raising=False)
    card = TaskCard(
        suite="arx_x5",
        task="store_tools_in_toolbox",
        seed=0,
        task_language="Place each tool into its matching position in the toolbox, then reset the robot arm.",
        object_names=[],
        robot="robodojo_xpl_rgb",
        max_env_steps=900,
    )
    cls = get_adapter("robodojo_xpl_rgb").robot_cls

    intent_prompt = build_prompt(
        "cells", card, budget_s=5400, max_programs=None, primitives="no-sam", api_profile="intent"
    )
    slim_prompt = build_prompt(
        "cells", card, budget_s=5400, max_programs=None, primitives="no-sam", api_profile="slim"
    )
    slim_ref = api_reference(cls, primitives="no-sam", api_profile="slim")
    slim_know = knowledge_text("robodojo_xpl_rgb", primitives="no-sam", api_profile="slim")
    bundle = render_prompt(card, budget_s=5400, primitives="no-sam", api_profile="slim")

    assert len(slim_ref) < 9_000, f"slim_ref too big: {len(slim_ref)}"
    assert len(slim_prompt) < len(intent_prompt) - 20_000, (
        f"expected >20k savings: slim={len(slim_prompt)} vs intent={len(intent_prompt)}"
    )
    assert "Nothing reports" not in slim_prompt
    assert "Nothing reports" not in bundle.system

    exposed = re.findall(r"^robo\.([a-zA-Z0-9_]+)", slim_ref, flags=re.M)
    assert set(exposed) == {
        "task",
        "state",
        "image",
        "camera",
        "look",
        "to_world",
        "to_pixel",
        "stereo_elevation",
        "match_cavities",
        "goto",
        "gripper",
        "home",
        "wait",
    }
    for hidden in (
        "execute_motion",
        "resume_motion",
        "motion_status",
        "snapshot",
        "require_current",
        "perception_is_current",
        "action_receipt",
        "reconcile",
        "ik",
        "ik_both",
        "fk",
        "pose_from_axes",
        "nudge",
        "delta_grasp",
        "align_feature",
        "show",
        "crop_grid",
    ):
        assert f"robo.{hidden}(" not in slim_ref
    assert "# Execution plan" not in slim_prompt
    assert "request_id" not in slim_prompt
    assert "action_history" not in slim_prompt
    assert "observation IDs" not in slim_prompt
    # Nothing in the slim prompt may name a method the slim policy cannot call.
    for leaked in ("execute_motion", "resume_motion", "motion_capabilities", "following=[",
                   "done_when", "planner goal", "observation_id", "verdict authority"):
        assert leaked not in slim_prompt, leaked
    # Tuning knobs and record selectors stay callable but are not rendered.
    assert "pixel_tol" not in slim_ref and "step_px" not in slim_ref and "resolution" not in slim_ref
    assert "robo.wait(steps: int = 10, *, until_scene_still: bool = False) -> Wait" in slim_ref
    # The intent profile keeps its full card (unchanged behaviour outside slim).
    assert "verdict authority" in intent_prompt
    assert "NotExecuted" in slim_ref and "Blocked" in slim_ref and "Dropped" in slim_ref
    assert "gentle=True" in slim_know and "contact=True" in slim_know


def test_slim_goto_gripper_look_to_world_and_slip_early_stop(tmp_path):
    env, robo, _ = station(tmp_path)
    robo._max_env_steps = 900

    # 1. Zero-ceremony perception: to_world (plane + triangulation) and to_pixel.
    spot_plane = robo.to_world("head", (240, 320), z=0.765)
    assert isinstance(spot_plane, WorldSpot)
    x, y, z = spot_plane
    assert abs(z - 0.765) < 1e-6
    rc_back = robo.to_pixel((x, y, z), "cam_head")
    assert rc_back is not None
    assert abs(rc_back[0] - 240.0) < 1.5 and abs(rc_back[1] - 320.0) < 1.5

    rc_rw = robo.to_pixel((x, y, z), "right_wrist")
    if rc_rw is not None:
        spot_tri = robo.to_world("head", (240, 320), pair=("right_wrist", rc_rw), max_miss_m=0.05)
        assert spot_tri.method == "triangulate"
        assert np.linalg.norm(np.asarray(spot_tri.xyz) - np.asarray((x, y, z))) < 0.015

    # 2. dry_run=True checks reachability in 0 native steps without raising NotExecuted.
    steps_0 = len(env.actions)
    st0 = robo.state()
    dry_ok = robo.goto("right", st0.right.tcp_pos, by=(0.0, 0.0, -0.02), dry_run=True)
    assert isinstance(dry_ok, Move) and dry_ok.dry_run and len(env.actions) == steps_0
    dry_bad = robo.goto("right", (0.0, 0.95, 1.45), pitch=90, dry_run=True)
    assert dry_bad.dry_run and not dry_bad.reached and len(env.actions) == steps_0

    # 3. Unreachable live goto raises NotExecuted in 0 steps with alternatives/reason.
    with pytest.raises(NotExecuted):
        robo.goto("right", (0.0, 0.95, 1.45), pitch=90)
    assert len(env.actions) == steps_0

    # 4. Dropped fuse: simulate holding an object (opening=0.22 under close command) that slips
    #    out (opening drops to 0.0) on step 2 of a 12-cm lateral transport.
    env.grips["right"] = 0.22
    robo.gripper("right", "close")  # records close command; mock env may change opening so reset to 0.22
    env.grips["right"] = 0.22
    orig_take = env.take_action
    call_counter = {"n": 0}

    def slipping_take(action):
        orig_take(action)
        call_counter["n"] += 1
        env.grips["right"] = 0.22 if call_counter["n"] < 2 else 0.0

    env.take_action = slipping_take
    try:
        cur = robo.state().right.tcp_pos
        with pytest.raises(Dropped) as drop_info:
            robo.goto("right", (cur[0], cur[1] + 0.08, cur[2]), gentle=True)
        assert "DROPPED" in str(drop_info.value)
        # Early stop must abort right after the 2-step slip streak instead of running 20+ steps!
        assert call_counter["n"] <= 5, f"expected early stop on slip, took {call_counter['n']} steps"
    finally:
        env.take_action = orig_take

    # 5. ArmToolkit in slim + pure mode requires no request_id and emits concise JSON + JPEG look().
    kit = ArmToolkit(
        robo,
        arm="cells",
        workspace=tmp_path / "ws",
        images="on-demand",
        feedback="pure",
        api_profile="slim",
    )
    spec = kit.get_tools_spec()
    assert "request_id" not in spec[0]["input_schema"]["properties"]
    assert spec[0]["input_schema"]["required"] == ["code"]

    out = kit.execute_tool(
        "python",
        {
            "code": (
                "out = robo.look(['head', 'right_wrist'], tile=True, grid=True, "
                "marks=[('world', (0.0, -0.1, 0.765), 'origin')])\n"
                "print('look returns:', out, 'shape:', robo.image('head').shape)"
            )
        },
        trace_context={"transport": "mcp"},
    )
    assert not out.is_error
    blocks = out.content_blocks
    payload = json.loads(blocks[0]["text"])
    assert re.search(r"look returns: None shape: \(\d+, \d+, 3\)", payload["stdout"])
    assert "steps_left" in payload
    assert "execution_plan" not in payload and "handoff" not in payload and "execution" not in payload
    assert blocks[1]["type"] == "image"
    assert blocks[1]["source"]["media_type"] == "image/jpeg"


def test_slim_seals_legacy_methods_clears_unresolved_guard_and_auto_falls_back_to_joint(tmp_path):
    _env, robo, _ = station(tmp_path)
    robo._max_env_steps = 900

    # 1. Exact cell_002 near-miss target from live run: _plan replaces goal with the closest
    #    reachable pose (~20 mm away); line check and endpoint tracking must use that planned
    #    endpoint (0 mm lag, no false NotExecuted or Blocked), plus path='auto' falls back to
    #    'joint' whenever trajectory smoothing bends > 3 mm off a Cartesian line!
    dry_auto = robo.goto("right", (0.08, -0.08, 1.05), pitch=65, yaw=0, dry_run=True)
    assert dry_auto.reached and dry_auto.planned_path in ("line", "joint")
    live_auto = robo.goto("right", (0.08, -0.08, 1.05), pitch=65, yaw=0)
    assert live_auto.steps_used > 0 and live_auto.lag_mm < 2.0 and not live_auto.blocked

    from codeaspolicy.hosts import robodojo_trajectory as traj_mod

    orig_param = traj_mod.parameterize

    def reject_line_once(initial, waypoints, clock, motion=None, *, max_actions=10000, check=None, line_tolerance_m=None):
        if line_tolerance_m is not None:
            raise ValueError("smoothed trajectory leaves Cartesian line tolerance")
        return orig_param(
            initial, waypoints, clock, motion,
            max_actions=max_actions, check=check, line_tolerance_m=line_tolerance_m,
        )

    traj_mod.parameterize = reject_line_once
    try:
        with pytest.raises(NotExecuted, match="Cartesian line tolerance"):
            robo.goto("right", (0.12, -0.15, 0.92), pitch=70, yaw=0, path="line")
        fallback_move = robo.goto("right", (0.12, -0.15, 0.92), pitch=70, yaw=0, path="auto")
        assert fallback_move.reached and fallback_move.path == "joint"
    finally:
        traj_mod.parameterize = orig_param

    # 1b. Speed tiers: free travel runs at the planner's `transit` phase, `gentle=True`
    #     carries at `carry`; the same 12 cm empty move must take fewer native steps
    #     than its gentle twin (dry runs: 0 steps spent either way).
    here = robo.state().right.tcp_pos
    far = (here[0] - 0.12, here[1] + 0.06, here[2] - 0.05)
    fast = robo.goto("right", far, dry_run=True)
    slow = robo.goto("right", far, gentle=True, dry_run=True)
    assert fast.reached and slow.reached
    assert 0 < fast.steps_used < slow.steps_used, (fast.steps_used, slow.steps_used)
    sent = [r for r in robo._ledger.records if r.tool == "preview_move_pose"][-2:]
    assert [r.kwargs["motion"]["phase"] for r in sent] == ["transit", "carry"]

    # 2. SlimRobotView hides legacy/private ceremony from dir(robo) and blocks execute_motion/reconcile.
    kit = ArmToolkit(
        robo,
        arm="cells",
        workspace=tmp_path / "ws_seal",
        images="on-demand",
        feedback="pure",
        api_profile="slim",
    )
    dir_out = kit.execute_tool(
        "python",
        {"code": "print(sorted(dir(robo)))\nprint('action_history' in globals(), 'plan' in globals())"},
        trace_context={"transport": "mcp"},
    )
    dir_payload = json.loads(dir_out.content_blocks[0]["text"])
    assert not dir_out.is_error
    assert "execute_motion" not in dir_payload["stdout"]
    assert "reconcile" not in dir_payload["stdout"]
    assert "_action_contract" not in dir_payload["stdout"]
    assert "False False" in dir_payload["stdout"]

    err_out = kit.execute_tool(
        "python",
        {"code": "robo.execute_motion('x')"},
        trace_context={"transport": "mcp"},
    )
    err_payload = json.loads(err_out.content_blocks[0]["text"])
    assert err_out.is_error
    assert "slim profile" in err_payload["failure"]["message"]
    assert "handoff" not in err_payload and "execution" not in err_payload and "action_memory" not in err_payload

    # 3. Simulate an interrupted cell leaving _pending_actions non-empty (cell_008 -> cell_013 bug):
    #    the next cell's robo.goto(...) must NOT pause demanding reconcile()!
    robo._pending_actions.add("fake_unresolved_action")
    robo._paused_turn = 1
    next_out = kit.execute_tool(
        "python",
        {"code": "print(robo.home('right'))"},
        trace_context={"transport": "mcp"},
    )
    next_payload = json.loads(next_out.content_blocks[0]["text"])
    assert not next_out.is_error
    assert not next_payload.get("execution_paused")
    assert "Home right: reached" in next_payload["stdout"]


def test_resting_fingertip_start_may_rise_but_not_sink():
    from codeaspolicy.hosts import robodojo_kinematics as kin
    from codeaspolicy.hosts import robodojo_trajectory as traj

    # Recorded left-arm joints after a grasp at z=0.780 (store_tools_slim_v3b_20261202,
    # step 0203): fingertips 11 µm under the 0.767 m floor, so every later move was rejected.
    resting = [0.221308, 1.799006, 1.160871, -0.932776, -8e-06, 0.151786]
    assert kin.clearance_violations("left", resting) == ["fingertips"]
    start = {"left": resting, "right": [0.0] * 6}
    traj.check_joints(start, start=start)  # holding the measured start is allowed
    lift = kin.best_solution("left", _shifted(kin, resting, dz=0.03), resting).q
    traj.check_joints({"left": list(lift), "right": [0.0] * 6}, start=start)
    sink = kin.best_solution("left", _shifted(kin, resting, dz=-0.004), resting).q
    with pytest.raises(ValueError, match="intersects table"):
        traj.check_joints({"left": list(sink), "right": [0.0] * 6}, start=start)
    # Without a measured start there is no tolerance at all.
    with pytest.raises(ValueError, match="intersects table"):
        traj.check_joints(start)


def _shifted(kin, q, *, dz):
    pose = kin.fk("left", q).copy()
    pose[:3, 3] = kin.tcp(pose)
    pose[2, 3] += dz
    return pose


def test_slim_motion_reanchors_to_current_observation(tmp_path):
    from codeaspolicy._backend import ToolError

    _env, robo, _ = station(tmp_path)
    robo.goto("right", (0.20, -0.15, 0.90), pitch=90, yaw=0)
    older = robo._latest_observation_id
    robo.goto("right", (0.20, -0.15, 0.88), pitch=90, yaw=0)
    assert robo._latest_observation_id != older
    # An earlier read left an older source as "latest" (as multi-view stereo did in v3b):
    # the host rejects motion bound to it outside the slim profile ...
    robo._latest_observation_id = older
    with pytest.raises(ToolError, match="stale observation"):
        robo.goto("right", (0.20, -0.15, 0.90), pitch=90, yaw=0)
    # ... while slim motion re-anchors to the live scene before dispatch.
    robo._api_profile = "slim"
    robo._latest_observation_id = older
    move = robo.goto("right", (0.20, -0.15, 0.90), pitch=90, yaw=0)
    assert move.reached and move.steps_used > 0
