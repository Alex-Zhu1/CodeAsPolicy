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
    # Slim is the default profile for RoboDojo when api_profile and env var are omitted.
    from codeaspolicy import _play_defaults as play_defaults
    from codeaspolicy.libero import LiberoRobot
    from codeaspolicy.prompt import effective_api_profile

    assert play_defaults.API_PROFILE == "slim"
    assert effective_api_profile(robot_cls=cls) == "slim"
    assert effective_api_profile(robot_cls=LiberoRobot) == "intent"
    slim_prompt = build_prompt(
        "cells", card, budget_s=5400, max_programs=None, primitives="no-sam"
    )
    assert slim_prompt == build_prompt(
        "cells", card, budget_s=5400, max_programs=None, primitives="no-sam", api_profile="slim"
    )
    slim_ref = api_reference(cls, primitives="no-sam")
    slim_know = knowledge_text("robodojo_xpl_rgb", primitives="no-sam")
    bundle = render_prompt(card, budget_s=5400, primitives="no-sam")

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
        "both",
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
    assert "robo.motion_capabilities()" not in slim_prompt
    assert "robo.motion_capabilities()" not in bundle.user
    assert "execute_motion(" not in slim_prompt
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
                "im = robo.look(['head', 'right_wrist'], tile=True, grid=True, "
                "marks=[('world', (0.0, -0.1, 0.765), 'origin')])\n"
                "print('shape:', im.shape)"
            )
        },
        trace_context={"transport": "mcp"},
    )
    assert not out.is_error
    blocks = out.content_blocks
    payload = json.loads(blocks[0]["text"])
    assert "shape:" in payload["stdout"]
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

    def reject_line_once(
        initial, waypoints, clock, motion=None, *, max_actions=10000, check=None,
        line_tolerance_m=None, **kw
    ):
        if line_tolerance_m is not None:
            raise ValueError("smoothed trajectory leaves Cartesian line tolerance")
        return orig_param(
            initial, waypoints, clock, motion,
            max_actions=max_actions, check=check, line_tolerance_m=line_tolerance_m, **kw,
        )

    traj_mod.parameterize = reject_line_once
    try:
        with pytest.raises(NotExecuted, match="Cartesian line tolerance"):
            robo.goto("right", (0.12, -0.15, 0.92), pitch=70, yaw=0, path="line")
        fallback_move = robo.goto("right", (0.12, -0.15, 0.92), pitch=70, yaw=0, path="auto")
        assert fallback_move.reached and fallback_move.path == "joint"
    finally:
        traj_mod.parameterize = orig_param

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


def test_empty_hand_transit_speeds_up_only_verified_empty_moves(tmp_path):
    env, robo, _ = station(tmp_path)
    robo._max_env_steps = 900

    # 1. Verified empty hand (open >= 0.40, not squeezing): exact v2rep Move 1 (118 -> ~40 steps).
    env.grips["right"] = 1.0
    m1_empty = robo.goto("right", (0.07, -0.12, 1.03), pitch=70, yaw=0, dry_run=True)
    assert m1_empty.reached and m1_empty.steps_used <= 45

    # Safety guard A: gentle=True keeps low-impact acceleration/jerk (3.0/40.0) with 1.2 rad/s
    # cruise — strictly slower than empty transit (<= 45 steps), while avoiding 200+ step stalls.
    m1_gentle = robo.goto("right", (0.07, -0.12, 1.03), pitch=70, yaw=0, gentle=True, dry_run=True)
    assert m1_gentle.reached and 90 <= m1_gentle.steps_used <= 120

    # Safety guard B: long empty contact=True cruises via MotionWindow (far=transit, near=approach),
    # while holding + contact=True stays strictly conservative (>= 100 steps).
    m1_contact_empty = robo.goto("right", (0.07, -0.12, 1.03), pitch=70, yaw=0, contact=True, dry_run=True)
    assert m1_contact_empty.reached and m1_contact_empty.steps_used < 100

    # Safety guard C: ambiguous/narrow opening (< 0.40) stays conservative (~118 steps).
    env.grips["right"] = 0.30
    m1_narrow = robo.goto("right", (0.07, -0.12, 1.03), pitch=70, yaw=0, dry_run=True)
    assert m1_narrow.reached and m1_narrow.steps_used >= 100

    # Safety guard D: squeezing (holding thick or thin <3.5mm item) stays conservative even if gentle=False
    # and even when contact=True.
    env.grips["right"] = 0.50
    robo.gripper("right", "close")
    env.grips["right"] = 0.50
    m1_holding = robo.goto("right", (0.07, -0.12, 1.03), pitch=70, yaw=0, dry_run=True)
    assert m1_holding.reached and m1_holding.steps_used >= 100
    m1_holding_contact = robo.goto("right", (0.07, -0.12, 1.03), pitch=70, yaw=0, contact=True, dry_run=True)
    assert m1_holding_contact.reached and m1_holding_contact.steps_used >= 100

    # 2. High-altitude long empty transit (exact v2rep Move 2: 124 -> ~29 steps via non-dipping joint swing);
    #    explicit path='line' still stays on 'line'; low descent stays on 'line'.
    robo.gripper("right", "open")
    env.grips["right"] = 1.0
    robo.goto("right", (0.025, -0.065, 1.03), pitch=60, yaw=0)
    m2_auto = robo.goto("right", (0.242, -0.055, 0.840), pitch=60, yaw=0, dry_run=True)
    assert m2_auto.reached and m2_auto.planned_path == "joint" and m2_auto.steps_used <= 35
    m2_line = robo.goto("right", (0.242, -0.055, 0.840), pitch=60, yaw=0, path="line", dry_run=True)
    assert m2_line.reached and m2_line.planned_path == "line"
    # Execute live Move 2 and verify low empty descent (0.840 -> 0.786) stays strictly 'line'.
    m2_live = robo.goto("right", (0.242, -0.055, 0.840), pitch=60, yaw=0)
    assert m2_live.reached and m2_live.path == "joint" and m2_live.steps_used <= 35
    low_desc = robo.goto("right", (0.242, -0.055, 0.786), pitch=60, yaw=0, dry_run=True)
    assert low_desc.reached and low_desc.planned_path == "line"


def test_goto_close_range_delta_table_touch_stall_and_lift(tmp_path):
    env, robo, _ = station(tmp_path)
    robo._max_env_steps = 300
    env.grips["left"] = 1.0

    # 1. insert_key Call #1: empty hover at z=0.809 now swings cleanly in <= 30 steps (was 70).
    hover = robo.goto("left", (-0.112, -0.216, 0.809), pitch=90, yaw=0)
    assert hover.reached and hover.path == "joint" and hover.steps_used <= 30

    # 2. Close-range tabletop contact=True reaches z=0.777 (flush on a 3 mm key, below standard
    #    0.780 floor) via compact 3 mm delta steps (~11 steps), NOT rejected as table collision.
    touch_dry = robo.goto("left", (-0.112, -0.216, 0.777), pitch=90, yaw=0, contact=True, dry_run=True)
    assert touch_dry.reached and touch_dry.steps_used <= 15
    touch_live = robo.goto("left", (-0.112, -0.216, 0.777), pitch=90, yaw=0, contact=True)
    assert touch_live.reached and touch_live.steps_used <= 15

    # 3. Lifting straight up via gentle=True right from tabletop rest (tip_z < 0.767) MUST succeed
    #    without raising "timed trajectory intersects table" (while sinking lower is still rejected).
    with pytest.raises(NotExecuted):
        robo.goto("left", (-0.112, -0.216, 0.770), pitch=90, yaw=0, gentle=True)
    lift = robo.goto("left", by=(0.0, 0.0, 0.06), gentle=True)
    assert lift.reached

    # 4. Contact stall guard: when an obstacle freezes the arm during a close-range contact=True
    #    stroke, goto stops cleanly in ~2 steps (stop_reason='contact_stall') without raising Blocked.
    env.frozen = "left"
    try:
        stalled = robo.goto("left", by=(0.0, 0.0, -0.04), contact=True)
        assert stalled.stop_reason == "contact_stall"
        assert stalled.steps_used <= 4
    finally:
        env.frozen = None

    # 5. Longer empty contact=True move (insert_key Call #5: 10 cm + 90 deg wrist turn) uses
    #    MotionWindow instead of burning 143 slow steps.
    robo.goto("left", (-0.112, -0.217, 0.881), pitch=90, yaw=0)
    win_dry = robo.goto(
        "left", (-0.102, -0.211, 0.783), pitch=90, yaw=-90, grip=0.35, contact=True, dry_run=True
    )
    assert win_dry.reached and win_dry.steps_used <= 105


def test_thin_object_drop_fuse_gentle_reorient_and_bimanual_both(tmp_path):
    env, robo, _ = station(tmp_path)
    robo._max_env_steps = 300
    env.grips["left"] = 1.0
    env.grips["right"] = 1.0

    # 1. Exact insert_key Call #13 profile check: gentle=True (v=1.2, a=3.0, j=40.0) with
    #    LINE_SIMPLIFY_TOL_RAD=0.01 cuts the 180-deg roll + 90-deg pitch reorientation from
    #    229 steps to <= 115 steps and compresses a 10 cm vertical gentle lift to <= 38 steps
    #    while strictly keeping peak acceleration <= 3.0 and jerk <= 40.0.
    robo.goto("left", (-0.112, -0.216, 0.878), pitch=90, yaw=-90)
    reorient_dry = robo.goto(
        "left", (-0.10, -0.18, 0.90), pitch=0, yaw=-90, roll=180, gentle=True, dry_run=True
    )
    assert reorient_dry.reached and reorient_dry.steps_used <= 115
    lift_dry = robo.goto("left", (-0.112, -0.216, 0.98), pitch=90, yaw=-90, gentle=True, dry_run=True)
    assert lift_dry.reached and 22 <= lift_dry.steps_used <= 38
    bounds = (lift_dry.trajectory or {}).get("derivative_bounds") or {}
    assert bounds.get("acceleration", 0.0) <= 3.05 and bounds.get("jerk", 0.0) <= 40.5

    # 2. Thin-object Dropped fuse (exact insert_key key bow opening=0.021 -> 0.000):
    #    Must trigger Dropped within <= 5 steps instead of moving empty air for 170+ steps,
    #    while mild jaw jitter (0.021 -> 0.015) must NOT false-trigger.
    env.grips["left"] = 0.021
    robo.gripper("left", "close")
    env.grips["left"] = 0.021
    orig_take = env.take_action
    counter = {"n": 0}

    def thin_jitter_take(action):
        orig_take(action)
        counter["n"] += 1
        env.grips["left"] = 0.015 if counter["n"] % 2 else 0.020

    env.take_action = thin_jitter_take
    try:
        ok_thin = robo.goto("left", (-0.112, -0.216, 0.910), pitch=90, yaw=-90, gentle=True)
        assert ok_thin.reached and not ok_thin.dropped
    finally:
        env.take_action = orig_take

    env.grips["left"] = 0.021
    counter["n"] = 0

    def thin_drop_take(action):
        orig_take(action)
        counter["n"] += 1
        env.grips["left"] = 0.021 if counter["n"] < 2 else 0.0

    env.take_action = thin_drop_take
    try:
        with pytest.raises(Dropped) as exc_info:
            robo.goto("left", (-0.10, -0.18, 0.90), pitch=0, yaw=-90, roll=180, gentle=True)
        assert "DROPPED" in str(exc_info.value)
        assert counter["n"] <= 5, f"expected thin-object drop early stop, took {counter['n']} steps"
    finally:
        env.take_action = orig_take

    # 3. Orthogonal bimanual robo.both(...):
    #    - Exposed in SlimRobotView dir(robo).
    #    - dry_run=True validates both arms in 0 steps.
    #    - Live parallel move finishes in ~max(left, right) steps (< sum), both arms reached.
    #    - Inter-arm collision is rejected in 0 steps with NotExecuted.
    #    - Thin-object Dropped fuse stops BOTH arms in <= 5 steps during robo.both.
    kit = ArmToolkit(
        robo, arm="cells", workspace=tmp_path / "ws_both",
        images="on-demand", feedback="pure", api_profile="slim",
    )
    dir_out = kit.execute_tool("python", {"code": "print('both' in dir(robo))"}, trace_context={"transport": "mcp"})
    assert not dir_out.is_error and "True" in json.loads(dir_out.content_blocks[0]["text"])["stdout"]

    robo.home("both", open_gripper=True)
    env.grips["left"] = 1.0
    env.grips["right"] = 1.0
    l_spec = {"xyz": (-0.14, -0.18, 0.88), "pitch": 75, "yaw": 0}
    r_spec = {"xyz": (0.14, -0.18, 0.88), "pitch": 75, "yaw": 0}
    seq_l = robo.goto("left", **l_spec, dry_run=True).steps_used
    seq_r = robo.goto("right", **r_spec, dry_run=True).steps_used
    steps_before = len(env.actions)
    both_dry = robo.both(left=l_spec, right=r_spec, dry_run=True)
    assert len(env.actions) == steps_before
    assert both_dry["left"].reached and both_dry["right"].reached
    assert both_dry["left"].steps_used <= max(seq_l, seq_r) + 5
    assert both_dry["left"].steps_used < seq_l + seq_r - 10

    both_live = robo.both(left=l_spec, right=r_spec)
    assert both_live["left"].reached and both_live["right"].reached
    assert both_live["left"].steps_used == both_live["right"].steps_used
    assert both_live["left"].steps_used < seq_l + seq_r - 10

    # Inter-arm collision rejected in 0 steps without moving either arm.
    steps_pre_col = len(env.actions)
    with pytest.raises(NotExecuted, match="inter_arm_collision"):
        robo.both(
            left={"xyz": (0.0, -0.18, 0.88), "pitch": 75, "yaw": 0},
            right={"xyz": (0.0, -0.18, 0.88), "pitch": 75, "yaw": 0},
        )
    assert len(env.actions) == steps_pre_col

    # Dual grip-only handoff step executes both grippers together.
    g_both = robo.both(left={"grip": "close"}, right={"grip": "open"})
    assert g_both["left"].reached and g_both["right"].reached and g_both["left"].steps_used <= 12

    # Thin-object Dropped fuse during robo.both stops BOTH arms immediately.
    env.grips["left"] = 0.021
    env.grips["right"] = 1.0
    counter["n"] = 0
    env.take_action = thin_drop_take
    try:
        with pytest.raises(Dropped) as dual_drop:
            robo.both(
                left={"xyz": (-0.10, -0.14, 0.92), "pitch": 45, "yaw": 0, "gentle": True},
                right={"xyz": (0.10, -0.14, 0.92), "pitch": 45, "yaw": 0},
            )
        assert "DROPPED" in str(dual_drop.value)
        assert counter["n"] <= 5, f"expected dual drop early stop, took {counter['n']} steps"
    finally:
        env.take_action = orig_take


def test_both_keep_relative_and_compact_delta_settle(tmp_path):
    env, robo, _ = station(tmp_path)
    robo._max_env_steps = 300
    env.grips["left"] = 1.0
    env.grips["right"] = 1.0

    # Stage both arms cleanly in a symmetric grasp configuration.
    robo.both(
        left={"xyz": (-0.14, -0.18, 0.86), "pitch": 75, "yaw": 0},
        right={"xyz": (0.14, -0.18, 0.86), "pitch": 75, "yaw": 0},
    )
    st0 = robo.state()
    sep0 = np.asarray(st0.right.tcp_pos) - np.asarray(st0.left.tcp_pos)

    # 1. Rigid translation with keep_relative=True succeeds on synchronized Cartesian lines
    #    and preserves inter-arm offset within <= 2 mm.
    dry_rel = robo.both(
        left={"by": (0.0, 0.0, 0.05), "gentle": True},
        right={"by": (0.0, 0.0, 0.05), "gentle": True},
        keep_relative=True,
        dry_run=True,
    )
    assert dry_rel["left"].reached and dry_rel["right"].reached
    assert dry_rel["left"].planned_path == "line" and dry_rel["right"].planned_path == "line"

    live_rel = robo.both(
        left={"by": (0.0, 0.0, 0.05), "gentle": True},
        right={"by": (0.0, 0.0, 0.05), "gentle": True},
        keep_relative=True,
    )
    assert live_rel["left"].reached and live_rel["right"].reached
    st1 = robo.state()
    sep1 = np.asarray(st1.right.tcp_pos) - np.asarray(st1.left.tcp_pos)
    assert float(np.linalg.norm(sep1 - sep0)) < 0.002

    # 2. Non-rigid targets that change relative pose (> 1 cm) are rejected in 0 steps.
    pre_steps = len(env.actions)
    with pytest.raises(NotExecuted, match="relative_pose_constraint"):
        robo.both(
            left={"by": (0.0, 0.0, 0.04)},
            right={"by": (0.0, 0.0, -0.04)},
            keep_relative=True,
        )
    assert len(env.actions) == pre_steps

    # 3. Live drift fuse: if one arm stalls mid-carry under keep_relative=True, both stop
    #    immediately and raise Blocked instead of pulling the held object apart.
    env.frozen = "right"
    try:
        with pytest.raises(Blocked):
            robo.both(
                left={"by": (0.0, 0.0, -0.05), "gentle": True},
                right={"by": (0.0, 0.0, -0.05), "gentle": True},
                keep_relative=True,
            )
    finally:
        env.frozen = None

    # 4. Dual compact_delta settle-tick parity: if the final step of a dual contact=True
    #    compact delta move lags > 3 mm shy, move_pose_both issues one extra settle tick.
    robo.both(
        left={"xyz": (-0.14, -0.18, 0.86), "pitch": 75, "yaw": 0},
        right={"xyz": (0.14, -0.18, 0.86), "pitch": 75, "yaw": 0},
    )
    dry_cd = robo.both(
        left={"by": (0.0, 0.0, -0.02), "contact": True},
        right={"by": (0.0, 0.0, -0.02), "contact": True},
        dry_run=True,
    )
    planned_cd = dry_cd["left"].steps_used
    orig_take = env.take_action
    lag_state = {"n": 0}

    def lag_once_before_settle(action):
        lag_state["n"] += 1
        if lag_state["n"] == planned_cd:
            # Skip updating joints on the last planned step so TCP sits ~5 mm shy (> 3 mm),
            # triggering the 1-step compact_delta settle tick on step planned_cd + 1.
            env.actions.append(action)
            return
        orig_take(action)

    env.take_action = lag_once_before_settle
    try:
        cd_res = robo.both(
            left={"by": (0.0, 0.0, -0.02), "contact": True},
            right={"by": (0.0, 0.0, -0.02), "contact": True},
        )
        assert cd_res["left"].reached and cd_res["right"].reached
        assert cd_res["left"].steps_used == planned_cd + 1
    finally:
        env.take_action = orig_take
