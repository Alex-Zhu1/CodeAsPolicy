"""Unit and HTTP integration tests for JoyAI-VL-Interaction trigger and Valen bridge."""

from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading

from PIL import Image
import pytest

from codeaspolicy import cli, play
from codeaspolicy.arms import ArmToolkit
from codeaspolicy.joyai_trigger import (
     DEFAULT_TRIGGER_URL,
    JoyAIClient,
    JoyAITriggerEngine,
    compose_multiview_data_url,
    make_joyai_http_handler,
    parse_joyai_output,
)
from codeaspolicy.supervision import (
    MonitorConfig,
    ValenClient,
    VisualSupervisor,
    decode_answers,
    monitor_prompt,
)


class FakeVLLMBackend:
    """Deterministic fake vLLM backend returning scripted text and token logprobs."""

    def __init__(self, responses: list[dict]):
        self.api_base = "http://127.0.0.1:18061/v1"
        self.model = "JoyAI-VL-Interaction"
        self.responses = list(responses)
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    def health(self) -> bool:
        return True

    def chat(self, messages, **kwargs):
        with self._lock:
            self.calls.append({"messages": messages, "kwargs": kwargs})
            if not self.responses:
                raise AssertionError("FakeVLLMBackend ran out of scripted responses")
            spec = self.responses.pop(0)
        return {
            "text": spec.get("text", "</silence>"),
            "top_logprobs": spec.get("top_logprobs", []),
            "usage": spec.get("usage", {"prompt_tokens": 120, "completion_tokens": 4}),
            "raw": {},
        }


def test_parse_joyai_output_silence_alert_milestone_delegate_and_logprobs():
    sil = parse_joyai_output(
        "</silence>",
        top_logprobs=[{"</silence>": -0.05, "</response>": -3.02}],
    )
    assert sil["action"] == "silence" and not sil["should_interrupt"]
    assert sil["normalized"] == "</silence>" and sil["trigger_kind"] == "none"
    assert sil["silence_prob"] > 0.94 and math.isclose(
        sil["silence_prob"] + sil["trigger_prob"], 1.0, abs_tol=1e-6
    )

    alert = parse_joyai_output(
        "</response> ALERT: The black mouse slipped out of the right gripper.",
        top_logprobs=[{"</response>": -0.02, "</silence>": -4.10}],
    )
    assert alert["action"] == "response" and alert["should_interrupt"]
    assert alert["trigger_kind"] == "anomaly"
    assert "slipped" in alert["message"]
    assert alert["trigger_prob"] > 0.98

    mile = parse_joyai_output("</response> MILESTONE: Mouse is resting flat on the black pad.")
    assert mile["action"] == "response" and mile["trigger_kind"] == "milestone"

    deleg = parse_joyai_output(
        "</response> Wrist occludes key tip. </delegation> Inspect left wrist angle before insertion"
    )
    assert deleg["action"] == "delegate" and deleg["should_interrupt"]
    assert deleg["trigger_kind"] == "delegate"
    assert deleg["delegation_query"] == "Inspect left wrist angle before insertion"


def test_http_server_predict_and_trigger_round_trip(tmp_path: Path):
    cam_head = tmp_path / "head.png"
    cam_wrist = tmp_path / "wrist.png"
    Image.new("RGB", (160, 120), (30, 80, 140)).save(cam_head)
    Image.new("RGB", (160, 120), (140, 60, 40)).save(cam_wrist)

    stitched = compose_multiview_data_url([("cam_head", str(cam_head)), ("cam_wrist", str(cam_wrist))])
    assert stitched.startswith("data:image/jpeg;base64,")

    backend = FakeVLLMBackend([
        # 1. /predict ternary yes/no/unknown
        {"text": "YES", "top_logprobs": [{"YES": -0.04, "NO": -3.5, "UNKNOWN": -4.2}]},
        # 2. /predict multi-choice (A/B/C)
        {"text": "B", "top_logprobs": [{"B": -0.10, "A": -2.6, "C": -3.8}]},
        # 3. /predict noul
        {"text": "NO", "top_logprobs": [{"NO": -0.05, "YES": -3.9, "UNKNOWN": -4.0}]},
        # 4. /trigger turn 1 -> normal low-prob silence (no probe needed)
        {"text": "</silence>", "top_logprobs": [{"</silence>": -0.0005, "</response>": -7.6}]},
        # 5. /trigger turn 2 -> direct anomaly alert
        {
            "text": "</response> ALERT: Object dropped onto table.",
            "top_logprobs": [{"</response>": -0.04, "</silence>": -3.2}],
        },
        # 6. /trigger turn 3 -> greedy silence with elevated p_trig (~0.047) triggers probe -> ALERT!
        {"text": "</silence>", "top_logprobs": [{"</silence>": -0.048, "</response>": -3.00}]},
        {
            "text": "</response> ALERT: Gripper closed empty beside handle; re-align with axis='tcp'.",
            "top_logprobs": [{"</response>": -0.02, "</silence>": -4.0}],
        },
    ])
    engine = JoyAITriggerEngine(backend, max_workers=1)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_joyai_http_handler(engine))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Test Valen /predict compatibility (ternary + multi-choice + noul)
        valen_client = ValenClient(
            MonitorConfig(mode="shadow", url=f"http://127.0.0.1:{port}/predict")
        )
        packet = {
            "state": {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Observation 1: cam_head"},
                        {"type": "image_url", "image_url": {"url": str(cam_head)}},
                    ],
                }]
            },
            "questions": {
                "held": {
                    "type": "choice",
                    "instructions": "Is the object held?",
                    "criteria": {
                        "yes": "Visible",
                        "no": "False",
                        "unknown": "Insufficient",
                    },
                },
                "grasp_state": {
                    "type": "choice",
                    "instructions": "Compare grasp outcome.",
                    "criteria": {
                        "stable": "Moves stably",
                        "failed": "Drops or slips",
                        "none": "No attempt",
                    },
                },
                "collision": {
                    "type": "noul",
                    "instructions": "Is there unintended collision?",
                },
            },
        }
        pred = valen_client.predict(packet)
        assert pred["model"] == "JoyAI-VL-Interaction"
        vals, probs = decode_answers(
            {"answers": {"held": pred["answers"]["held"]}},
            {"held": "Is the object held?"},
            0.8,
        )
        assert vals["held"] == "yes" and probs["held"]["yes"] > 0.90
        assert pred["answers"]["grasp_state"]["choice"] == "failed"
        assert math.isclose(
            sum(pred["answers"]["grasp_state"]["probabilities"].values()), 1.0, abs_tol=1e-5
        )
        assert 0.0 <= pred["answers"]["collision"]["noul"] < 0.10

        # Test native stateful /trigger stream + /reset
        joy_client = JoyAIClient(f"http://127.0.0.1:{port}/trigger")
        t1 = joy_client.trigger({
            "session_id": "ep-42",
            "phase": "grasp block",
            "step_id": 10,
            "timestamp_s": 1795628090.7,  # Unix epoch must rebase to sim seconds (10 / 25 = 0.4s)
            "images": [
                {"camera": "cam_head", "path": str(cam_head)},
                {"camera": "cam_wrist", "path": str(cam_wrist)},
            ],
        })
        assert t1["action"] == "silence" and t1["turn"] == 1 and not t1["should_interrupt"]
        assert t1["time_marker"] == "0.4 seconds"

        t2 = joy_client.trigger({
            "session_id": "ep-42",
            "phase": "grasp block",
            "step_id": 25,
            "timestamp_s": 1795628130.2,
            "images": [
                {"camera": "cam_head", "path": str(cam_head)},
                {"camera": "cam_wrist", "path": str(cam_wrist)},
            ],
        })
        assert t2["action"] == "response" and t2["turn"] == 2 and t2["should_interrupt"]
        assert t2["trigger_kind"] == "anomaly"
        assert t2["time_marker"] == "1.0 seconds"
        # Verify turn 2 carried turn 1's assistant </silence> in multi-turn streaming context
        sent_msgs = backend.calls[4]["messages"]
        assert any(
            m.get("role") == "assistant" and m.get("content") == "</silence>"
            for m in sent_msgs
        )

        # Turn 3: greedy </silence> with p_trig ~ 0.047 + suspicious proprio triggers verification probe
        t3 = joy_client.trigger({
            "session_id": "ep-42",
            "phase": "grasp handle",
            "step_id": 40,
            "proprio": {
                "tool": "delta_grasp",
                "executed_steps": 18,
                "closed": True,
                "holding": False,
                "closed_opening": 0.0,
            },
            "images": [
                {"camera": "cam_head", "path": str(cam_head)},
                {"camera": "cam_wrist", "path": str(cam_wrist)},
            ],
        })
        assert t3["probe_triggered"] is True
        assert "gripper_closed_not_holding" in t3["probe_reason"]
        assert t3["action"] == "response" and t3["trigger_kind"] == "anomaly"
        assert "closed empty" in t3["message"]

        rst = joy_client.reset("ep-42")
        assert rst["ok"] and rst["removed"] is True
    finally:
        server.shutdown()
        server.server_close()


class ScriptedJoyAI:
    def __init__(self, decisions: list[dict]):
        self.decisions = iter(decisions)
        self.packets: list[dict] = []

    def trigger(self, packet: dict) -> dict:
        self.packets.append(packet)
        out = next(self.decisions)
        if isinstance(out, Exception):
            raise out
        return out


def test_proactive_joyai_supervisor_silences_normal_steps_and_pauses_on_alert_or_delegate(
    robo, backend, tmp_path: Path
):
    config = MonitorConfig(
        mode="pause",
        url=DEFAULT_TRIGGER_URL,
        backend="joyai",
    )
    joy_client = ScriptedJoyAI([
        # Initial step-0 pre-frame seed before first motion
        {
            "action": "silence",
            "normalized": "</silence>",
            "should_interrupt": False,
            "trigger_kind": "none",
            "message": "",
            "trigger_prob": 0.0004,
            "silence_prob": 0.9996,
            "vllm_ms": 95.0,
        },
        {
            "action": "silence",
            "normalized": "</silence>",
            "should_interrupt": False,
            "trigger_kind": "none",
            "message": "",
            "trigger_prob": 0.001,
            "silence_prob": 0.999,
            "vllm_ms": 85.0,
        },
        {
            "action": "response",
            "normalized": "</response> ALERT: Black bowl slipped from fingers.",
            "should_interrupt": True,
            "trigger_kind": "anomaly",
            "message": "ALERT: Black bowl slipped from fingers.",
            "trigger_prob": 0.96,
            "silence_prob": 0.04,
            "vllm_ms": 112.0,
        },
    ])
    supervisor = VisualSupervisor(config, tmp_path / "audit", joyai_client=joy_client)
    tk = ArmToolkit(
        robo,
        arm="cells",
        workspace=tmp_path / "ws",
        supervisor=supervisor,
        images="none",
        feedback="pure",
    )

    move = "robo.move_to([0.05, -0.10, 0.6])\n"
    code = (
        "watch('grasp and lift black bowl', alerts=['bowl slips from gripper'])\n"
        "keep_var = 99\n"
        + move * 3
    )
    res = tk.execute_tool("python", {"code": code})
    # Pre-frame (step 0) seeded + Step 1 was </silence> (continued) + Step 2 fired joyai_alert!
    assert res.result["execution_paused"] is True
    assert robo._ledger.stateful_calls() == 2
    assert joy_client.packets[0]["step_id"] == 0 and joy_client.packets[0]["enable_probe"] is False
    assert joy_client.packets[1]["proprio"]["tool"] == "move_to"
    assert joy_client.packets[1]["timestamp_s"] < 100.0  # Relative sim seconds, never Unix epoch
    reports = res.result["supervision"]["reports"]
    assert [r["event"] for r in reports] == ["clear", "review"]
    assert reports[-1]["triggers"] == ["joyai_alert:ALERT: Black bowl slipped from fingers."]
    assert len(res.images) == len(robo.CAMERAS)

    # Next cell omits watch() entirely -> sticky phase + alerts persist across cells without
    # missing_contract, benign observation stays clear, and delegation pauses once
    joy_client_extra = ScriptedJoyAI([
        {
            "action": "response",
            "normalized": "</response> Right arm moving toward bowl.",
            "should_interrupt": True,
            "trigger_kind": "observation",
            "message": "Right arm moving toward bowl.",
            "trigger_prob": 0.95,
            "silence_prob": 0.05,
            "vllm_ms": 80.0,
        },
        {
            "action": "delegate",
            "normalized": "</response> View occluded. </delegation> Re-check wrist camera",
            "should_interrupt": True,
            "trigger_kind": "delegate",
            "message": "View occluded.",
            "delegation_query": "Re-check wrist camera",
            "trigger_prob": 0.91,
            "silence_prob": 0.09,
            "vllm_ms": 98.0,
        },
    ])
    supervisor._joyai_client = joy_client_extra
    res2 = tk.execute_tool("python", {"code": "print(keep_var)\n" + move + move})
    assert res2.result["stdout"] == "99\n"
    assert res2.result["execution_paused"] is True
    # Sticky contract preserved the user's phase & alerts across cells!
    assert joy_client_extra.packets[0]["phase"] == "grasp and lift black bowl"
    assert joy_client_extra.packets[0]["alerts"] == ["bowl slips from gripper"]
    assert [r["event"] for r in res2.result["supervision"]["reports"]] == ["clear", "review"]
    assert res2.result["supervision"]["reports"][-1]["triggers"] == [
        "joyai_delegate:Re-check wrist camera"
    ]
    prompt_txt = monitor_prompt(config)
    assert "JoyAI-VL-Interaction" in prompt_txt
    assert "Astra–JoyAI continuous visual supervision & Code-as-Monitor skill" in prompt_txt
    assert "move_both" not in prompt_txt


def test_tilted_delta_grasp_axis_tcp_and_high_wall_clearance_lift(tmp_path: Path):
    import numpy as np
    from codeaspolicy.hosts import robodojo_kinematics as kin
    from tests.test_visual_delta import (
        FlexibleGripEnvironment,
        NativeBackend,
        NativeToolkit,
        RobodojoOfficialColourRobot,
    )

    # Stage right arm at 45-deg tilt (pitch=45, yaw=0 -> pointing (0, +0.707, -0.707))
    env = FlexibleGripEnvironment(initial_opening=1.0, close_stop=0.11)
    pose_r = np.eye(4)
    pose_r[:3, :3] = kin.orientation(45, 0, 0)
    pose_r[:3, 3] = [0.22, -0.18, 0.82]
    sol = kin.best_solution("right", pose_r, env.joints["right"])
    assert sol.ok and not sol.collides
    env.joints["right"] = list(sol.q)
    host = NativeToolkit(env, None, tmp_path / "tilted_grasp")
    robo = RobodojoOfficialColourRobot(NativeBackend(host))

    pointing = pose_r[:3, 0]  # (0, +0.7071, -0.7071)
    target_pt = (pose_r[:3, 3] + pointing * 0.025).tolist()
    # axis="tcp" aligns approach along jaw bore and lift_dxyz=(0,0,0.08) clears 5 cm tray walls!
    res = robo.delta_grasp(
        target_pt,
        arm="right",
        axis="tcp",
        opening=0.8,
        lift_dxyz=(0.0, 0.0, 0.08),
        max_steps=44,
    )
    assert res.status == "completed" and res.reached is True and res.closed is True
    assert res.holding is True and res.retained_closure is True
    assert np.allclose(res.axis, pointing, atol=5e-3)
    # Slender shaft (0.11 <= 0.16) + clamp preload settle (>= 3 close steps) + 8 cm vertical lift
    assert res.close_steps_used >= 3
    assert res.final_xyz[2] == pytest.approx(target_pt[2] + 0.08, abs=0.005)


def test_cli_joyai_backend_forwarding(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("CODEASPOLICY_VALEN_URL", raising=False)
    monkeypatch.delenv("CODEASPOLICY_JOYAI_URL", raising=False)
    captured = []

    def episode(cell, out_dir, **kwargs):
        captured.append(kwargs)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(json.dumps({"status": "completed"}))
        return {"status": "completed"}

    def run_host(argv, **kwargs):
        return play.main(argv[3:])

    monkeypatch.setattr(play, "play_episode", episode)
    monkeypatch.setattr(cli, "run_host", run_host)
    rc = cli.main([
        "play", "--suite", "libero_spatial_swap", "--task", "0",
        "--out", str(tmp_path / "run"),
        "--monitor-mode", "pause",
        "--monitor-backend", "joyai",
    ])
    assert rc == 0
    mon = captured[0]["monitor"]
    assert mon.mode == "pause"
    assert mon.backend == "joyai"
    assert mon.url == DEFAULT_TRIGGER_URL
