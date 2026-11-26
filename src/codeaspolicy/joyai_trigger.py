# Copyright 2026 CodeAsPolicy Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""JoyAI-VL-Interaction trigger service, streaming session manager, and Valen bridge.

Provides two complementary interfaces backed by a local vLLM server serving
``jdopensource/JoyAI-VL-Interaction`` (or quantized INT8/FP8/INT4 variants):

1. **Native Proactive Streaming Trigger** (``POST /trigger``, ``POST /reset``):
   Preserves JoyAI-VL-Interaction's RL-trained continuous frame-by-frame decision
   protocol (``</silence>``, ``</response> ...``, ``</response> ... </delegation> ...``)
   with per-session temporal history, multi-camera composite/separate views, and
   first-token logprob calibration (``P(</response>)`` vs ``P(</silence>)``).

2. **Drop-in Valen ``/predict`` Compatibility** (``POST /predict``, ``GET /health``):
   Implements the exact synchronous ``/predict`` JSON contract consumed by
   :mod:`codeaspolicy.supervision`, :mod:`codeaspolicy.evaluation.valen`, and
   ``GPT-as-Jev``'s ``ValenMonitor`` (supporting both ``choice`` probability
   distributions and ``noul`` scalar scores via calibrated token logprobs with
   shared-prefix vLLM KV caching).
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import copy
import functools
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import re
import threading
import time
import traceback
from typing import Any
from urllib.parse import unquote, urlparse, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from ._env import setting

DEFAULT_VLLM_API_BASE = "http://127.0.0.1:18061/v1"
DEFAULT_SERVED_MODEL = "JoyAI-VL-Interaction"
DEFAULT_TRIGGER_PORT = 18002
DEFAULT_TRIGGER_URL = f"http://127.0.0.1:{DEFAULT_TRIGGER_PORT}/trigger"
DEFAULT_MAX_PIXELS = 512000
DEFAULT_ALERT_PROB_THRESHOLD = 0.02

PROACTIVE_VERIFY_SYSTEM_PROMPT = (
    "You are a precision robotic manipulation safety monitor inspecting synchronized "
    "camera views (cam_head, cam_left_wrist, cam_right_wrist) right after a robot action. "
    "Check whether a concrete physical execution problem is visible right now: "
    "(1) missed or empty grasp when the gripper closed without holding the target object, "
    "(2) held object slipped, twisted loose, or dropped from the fingers, "
    "(3) arm or held tool collided with or snagged on a container wall/obstacle, or "
    "(4) placed object rests crookedly on a rim/lip/divider or overhangs outside its matching recess. "
    "If YES, output '</response> ALERT: <concise factual issue and corrective hint for Python code>'. "
    "If execution is genuinely normal (approaching cleanly, securely holding the object, or "
    "properly seated flat inside its recess), output ONLY '</silence>'."
)

SILENCE_TOKEN = "</silence>"
RESPONSE_TOKEN = "</response>"
DELEGATION_MARKERS = ("</delegation>", "<delegation>", "</delegate>", "<delegate>")

USER_QUERY_HEADER = "[User Query (IMPORTANT — follow this instruction)]"
VIDEO_HISTORY_HEADER = (
    "[Video History]\n"
    "The following are summaries of earlier robot execution segments you can no longer see. "
    "Use them as background context, but prioritize the current visual frames and the "
    "User Query below when making decisions.\n"
)
QA_HISTORY_HEADER = (
    "[Q&A History]\n"
    "The following are earlier phase instructions and your triggered responses.\n\n"
)

# Exact RL-aligned system prompts from jd-opensource/JoyAI-VL-Interaction live_adapter.py.
JOYAI_SYSTEM_PROMPT_DELEGATION = """You are a real-time video streaming assistant observing a continuous camera feed frame by frame. The last frame represents the current moment.
## Action Format
At every inference step you MUST choose exactly one of the following three actions:
**Stay silent** — output ONLY:
</silence>
Choose this when nothing noteworthy has changed in the scene, no user query is pending, or there is nothing useful to say.
**Speak** — output the token followed by a concise reply:
</response> Your reply here.
Choose this when you observe something worth reporting or a significant state change, or when you can answer a user question based on available evidence.

**Delegate** — when a question is too hard or error-prone to answer reliably yourself, speak a brief note that you're delegating, then hand the question to the background solver:
</response> Brief note that you're delegating. </delegation> <the question>"""

JOYAI_SYSTEM_PROMPT_NO_DELEGATION = """You are a real-time video streaming assistant observing a continuous camera feed frame by frame. The last frame represents the current moment.
## Action Format
At every inference step you MUST choose exactly one of the following two actions:
**Stay silent** — output ONLY:
</silence>
Choose this when nothing noteworthy has changed in the scene, no user query is pending, or there is nothing useful to say.
**Speak** — output the token followed by a concise reply:
</response> Your reply here.
Choose this when you observe something worth reporting or a significant state change, or when you can answer a user question based on available evidence.

## Important
There is NO delegation action. NEVER output </delegation> or hand off questions to any background solver."""

PREDICT_SYSTEM_PROMPT = (
    "You are a precise robotic manipulation visual verifier. "
    "Evaluate ONLY what is directly visible in the latest camera observation (earlier frames "
    "are strictly for local motion/change comparison). "
    "If visibility, occlusion, or identity prevents establishing the fact with confidence, "
    "answer UNKNOWN. Output ONLY the requested single-token label."
)

_ANOMALY_KEYWORDS = (
    "alert", "anomaly", "drop", "dropped", "slip", "slipped", "miss", "missed",
    "fail", "failed", "collision", "collide", "tip", "tipped", "knock", "displace",
    "empty", "lost", "wrong", "stuck", "stall", "error", "not held", "not holding",
    "overhang", "perch", "perched", "outside", "misalign", "crooked", "rim", "divider",
)
_MILESTONE_KEYWORDS = (
    "done", "complete", "completed", "satisfied", "placed", "inserted",
    "resting on", "inside", "aligned", "succeeded", "grasped",
)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("HTTP redirects are not supported for local model endpoints")


def _local_opener():
    return build_opener(ProxyHandler({}), _NoRedirect())


def _softmax(logits: list[float]) -> list[float]:
    if not logits:
        return []
    peak = max(logits)
    exps = [math.exp(max(-60.0, v - peak)) for v in logits]
    total = sum(exps)
    if total <= 0 or not math.isfinite(total):
        uniform = 1.0 / len(logits)
        return [uniform] * len(logits)
    probs = [v / total for v in exps]
    # Guarantee exact sum == 1.0 within floating-point precision
    probs[-1] = max(0.0, 1.0 - sum(probs[:-1]))
    return probs


def _logsumexp(values: list[float]) -> float:
    if not values:
        return -30.0
    peak = max(values)
    return peak + math.log(sum(math.exp(max(-60.0, v - peak)) for v in values))


def build_robot_watch_query(
    phase: str,
    *,
    task: str | None = None,
    alerts: list[str] | None = None,
    done_when: str | None = None,
    allow_delegation: bool = True,
) -> str:
    """Build a crisp streaming User Query aligned with JoyAI-VL-Interaction's RL format."""
    parts = [
        f"You are monitoring a robot manipulation stream during phase: \"{phase.strip()}\"."
    ]
    if task and task.strip():
        parts.append(f"Overall task: \"{task.strip()}\".")
    parts.append(
        "Stay silent (output ONLY </silence>) whenever the robot is approaching, moving, or "
        "holding normally with no new anomaly or completed milestone."
    )
    watch_items = [a.strip() for a in (alerts or []) if isinstance(a, str) and a.strip()]
    if watch_items:
        parts.append(
            "Speak immediately with '</response> ALERT: <what happened>' ONLY if you visibly "
            "observe an anomaly such as: " + "; ".join(watch_items) + "."
        )
    else:
        parts.append(
            "Speak immediately with '</response> ALERT: <what happened>' ONLY if you visibly "
            "observe an execution failure (missed grasp, empty closed gripper, object slipped or "
            "dropped, unintended collision, or an object placed crookedly / perched on a container "
            "rim or divider / overhanging outside its matching recess)."
        )
    if done_when and done_when.strip():
        parts.append(
            f"Speak with '</response> MILESTONE: <evidence>' when this completion condition is "
            f"clearly satisfied: {done_when.strip()}."
        )
    if allow_delegation:
        parts.append(
            "If a critical manipulation outcome is heavily occluded or requires precise 3D "
            "re-planning by the main planner, use '</response> Uncertain view. </delegation> "
            "<what needs inspection>'."
        )
    return " ".join(parts)


def parse_joyai_output(
    raw_text: str,
    *,
    top_logprobs: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Normalize JoyAI-VL-Interaction output into a structured trigger decision."""
    raw = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()

    # Extract calibrated first-decision-token probabilities for </response> vs </silence>
    trigger_prob: float | None = None
    silence_prob: float | None = None
    if top_logprobs:
        for pos_map in top_logprobs[:3]:
            if not isinstance(pos_map, dict):
                continue
            sil_lps = [
                lp for tok, lp in pos_map.items()
                if tok.strip() == SILENCE_TOKEN or "silence>" in tok
            ]
            resp_lps = [
                lp for tok, lp in pos_map.items()
                if tok.strip() == RESPONSE_TOKEN or "response>" in tok
            ]
            if sil_lps or resp_lps:
                lp_sil = _logsumexp(sil_lps) if sil_lps else -20.0
                lp_resp = _logsumexp(resp_lps) if resp_lps else -20.0
                silence_prob, trigger_prob = _softmax([lp_sil, lp_resp])
                break

    if not raw:
        return dict(
            action="silence",
            normalized=SILENCE_TOKEN,
            should_interrupt=False,
            trigger_kind="none",
            message="",
            delegation_query=None,
            trigger_prob=trigger_prob,
            silence_prob=silence_prob,
            raw_output=raw_text or "",
        )

    # Locate earliest protocol tag
    positions = []
    for marker in (RESPONSE_TOKEN, SILENCE_TOKEN):
        idx = raw.find(marker)
        if idx != -1:
            positions.append((idx, marker))

    if positions:
        _, first_marker = min(positions, key=lambda item: item[0])
        if first_marker == SILENCE_TOKEN:
            return dict(
                action="silence",
                normalized=SILENCE_TOKEN,
                should_interrupt=False,
                trigger_kind="none",
                message="",
                delegation_query=None,
                trigger_prob=trigger_prob,
                silence_prob=silence_prob,
                raw_output=raw_text,
            )
        body = raw.split(RESPONSE_TOKEN, 1)[1].strip()
    else:
        body = raw

    # Check for delegation marker inside body
    delegation_query: str | None = None
    spoken_part = body
    for d_marker in DELEGATION_MARKERS:
        if d_marker in body:
            left, right = body.split(d_marker, 1)
            spoken_part = left.strip()
            delegation_query = " ".join(right.strip().split()) or spoken_part or "Inspect current scene"
            break

    first_line = " ".join(spoken_part.splitlines()[0].split()) if spoken_part else ""
    if delegation_query is not None:
        normalized = (
            f"{RESPONSE_TOKEN} {first_line} </delegation> {delegation_query}".strip()
            if first_line
            else f"{RESPONSE_TOKEN} Delegating inspection. </delegation> {delegation_query}"
        )
        return dict(
            action="delegate",
            normalized=normalized,
            should_interrupt=True,
            trigger_kind="delegate",
            message=first_line or "Delegating inspection.",
            delegation_query=delegation_query,
            trigger_prob=trigger_prob,
            silence_prob=silence_prob,
            raw_output=raw_text,
        )

    if not first_line:
        return dict(
            action="silence",
            normalized=SILENCE_TOKEN,
            should_interrupt=False,
            trigger_kind="none",
            message="",
            delegation_query=None,
            trigger_prob=trigger_prob,
            silence_prob=silence_prob,
            raw_output=raw_text,
        )

    lowered = first_line.casefold()
    if lowered.startswith("alert:") or any(k in lowered for k in _ANOMALY_KEYWORDS):
        kind = "anomaly"
    elif lowered.startswith("milestone:") or any(k in lowered for k in _MILESTONE_KEYWORDS):
        kind = "milestone"
    else:
        kind = "observation"

    return dict(
        action="response",
        normalized=f"{RESPONSE_TOKEN} {first_line}",
        should_interrupt=True,
        trigger_kind=kind,
        message=first_line,
        delegation_query=None,
        trigger_prob=trigger_prob,
        silence_prob=silence_prob,
        raw_output=raw_text,
    )


def _resolve_image_bytes(url_or_path: str) -> tuple[bytes, str]:
    """Load image bytes and mime type from a local path, file:// URL, or data: URL."""
    if url_or_path.startswith("data:"):
        match = re.match(r"^data:(image/[^;]+);base64,(.+)$", url_or_path, re.DOTALL)
        if not match:
            raise ValueError("Invalid data:image base64 URL")
        mime, encoded = match.groups()
        return base64.b64decode(encoded), mime
    if url_or_path.startswith("file://"):
        parsed = urlparse(url_or_path)
        path = Path(unquote(parsed.path)).expanduser().resolve()
    else:
        path = Path(url_or_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }.get(path.suffix.lower(), "image/png")
    return path.read_bytes(), mime


@functools.lru_cache(maxsize=256)
def _cached_file_data_url(path_str: str, mtime_ns: int, max_pixels: int) -> str:
    del mtime_ns
    raw, mime = _resolve_image_bytes(path_str)
    return _bytes_to_data_url(raw, mime=mime, max_pixels=max_pixels)


def _bytes_to_data_url(raw: bytes, *, mime: str = "image/jpeg", max_pixels: int = 307200) -> str:
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as img:
        img.load()
        width, height = img.size
        if max_pixels > 0 and width * height > max_pixels:
            scale = (max_pixels / (width * height)) ** 0.5
            img = img.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.LANCZOS)
        out = io.BytesIO()
        if mime == "image/png" and max_pixels <= 0:
            img.save(out, format="PNG")
            out_mime = "image/png"
        else:
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            img.save(out, format="JPEG", quality=90)
            out_mime = "image/jpeg"
    return f"data:{out_mime};base64,{base64.b64encode(out.getvalue()).decode('ascii')}"


def image_ref_to_data_url(url_or_path: str, *, max_pixels: int = 307200) -> str:
    if url_or_path.startswith("data:"):
        raw, mime = _resolve_image_bytes(url_or_path)
        return _bytes_to_data_url(raw, mime=mime, max_pixels=max_pixels)
    p = (
        Path(unquote(urlparse(url_or_path).path))
        if url_or_path.startswith("file://")
        else Path(url_or_path)
    ).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Image file not found: {p}")
    return _cached_file_data_url(str(p), p.stat().st_mtime_ns, max_pixels)


def compose_multiview_data_url(
    views: list[tuple[str, str]],
    *,
    panel_height: int = 448,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> str:
    """Stitch [(camera_name, path_or_data_url), ...] into one labeled multi-view frame."""
    if not views:
        raise ValueError("compose_multiview_data_url requires at least one camera view")
    if len(views) == 1:
        return image_ref_to_data_url(views[0][1], max_pixels=max_pixels)

    from PIL import Image, ImageDraw

    panels: list[tuple[str, Image.Image]] = []
    header_h = 22
    for cam_name, ref in views:
        raw, _ = _resolve_image_bytes(ref)
        with Image.open(io.BytesIO(raw)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            new_w = max(1, int(round(w * (panel_height / max(1, h)))))
            panels.append((cam_name, rgb.resize((new_w, panel_height), Image.LANCZOS)))

    gap = 4
    total_w = sum(p.width for _, p in panels) + gap * (len(panels) - 1)
    total_h = panel_height + header_h
    canvas = Image.new("RGB", (total_w, total_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for cam_name, panel in panels:
        draw.text((x + 6, 4), str(cam_name), fill=(240, 240, 240))
        canvas.paste(panel, (x, header_h))
        x += panel.width + gap

    if max_pixels > 0 and total_w * total_h > max_pixels:
        scale = (max_pixels / (total_w * total_h)) ** 0.5
        canvas = canvas.resize(
            (max(1, int(total_w * scale)), max(1, int(total_h * scale))),
            Image.LANCZOS,
        )
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=90)
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


class VLLMChatBackend:
    """Minimal zero-proxy OpenAI-compatible client for local vLLM serving JoyAI-VL-Interaction."""

    def __init__(
        self,
        api_base: str = DEFAULT_VLLM_API_BASE,
        model: str = DEFAULT_SERVED_MODEL,
        *,
        api_key: str = "EMPTY",
        timeout_s: float = 60.0,
    ):
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.opener = _local_opener()

    def health(self) -> bool:
        try:
            req = Request(f"{self.api_base}/models", method="GET")
            if self.api_key and self.api_key != "EMPTY":
                req.add_header("Authorization", f"Bearer {self.api_key}")
            with self.opener.open(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return isinstance(data.get("data"), list) and len(data["data"]) > 0
        except Exception:
            return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 1.0,
        skip_special_tokens: bool = False,
        logprobs: bool = True,
        top_logprobs: int = 10,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "logprobs": logprobs,
            "skip_special_tokens": skip_special_tokens,
        }
        if logprobs:
            payload["top_logprobs"] = top_logprobs
        if extra_body:
            payload.update(extra_body)

        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key and self.api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = Request(
            f"{self.api_base}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        with self.opener.open(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        choice = (raw.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content")) or ""
        extracted_lps: list[dict[str, float]] = []
        lp_content = ((choice.get("logprobs") or {}).get("content")) or []
        for pos in lp_content:
            pos_map: dict[str, float] = {}
            tok = pos.get("token")
            if isinstance(tok, str) and isinstance(pos.get("logprob"), (int, float)):
                pos_map[tok] = float(pos["logprob"])
            for cand in pos.get("top_logprobs") or []:
                ctok = cand.get("token")
                clp = cand.get("logprob")
                if isinstance(ctok, str) and isinstance(clp, (int, float)):
                    pos_map[ctok] = max(pos_map.get(ctok, -1e9), float(clp))
            extracted_lps.append(pos_map)

        return dict(
            text=text,
            top_logprobs=extracted_lps,
            usage=raw.get("usage") or {},
            raw=raw,
        )


def _score_ternary_from_chat(result: dict[str, Any]) -> dict[str, float]:
    """Extract calibrated {yes, no, unknown} probabilities from token logprobs + text fallback."""
    text = (result.get("text") or "").strip()
    top_lps: list[dict[str, float]] = result.get("top_logprobs") or []

    # Find the first informative content token (skipping protocol tags like </response> or whitespace)
    for pos_map in top_lps:
        if not pos_map:
            continue
        top_tok = max(pos_map, key=pos_map.get).strip()
        if top_tok in ("", RESPONSE_TOKEN, SILENCE_TOKEN, "<think>", "</think>"):
            continue
        buckets: dict[str, list[float]] = {"yes": [], "no": [], "unknown": []}
        for tok, lp in pos_map.items():
            clean = re.sub(r"[^a-zA-Z]", "", tok).casefold()
            if clean in ("yes", "y", "true"):
                buckets["yes"].append(lp)
            elif clean in ("no", "n", "false"):
                buckets["no"].append(lp)
            elif clean in ("unknown", "uncertain", "unsure", "u", "unk"):
                buckets["unknown"].append(lp)
        if any(buckets.values()):
            lps = [
                _logsumexp(buckets["yes"]) if buckets["yes"] else -20.0,
                _logsumexp(buckets["no"]) if buckets["no"] else -20.0,
                _logsumexp(buckets["unknown"]) if buckets["unknown"] else -20.0,
            ]
            py, pn, pu = _softmax(lps)
            return {"yes": py, "no": pn, "unknown": pu}

    # Deterministic fallback if logprobs omitted or model answered after preamble
    cleaned = text
    if RESPONSE_TOKEN in cleaned:
        cleaned = cleaned.split(RESPONSE_TOKEN, 1)[1]
    words = re.findall(r"[a-zA-Z]+", cleaned.casefold())
    first = words[0] if words else "unknown"
    if first in ("yes", "true"):
        return {"yes": 0.92, "no": 0.04, "unknown": 0.04}
    if first in ("no", "false"):
        return {"yes": 0.04, "no": 0.92, "unknown": 0.04}
    return {"yes": 0.05, "no": 0.05, "unknown": 0.90}


def _score_multi_choice_from_chat(
    result: dict[str, Any],
    candidate_keys: list[str],
) -> dict[str, float]:
    """Score arbitrary N-way choice questions via letter labels A, B, C, ..."""
    letters = [chr(ord("A") + i) for i in range(len(candidate_keys))]
    top_lps: list[dict[str, float]] = result.get("top_logprobs") or []

    for pos_map in top_lps:
        if not pos_map:
            continue
        top_tok = max(pos_map, key=pos_map.get).strip()
        if top_tok in ("", RESPONSE_TOKEN, SILENCE_TOKEN, "<think>", "</think>"):
            continue
        buckets: list[list[float]] = [[] for _ in letters]
        for tok, lp in pos_map.items():
            clean = re.sub(r"[^A-Za-z]", "", tok).upper()
            if clean in letters:
                buckets[letters.index(clean)].append(lp)
        if any(buckets):
            lps = [_logsumexp(b) if b else -20.0 for b in buckets]
            probs = _softmax(lps)
            return dict(zip(candidate_keys, probs, strict=True))

    cleaned = (result.get("text") or "")
    if RESPONSE_TOKEN in cleaned:
        cleaned = cleaned.split(RESPONSE_TOKEN, 1)[1]
    tokens = re.findall(r"[A-Za-z_]+", cleaned)
    if tokens:
        head = tokens[0].upper()
        if head in letters:
            idx = letters.index(head)
            base = 0.08 / max(1, len(candidate_keys) - 1)
            probs = [0.92 if i == idx else base for i in range(len(candidate_keys))]
            probs[-1] = max(0.0, 1.0 - sum(probs[:-1]))
            return dict(zip(candidate_keys, probs, strict=True))
    uniform = 1.0 / len(candidate_keys)
    probs = [uniform] * len(candidate_keys)
    probs[-1] = max(0.0, 1.0 - sum(probs[:-1]))
    return dict(zip(candidate_keys, probs, strict=True))


def _format_proprio_line(proprio: dict[str, Any] | None) -> str:
    """Render compact proprioceptive / controller telemetry for the streaming prompt."""
    if not isinstance(proprio, dict) or not proprio:
        return ""
    bits: list[str] = []
    tool = proprio.get("tool")
    if tool:
        steps = proprio.get("executed_steps")
        bits.append(f"tool={tool}" + (f"({steps} steps)" if steps is not None else ""))
    for key in (
        "arm", "status", "stop_reason", "motion_event", "stalled",
        "table_contact_stalled", "holding", "closed_opening",
        "retained_closure", "left_opening", "right_opening",
    ):
        val = proprio.get(key)
        if val is not None and val != "":
            bits.append(f"{key}={val}")
    return f"[Robot Action Telemetry: {', '.join(bits)}]" if bits else ""


def _is_proprio_suspicious(proprio: dict[str, Any] | None) -> tuple[bool, str]:
    """Detect controller/gripper outcomes that warrant a visual anomaly check."""
    if not isinstance(proprio, dict) or not proprio:
        return False, ""
    tool = str(proprio.get("tool") or "")
    closed = proprio.get("closed")
    holding = proprio.get("holding")
    closed_op = proprio.get("closed_opening")
    retained = proprio.get("retained_closure")
    if tool in ("delta_grasp", "grip", "set_gripper"):
        if closed is True and holding is False:
            return True, "gripper_closed_not_holding"
        if isinstance(closed_op, (int, float)) and closed_op <= 0.015:
            return True, f"near_zero_closed_opening({closed_op})"
        if retained is False and closed is True:
            return True, "closure_lost_during_lift"
    if proprio.get("stalled") is True and not proprio.get("table_contact_stalled"):
        return True, "unexpected_contact_or_stall"
    stop_reason = str(proprio.get("stop_reason") or "")
    if stop_reason and (
        stop_reason in (
            "contact_or_stall",
            "approach_not_reached",
            "alignment_tolerance_not_met",
            "final_target_not_reached",
            "lift_not_reached",
        )
        or "tracking_error" in stop_reason
    ):
        return True, f"stop_reason:{stop_reason}"
    if proprio.get("motion_event") == "motion_incomplete":
        return True, "motion_incomplete"
    return False, ""


class JoyAIStreamSession:
    """Per-episode stateful streaming buffer mirroring JoyAI live_adapter.py."""

    def __init__(
        self,
        session_id: str,
        *,
        max_window_turns: int = 10,
        frame_seconds: float = 1.0,
        alert_prob_threshold: float = DEFAULT_ALERT_PROB_THRESHOLD,
    ):
        self.session_id = session_id
        self.max_window_turns = max_window_turns
        self.frame_seconds = frame_seconds
        self.alert_prob_threshold = alert_prob_threshold
        self.lock = threading.Lock()
        self.turn_count = 0
        self.frame_count = 0
        self.epoch_t0: float | None = None
        self.last_t_sec: float = -0.1
        self.current_query: str | None = None
        self.query_start_time: str | None = None
        self.query_injected_in_window = False
        self.messages: list[dict[str, Any]] = []
        self.qa_history: list[dict[str, Any]] = []
        self.event_summaries: list[str] = []

    def _resolve_stream_seconds(
        self, step_id: int | None, timestamp_s: float | None
    ) -> float:
        """Convert step_id or wall timestamp into OOD-free monotonic relative video seconds."""
        if isinstance(step_id, (int, float)) and not isinstance(step_id, bool) and math.isfinite(step_id):
            raw_t = max(0.0, float(step_id) / 25.0)
        elif timestamp_s is not None and math.isfinite(timestamp_s):
            ts = float(timestamp_s)
            if abs(ts) > 1e6:  # Rebase Unix epoch timestamps relative to session start
                if self.epoch_t0 is None:
                    self.epoch_t0 = ts
                raw_t = max(0.0, ts - self.epoch_t0)
            else:
                raw_t = max(0.0, ts)
        else:
            raw_t = self.frame_count * self.frame_seconds
        t_sec = round(max(self.last_t_sec + 0.1 if self.last_t_sec >= 0.0 else 0.0, raw_t), 1)
        self.last_t_sec = t_sec
        return t_sec

    def step_stream(
        self,
        backend: VLLMChatBackend,
        *,
        views: list[tuple[str, str]],
        query: str,
        step_id: int | None = None,
        timestamp_s: float | None = None,
        proprio: dict[str, Any] | None = None,
        multiview_mode: str = "composite",
        max_pixels: int = DEFAULT_MAX_PIXELS,
        allow_delegation: bool = True,
        alert_prob_threshold: float | None = None,
        enable_probe: bool = True,
        temperature: float = 0.0,
        max_tokens: int = 96,
    ) -> dict[str, Any]:
        with self.lock:
            t_sec = self._resolve_stream_seconds(step_id, timestamp_s)
            time_marker = f"{t_sec:.1f} seconds"

            normalized_query = (query or "").strip()
            query_changed = normalized_query and normalized_query != self.current_query
            if query_changed:
                self.current_query = normalized_query
                self.query_start_time = time_marker
                self.query_injected_in_window = True

            # Slide window if needed while preserving QA & event history
            while len(self.messages) >= self.max_window_turns * 2:
                dropped_user = self.messages.pop(0)
                dropped_asst = self.messages.pop(0) if self.messages else None
                if dropped_asst and str(dropped_asst.get("content", "")).startswith(RESPONSE_TOKEN):
                    t_old = ""
                    for item in dropped_user.get("content", []):
                        if isinstance(item, dict) and item.get("type") == "text":
                            txt = str(item.get("text", ""))
                            if txt.startswith("<") and txt.endswith(">"):
                                t_old = txt
                    self.event_summaries.append(f"{t_old} {dropped_asst['content']}".strip())
                    self.event_summaries = self.event_summaries[-12:]
                self.query_injected_in_window = False

            user_content: list[dict[str, Any]] = []
            if query_changed or not self.query_injected_in_window:
                if self.current_query:
                    user_content.append({
                        "type": "text",
                        "text": f"{USER_QUERY_HEADER}\n{self.current_query}",
                    })
                    self.query_injected_in_window = True

            proprio_line = _format_proprio_line(proprio)
            marker_text = f"<{time_marker}>" + (f" {proprio_line}" if proprio_line else "")
            user_content.append({"type": "text", "text": marker_text})
            latest_image_blocks: list[dict[str, Any]] = []
            if multiview_mode == "composite":
                data_url = compose_multiview_data_url(views, max_pixels=max_pixels)
                img_block = {"type": "image_url", "image_url": {"url": data_url}}
                user_content.append(img_block)
                latest_image_blocks.append(img_block)
                self.frame_count += 1
            else:
                for cam_name, ref in views:
                    lbl_block = {"type": "text", "text": f"[{cam_name}]"}
                    img_block = {
                        "type": "image_url",
                        "image_url": {"url": image_ref_to_data_url(ref, max_pixels=max_pixels)},
                    }
                    user_content.append(lbl_block)
                    user_content.append(img_block)
                    latest_image_blocks.extend([lbl_block, img_block])
                    self.frame_count += 1

            self.messages.append({"role": "user", "content": user_content})
            self.turn_count += 1

            # Build full HTTP messages with system prompt + optional history prefix
            sys_prompt = (
                JOYAI_SYSTEM_PROMPT_DELEGATION
                if allow_delegation
                else JOYAI_SYSTEM_PROMPT_NO_DELEGATION
            )
            http_messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
            window_copy = copy.deepcopy(self.messages)
            if self.event_summaries and window_copy:
                hist_text = VIDEO_HISTORY_HEADER + "\n".join(self.event_summaries)
                window_copy[0]["content"] = [{"type": "text", "text": hist_text}] + list(
                    window_copy[0]["content"]
                )
            http_messages.extend(window_copy)

            t0 = time.perf_counter()
            chat_res = backend.chat(
                http_messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.9 if temperature > 0 else 1.0,
                skip_special_tokens=False,
                logprobs=True,
                top_logprobs=10,
            )
            vllm_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            decision = parse_joyai_output(
                chat_res["text"],
                top_logprobs=chat_res["top_logprobs"],
            )

            # Logprob-calibrated & proprio-guided anomaly probe to overcome human-video silence bias
            eff_thresh = (
                float(alert_prob_threshold)
                if alert_prob_threshold is not None
                else self.alert_prob_threshold
            )
            p_trig0 = decision.get("trigger_prob")
            suspicious_proprio, proprio_reason = _is_proprio_suspicious(proprio)
            prob_spiked = (
                p_trig0 is not None and eff_thresh > 0.0 and p_trig0 >= eff_thresh
            )
            if enable_probe and decision["action"] == "silence" and (prob_spiked or suspicious_proprio):
                probe_reasons: list[str] = []
                if prob_spiked:
                    probe_reasons.append(f"trigger_prob={p_trig0:.4f}>={eff_thresh:.4f}")
                if suspicious_proprio:
                    probe_reasons.append(proprio_reason)
                probe_prompt = (
                    f"{self.current_query or ''}\n"
                    f"Latest frame: <{time_marker}> {proprio_line}\n"
                    f"Verification trigger: {', '.join(probe_reasons)}.\n"
                    "Inspect all camera panels carefully right now: did a grasp miss/close empty, "
                    "did an object slip/drop, did the arm/tool snag a container wall, or is a "
                    "placed object overhanging a rim/divider? Reply '</response> ALERT: ...' "
                    "ONLY if visually confirmed, else '</silence>'."
                ).strip()
                probe_msgs = [
                    {"role": "system", "content": PROACTIVE_VERIFY_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [*latest_image_blocks, {"type": "text", "text": probe_prompt}],
                    },
                ]
                tp0 = time.perf_counter()
                probe_res = backend.chat(
                    probe_msgs,
                    max_tokens=64,
                    temperature=0.0,
                    top_p=1.0,
                    skip_special_tokens=False,
                    logprobs=True,
                    top_logprobs=10,
                )
                probe_ms = round((time.perf_counter() - tp0) * 1000.0, 2)
                vllm_ms = round(vllm_ms + probe_ms, 2)
                probe_dec = parse_joyai_output(
                    probe_res["text"],
                    top_logprobs=probe_res["top_logprobs"],
                )
                decision["probe_triggered"] = True
                decision["probe_reason"] = ",".join(probe_reasons)
                decision["initial_trigger_prob"] = p_trig0
                if probe_dec["action"] in ("response", "delegate") and probe_dec["trigger_kind"] in (
                    "anomaly",
                    "delegate",
                ):
                    probe_dec["probe_triggered"] = True
                    probe_dec["probe_reason"] = ",".join(probe_reasons)
                    probe_dec["initial_trigger_prob"] = p_trig0
                    decision = probe_dec

            # Store normalized assistant turn in streaming history (exact JoyAI protocol)
            self.messages.append({"role": "assistant", "content": decision["normalized"]})
            if decision["should_interrupt"]:
                self.qa_history.append({
                    "time": time_marker,
                    "step_id": step_id,
                    "query": self.current_query,
                    "response": decision["normalized"],
                })

            decision.update(
                session_id=self.session_id,
                turn=self.turn_count,
                step_id=step_id,
                time_marker=time_marker,
                vllm_ms=vllm_ms,
                usage=chat_res["usage"],
            )
            return decision


class JoyAITriggerEngine:
    """Unified engine handling both Valen /predict and native JoyAI /trigger."""

    def __init__(
        self,
        backend: VLLMChatBackend,
        *,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        multiview_mode: str = "composite",
        alert_prob_threshold: float = DEFAULT_ALERT_PROB_THRESHOLD,
        max_workers: int = 6,
    ):
        self.backend = backend
        self.max_pixels = max_pixels
        self.multiview_mode = multiview_mode
        self.alert_prob_threshold = alert_prob_threshold
        self.max_workers = max_workers
        self._sessions_lock = threading.Lock()
        self.sessions: dict[str, JoyAIStreamSession] = {}

    def get_session(self, session_id: str) -> JoyAIStreamSession:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(session_id or "default")).strip("._")[:120]
        safe = safe or "default"
        with self._sessions_lock:
            sess = self.sessions.get(safe)
            if sess is None:
                sess = JoyAIStreamSession(safe, alert_prob_threshold=self.alert_prob_threshold)
                self.sessions[safe] = sess
            return sess

    def reset_session(self, session_id: str) -> dict[str, Any]:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(session_id or "default")).strip("._")[:120]
        safe = safe or "default"
        with self._sessions_lock:
            removed = self.sessions.pop(safe, None) is not None
        return {"ok": True, "session_id": safe, "removed": removed}

    def trigger(self, packet: dict[str, Any]) -> dict[str, Any]:
        """Native proactive streaming trigger call."""
        if not isinstance(packet, dict):
            raise ValueError("Trigger payload must be a JSON object")
        session_id = str(packet.get("session_id") or "default")
        phase = str(packet.get("phase") or "manipulation")
        query = packet.get("query")
        allow_delegation = bool(packet.get("allow_delegation", True))
        if not isinstance(query, str) or not query.strip():
            query = build_robot_watch_query(
                phase,
                task=packet.get("task"),
                alerts=packet.get("alerts"),
                done_when=packet.get("done_when"),
                allow_delegation=allow_delegation,
            )

        raw_images = packet.get("images") or []
        if not isinstance(raw_images, list) or not raw_images:
            raise ValueError("Trigger payload requires a non-empty 'images' list")
        views: list[tuple[str, str]] = []
        for idx, item in enumerate(raw_images):
            if isinstance(item, dict):
                cam = str(item.get("camera") or f"cam_{idx}")
                ref = str(item.get("path") or item.get("url") or "")
            else:
                cam = f"cam_{idx}"
                ref = str(item)
            if not ref:
                raise ValueError("Each image item requires 'path' or 'url'")
            views.append((cam, ref))

        session = self.get_session(session_id)
        return session.step_stream(
            self.backend,
            views=views,
            query=query,
            step_id=packet.get("step_id"),
            timestamp_s=packet.get("timestamp_s"),
            proprio=packet.get("proprio") if isinstance(packet.get("proprio"), dict) else None,
            multiview_mode=str(packet.get("multiview_mode") or self.multiview_mode),
            max_pixels=int(packet.get("max_pixels") or self.max_pixels),
            allow_delegation=allow_delegation,
            alert_prob_threshold=(
                float(packet["alert_prob_threshold"])
                if packet.get("alert_prob_threshold") is not None
                else None
            ),
            enable_probe=bool(packet.get("enable_probe", True)),
            temperature=float(packet.get("temperature", 0.0)),
            max_tokens=int(packet.get("max_tokens", 96)),
        )

    def predict(self, packet: dict[str, Any]) -> dict[str, Any]:
        """100% Valen-compatible /predict handler with shared-prefix KV caching."""
        req = packet.get("request") if isinstance(packet.get("request"), dict) else packet
        if not isinstance(req, dict):
            raise ValueError("Predict payload must be a JSON object")
        questions = req.get("questions")
        if not isinstance(questions, dict) or not questions:
            raise ValueError("Predict payload requires non-empty 'questions' mapping")
        messages = (req.get("state") or {}).get("messages") or []
        if not isinstance(messages, list) or not messages:
            raise ValueError("Predict payload requires state.messages")

        # Build shared multimodal scene prefix once so all questions hit vLLM prefix cache
        raw_content = messages[-1].get("content") or []
        shared_content: list[dict[str, Any]] = []
        for block in raw_content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                txt = str(block.get("text", ""))
                # Strip verbose local paths from JSON metadata block while keeping step/camera context
                try:
                    meta = json.loads(txt)
                    if isinstance(meta, dict) and "frames" in meta:
                        slim_frames = [
                            {
                                "observation_id": f.get("observation_id"),
                                "step_id": f.get("step_id"),
                                "cameras": [img.get("camera") for img in f.get("images", [])],
                            }
                            for f in meta.get("frames", [])
                            if isinstance(f, dict)
                        ]
                        txt = json.dumps({
                            "input_format": meta.get("input_format"),
                            "scope": meta.get("scope"),
                            "frames": slim_frames,
                            "instruction": meta.get("instruction", ""),
                        })
                except Exception:
                    pass
                shared_content.append({"type": "text", "text": txt})
            elif btype == "image_url":
                img_obj = block.get("image_url")
                url = img_obj.get("url") if isinstance(img_obj, dict) else img_obj
                if not isinstance(url, str) or not url:
                    raise ValueError("Missing image_url.url in /predict packet")
                shared_content.append({
                    "type": "image_url",
                    "image_url": {"url": image_ref_to_data_url(url, max_pixels=self.max_pixels)},
                })

        def _eval_one(qid: str, qspec: dict[str, Any]) -> tuple[str, dict[str, Any], int, int]:
            qtype = qspec.get("type", "choice")
            instr = str(qspec.get("instructions") or "").strip()
            criteria = qspec.get("criteria") or {
                "yes": "The stated visual fact is visible in the latest observation.",
                "no": "The stated visual fact is visibly false in the latest observation.",
                "unknown": "The images do not establish this fact; visibility or identity is insufficient.",
            }
            if qtype == "choice" and set(criteria) == {"yes", "no", "unknown"}:
                prompt = (
                    f"[Visual Fact Question]\n{instr}\n\n"
                    "Answer for the LATEST observation using EXACTLY one word:\n"
                    "- YES: clearly visible and true in the latest observation.\n"
                    "- NO: clearly visible and false in the latest observation.\n"
                    "- UNKNOWN: occluded, out of view, or insufficient visual evidence.\n"
                    "Label:"
                )
                msgs = [
                    {"role": "system", "content": PREDICT_SYSTEM_PROMPT},
                    {"role": "user", "content": shared_content + [{"type": "text", "text": prompt}]},
                ]
                res = self.backend.chat(
                    msgs, max_tokens=5, temperature=0.0, skip_special_tokens=True,
                    logprobs=True, top_logprobs=20,
                )
                probs = _score_ternary_from_chat(res)
                winner = max(probs, key=probs.get)
                ans = {
                    "type": "choice",
                    "probabilities": probs,
                    "choice": winner,
                    "confidence": probs[winner],
                }
            elif qtype == "choice":
                cand_keys = list(criteria.keys())
                options_lines = [
                    f"{chr(ord('A') + idx)}. ({key}) {criteria[key]}"
                    for idx, key in enumerate(cand_keys)
                ]
                letters_str = ", ".join(chr(ord("A") + i) for i in range(len(cand_keys)))
                prompt = (
                    f"[Visual Evaluation]\n{instr}\n\nOptions:\n"
                    + "\n".join(options_lines)
                    + f"\n\nReply with ONLY the single option letter ({letters_str}):"
                )
                msgs = [
                    {"role": "system", "content": PREDICT_SYSTEM_PROMPT},
                    {"role": "user", "content": shared_content + [{"type": "text", "text": prompt}]},
                ]
                res = self.backend.chat(
                    msgs, max_tokens=5, temperature=0.0, skip_special_tokens=True,
                    logprobs=True, top_logprobs=20,
                )
                probs = _score_multi_choice_from_chat(res, cand_keys)
                winner = max(probs, key=probs.get)
                ans = {
                    "type": "choice",
                    "probabilities": probs,
                    "choice": winner,
                    "confidence": probs[winner],
                }
            elif qtype == "noul":
                prompt = (
                    f"[Visual Monitoring Question]\n{instr}\n\n"
                    "Answer with EXACTLY one word: YES, NO, or UNKNOWN.\nLabel:"
                )
                msgs = [
                    {"role": "system", "content": PREDICT_SYSTEM_PROMPT},
                    {"role": "user", "content": shared_content + [{"type": "text", "text": prompt}]},
                ]
                res = self.backend.chat(
                    msgs, max_tokens=5, temperature=0.0, skip_special_tokens=True,
                    logprobs=True, top_logprobs=20,
                )
                probs = _score_ternary_from_chat(res)
                noul_score = min(1.0, max(0.0, probs["yes"] + 0.5 * probs["unknown"]))
                ans = {"type": "noul", "noul": noul_score, "probabilities": probs}
            else:
                raise ValueError(f"Unsupported question type: {qtype!r}")

            usage = res.get("usage") or {}
            return (
                qid,
                ans,
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
            )

        items = list(questions.items())
        answers: dict[str, Any] = {}
        in_toks = 0
        out_toks = 0
        # Run first question to warm vLLM prefix cache for this frame batch, then fan out remaining
        first_qid, first_ans, p0, c0 = _eval_one(*items[0])
        answers[first_qid] = first_ans
        in_toks += p0
        out_toks += c0
        if len(items) > 1:
            workers = min(self.max_workers, len(items) - 1)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_eval_one, qid, qspec) for qid, qspec in items[1:]]
                for fut in futures:
                    qid, ans, pt, ct = fut.result()
                    answers[qid] = ans
                    in_toks += pt
                    out_toks += ct

        return {
            "model": "JoyAI-VL-Interaction",
            "answers": answers,
            "usage": {"input_tokens": in_toks, "output_tokens": out_toks},
        }


class JoyAIClient:
    """HTTP client for JoyAI-VL-Interaction /trigger and /reset endpoints."""

    def __init__(self, url: str = DEFAULT_TRIGGER_URL, *, timeout_s: float = 30.0):
        parsed = urlsplit(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.fragment
        ):
            raise ValueError("JoyAI trigger URL must be HTTP(S) without credentials or fragments")
        self.url = url
        base_path = parsed.path.rsplit("/", 1)[0] if "/" in parsed.path else ""
        self.reset_url = f"{parsed.scheme}://{parsed.netloc}{base_path}/reset"
        self.timeout_s = timeout_s
        self.opener = _local_opener()

    def trigger(self, packet: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(packet, allow_nan=False).encode("utf-8")
        req = Request(self.url, data=data, headers={"Content-Type": "application/json"}, method="POST")
        with self.opener.open(req, timeout=self.timeout_s) as resp:
            body = resp.read(64 * 1024 + 1)
        if len(body) > 64 * 1024:
            raise ValueError("JoyAI trigger response exceeds 64 KiB")
        return json.loads(body)

    def reset(self, session_id: str) -> dict[str, Any]:
        data = json.dumps({"session_id": session_id}, allow_nan=False).encode("utf-8")
        req = Request(
            self.reset_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.opener.open(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read(16 * 1024))


def make_joyai_http_handler(engine: JoyAITriggerEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - BaseHTTPRequestHandler signature
            return

        def _reply(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/health":
                vllm_ok = engine.backend.health()
                self._reply(
                    200 if vllm_ok else 503,
                    {
                        "ready": vllm_ok,
                        "ok": vllm_ok,
                        "model": "JoyAI-VL-Interaction",
                        "vllm_api_base": engine.backend.api_base,
                        "served_model": engine.backend.model,
                        "sessions": len(engine.sessions),
                    },
                )
                return
            self._reply(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path not in ("/predict", "/trigger", "/reset", "/v1/streaming/reset"):
                self._reply(404, {"error": "not found"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16 * 1024 * 1024:
                    self._reply(413, {"error": "invalid body size"})
                    return
                payload = json.loads(self.rfile.read(size).decode("utf-8"))
                if self.path == "/predict":
                    self._reply(200, engine.predict(payload))
                elif self.path == "/trigger":
                    self._reply(200, engine.trigger(payload))
                else:
                    sid = (
                        self.headers.get("x-streaming-session")
                        or payload.get("session_id")
                        or "default"
                    )
                    self._reply(200, engine.reset_session(str(sid)))
            except Exception as exc:
                traceback.print_exc()
                self._reply(500, {"error": type(exc).__name__, "detail": str(exc)})

    return Handler


def add_serve_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_TRIGGER_PORT)
    parser.add_argument(
        "--vllm-api-base",
        default=setting("JOYAI_VLLM_API_BASE", DEFAULT_VLLM_API_BASE),
        help=f"OpenAI-compatible vLLM base URL (default: {DEFAULT_VLLM_API_BASE})",
    )
    parser.add_argument(
        "--served-model",
        default=setting("JOYAI_SERVED_MODEL", DEFAULT_SERVED_MODEL),
    )
    parser.add_argument("--api-key", default=setting("JOYAI_API_KEY", "EMPTY"))
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument(
        "--alert-prob-threshold",
        type=float,
        default=float(setting("JOYAI_ALERT_PROB_THRESHOLD", DEFAULT_ALERT_PROB_THRESHOLD)),
        help="First-token P(</response>) threshold triggering visual anomaly verification probe",
    )
    parser.add_argument(
        "--multiview-mode",
        choices=("composite", "separate"),
        default="composite",
    )


def run_server(args: argparse.Namespace) -> int:
    backend = VLLMChatBackend(
        api_base=args.vllm_api_base,
        model=args.served_model,
        api_key=args.api_key,
        timeout_s=args.timeout_s,
    )
    engine = JoyAITriggerEngine(
        backend,
        max_pixels=args.max_pixels,
        multiview_mode=args.multiview_mode,
        alert_prob_threshold=args.alert_prob_threshold,
    )
    with ThreadingHTTPServer((args.host, args.port), make_joyai_http_handler(engine)) as server:
        print(
            f"JOYAI_TRIGGER_HTTP_READY http://{args.host}:{args.port} "
            f"(predict=/predict, trigger=/trigger, vllm={args.vllm_api_base})",
            flush=True,
        )
        server.serve_forever()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JoyAI-VL-Interaction Trigger & Valen Bridge Server")
    add_serve_arguments(parser)
    return run_server(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
