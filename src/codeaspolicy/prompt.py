# Copyright 2026 CodeAsPolicy Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Model-facing prompt built from the live library.

The API reference is generated from :class:`codeaspolicy.libero.LiberoRobot`'s
signatures and docstrings (``inspect``), so the model always sees exactly the
functions the host will inject.  The operating knowledge is a hand-written
markdown file that carries the same manipulation lessons RPent gives its
tool-calling agent, rewritten for someone who writes a program instead of
issuing one call per turn.
"""

from __future__ import annotations

import inspect
import json
import os
import textwrap
from dataclasses import dataclass, field, fields, is_dataclass, replace
from importlib import resources
from pathlib import Path
from typing import Any

from ._robot import PRIMITIVE_SETS, RobotBase, delta_vla_configured, effective_primitives
from .libero import RESULT_TYPES, LiberoRobot
from .task_acceptance import (
    acceptance_sha256,
    load_acceptance,
    normalize_acceptance,
    render_acceptance,
)

_HOST_ONLY = frozenset({"ledger", "backend"})
_LINE = 88


def _annotation(value: Any) -> str:
    if value is inspect.Parameter.empty:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, type):
        return value.__name__
    return str(value).replace("typing.", "")


def _format_parameters(sig: inspect.Signature, hidden: frozenset[str] = frozenset()) -> list[str]:
    parts: list[str] = []
    seen_kw_only = False
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if name in hidden:
            # Only optional parameters may be left out of a rendered signature.
            if param.default is inspect.Parameter.empty:
                raise ValueError(f"cannot hide required parameter {name!r}")
            continue
        if param.kind is inspect.Parameter.KEYWORD_ONLY and not seen_kw_only:
            parts.append("*")
            seen_kw_only = True
        text = name
        annotation = _annotation(param.annotation)
        if annotation:
            text += f": {annotation}"
        if param.default is not inspect.Parameter.empty:
            text += f" = {param.default!r}" if annotation else f"={param.default!r}"
        parts.append(text)
    return parts


def _render_callable(owner: str, name: str, fn: Any, *, doc_override: str | None = None,
                     hidden_params: frozenset[str] = frozenset()) -> str:
    sig = inspect.signature(fn)
    params = _format_parameters(sig, hidden_params)
    ret = _annotation(sig.return_annotation)
    suffix = f" -> {ret}" if ret else ""
    head = f"{owner}.{name}({', '.join(params)}){suffix}"
    if len(head) > _LINE:
        joined = ",\n    ".join(params)
        head = f"{owner}.{name}(\n    {joined},\n){suffix}"
    doc = doc_override if doc_override is not None else (inspect.getdoc(fn) or "")
    return head + "\n" + textwrap.indent(doc, "    ") if doc else head


def _render_property(owner: str, name: str, prop: property) -> str:
    fn = prop.fget
    ret = ""
    if fn is not None:
        ret = _annotation(inspect.signature(fn).return_annotation)
    head = f"{owner}.{name}" + (f" -> {ret}" if ret else "") + "  (read-only attribute)"
    doc = inspect.getdoc(fn) if fn is not None else ""
    return head + ("\n" + textwrap.indent(doc, "    ") if doc else "")


_SLIM_AUDIT_FIELDS = frozenset({
    "provenance",
    "trajectory",
    "tracking",
    "planned_path",
    "clearance_retreat_m",
    "still_streak",
    "peak_pixel_diff",
    "motion_detected",
    "eef_pos",
    "eef_quat",
    "start_xyz",
    "truncated",
    "step_limit",
    "arms",
    "source_center_xyz",
    "alternatives",
    "wall_hug",
    "clearance",
    # host bookkeeping already summarised by the result's one-line repr / steps_left
    "observation_id",
    "remaining_steps",
    "status",
    "ik_error",
    "dry_run",
    "commanded",
    "step",
})


def _render_result_type(cls: type, *, slim: bool = False) -> str:
    parts = []
    for item in fields(cls):
        if slim and item.name in _SLIM_AUDIT_FIELDS:
            continue
        parts.append(f"{item.name}: {_annotation(item.type)}")
    head = f"class {cls.__name__}({', '.join(parts)})"
    if len(head) > _LINE:
        head = f"class {cls.__name__}(\n    " + ",\n    ".join(parts) + ",\n)"
    if slim:
        doc_first = (inspect.getdoc(cls) or "").splitlines()
        short_doc = f"    {doc_first[0]}" if doc_first else ""
        return f"{head}\n{short_doc}" if short_doc else head
    extra = []
    for name, member in vars(cls).items():
        if isinstance(member, property) and not name.startswith("_"):
            ret = _annotation(inspect.signature(member.fget).return_annotation)
            doc = inspect.getdoc(member.fget) or ""
            extra.append(f"    .{name} -> {ret}: {doc}")
    doc = inspect.getdoc(cls) or ""
    body = textwrap.indent(doc, "    ") if doc else ""
    return "\n".join(part for part in [head, body, *extra] if part)


def _public_members(robot_cls: type) -> dict[str, Any]:
    """Public methods and properties in definition order, base classes first.

    An override keeps the position of the member it overrides, so a robot
    that re-documents ``image`` for its own cameras does not reorder the
    reference.  ``RobotBase``'s configuration attributes never show, and
    neither do the members the robot declares absent (``ABSENT_MEMBERS``).
    """

    absent = frozenset(getattr(robot_cls, "ABSENT_MEMBERS", ()))
    members: dict[str, Any] = {}
    for klass in reversed(robot_cls.__mro__):
        if klass is object:
            continue
        for name, member in vars(klass).items():
            if name.startswith("_") or name in _HOST_ONLY or name in absent:
                continue
            if isinstance(member, property) or inspect.isfunction(member):
                members[name] = member
    return members


def _return_type_name(member: Any) -> str | None:
    fn = member.fget if isinstance(member, property) else member
    if fn is None:
        return None
    annotation = inspect.signature(fn).return_annotation
    if annotation is inspect.Signature.empty:
        return None
    if isinstance(annotation, str):
        base = annotation.split("|")[0].strip()
        return base or None
    return getattr(annotation, "__name__", None)


def vla_hidden(robot_cls: type, primitives: str = "full") -> tuple[frozenset[str], frozenset[str]]:
    """What the ``no-vla`` or ``no-sam`` primitive set hides: ``(member names, result type names)``.

    The members are ``robot_cls.VLA_PRIMITIVES`` (plus ``SAM_PRIMITIVES`` under
    ``no-sam``); the result types are those returned by a hidden method and
    by no remaining public member. ``full`` is intersected with host capabilities.
    """

    primitives = effective_primitives(robot_cls, primitives)
    if primitives == "full":
        return frozenset(), frozenset()
    names = frozenset(getattr(robot_cls, "VLA_PRIMITIVES", ()))
    if primitives == "no-sam":
        names = names | frozenset(getattr(robot_cls, "SAM_PRIMITIVES", ()))
    members = _public_members(robot_cls)
    returned_by_vla = {_return_type_name(members[n]) for n in names if n in members}
    returned_by_rest = {_return_type_name(m) for n, m in members.items() if n not in names}
    return names, frozenset(t for t in returned_by_vla - returned_by_rest if t)


def _apply_edits(text: str, edits: tuple[tuple[str, str], ...], what: str) -> str:
    for old, new in edits:
        found = text.count(old)
        if found != 1:
            raise RuntimeError(f"{what} drifted: {old[:60]!r} found {found} times, expected once")
        text = text.replace(old, new)
    return text


API_PROFILES: tuple[str, ...] = ("slim", "intent", "full")


def effective_api_profile(
    api_profile: str | None = None, *, intent_only: bool | None = None
) -> str:
    """Resolve ``api_profile`` (``'slim'``, ``'intent'``, or ``'full'``) with env fallback."""
    if api_profile is not None:
        if api_profile not in API_PROFILES:
            raise ValueError(f"api_profile must be one of {API_PROFILES}, got {api_profile!r}")
        return api_profile
    if intent_only is False:
        return "full"
    if intent_only is True:
        return "intent"
    env_val = (os.environ.get("CODEASPOLICY_API_PROFILE") or "").strip()
    if env_val:
        if env_val not in API_PROFILES:
            raise ValueError(f"api_profile must be one of {API_PROFILES}, got {env_val!r}")
        return env_val
    return "intent"


def api_reference(
    robot_cls: type = LiberoRobot,
    *,
    var: str = "robo",
    primitives: str = "full",
    intent_only: bool | None = None,
    delta_vla: bool | None = None,
    api_profile: str | None = None,
) -> str:
    """Render the policy-facing API of ``robot_cls`` from its live definition.

    ``primitives="no-vla"`` leaves out the robot's ``VLA_PRIMITIVES``, the
    result types only they return, and (through ``VLA_REFERENCE_EDITS``) the
    sentences of the other docstrings that describe the VLA.
    ``api_profile="slim"`` exposes the ~13-member orthogonal Slim API;
    ``"intent"`` exposes the Coarse + Delta interface; ``"full"`` (or
    ``intent_only=False``) renders the full library reference.
    """

    primitives = effective_primitives(robot_cls, primitives)
    vla_members, vla_types = vla_hidden(robot_cls, primitives)
    sections: list[str] = []
    profile = effective_api_profile(api_profile, intent_only=intent_only)
    slim_methods = getattr(robot_cls, "SLIM_VISIBLE_METHODS", None)
    slim_only = profile == "slim" and bool(slim_methods)
    intent_mode = profile == "intent" and getattr(robot_cls, "INTENT_API", False)
    all_members = _public_members(robot_cls)
    if slim_only:
        all_hidden = (set(all_members) - set(slim_methods)) | set(vla_members)
    elif intent_mode:
        legacy_members = (
            set(getattr(robot_cls, "LEGACY_MOTION_METHODS", ()))
            | {"try_grasp"}
            | set(getattr(robot_cls, "INTENT_HIDDEN_METHODS", ()))
        )
        show_delta_vla = delta_vla if delta_vla is not None else delta_vla_configured()
        if not show_delta_vla:
            legacy_members |= set(getattr(robot_cls, "DELTA_VLA_PRIMITIVES", ()))
        all_hidden = set(vla_members) | legacy_members
    else:
        legacy_members = (
            set(getattr(robot_cls, "DELTA_VLA_PRIMITIVES", ()))
            if delta_vla is False
            else set()
        )
        all_hidden = set(vla_members) | legacy_members
    returned_by_hidden = {
        _return_type_name(all_members[n]) for n in all_hidden if n in all_members
    }
    returned_by_visible = {
        _return_type_name(m) for n, m in all_members.items() if n not in all_hidden
    }
    hidden_types = set(vla_types) | {t for t in returned_by_hidden - returned_by_visible if t}
    if slim_only:
        if "State" not in hidden_types:
            hidden_types.discard("ArmState")
        if "CavityMatch" not in hidden_types:
            hidden_types.discard("CavityFit")
    elif intent_mode:
        hidden_types.add("Move")
    doc_overrides: dict[str, str] = (
        dict(getattr(robot_cls, "SLIM_DOC_OVERRIDES", {}))
        if slim_only
        else dict(getattr(robot_cls, "INTENT_DOC_OVERRIDES", {}))
        if intent_mode
        else {}
    )
    class_doc = inspect.getdoc(robot_cls) or ""
    sections.append(f"class {robot_cls.__name__}\n{textwrap.indent(class_doc, '    ')}")
    # Base-class configuration, ``RESULT_TYPES`` (rendered as the result-type
    # section below) and ``ClassVar``-annotated configuration are not
    # constants the policy needs.
    hidden = set(vars(RobotBase)) | {"RESULT_TYPES"} | set(vla_members)
    # A robot class may build on another robot's (the same robot on another host): what it
    # inherits from that one is as much its API as what it defines itself.
    lineage = [cls for cls in reversed(robot_cls.__mro__) if not issubclass(RobotBase, cls)]
    defined: dict[str, Any] = {}
    for cls in lineage:
        hidden |= {
            name
            for name, annotation in inspect.get_annotations(cls).items()
            if str(annotation).replace("typing.", "").startswith("ClassVar")
        }
        defined.update(vars(cls))
    constants = (
        []
        if slim_only
        else [
            f"{var}.{name} = {value!r}"
            for name, value in defined.items()
            if name.isupper() and not name.startswith("_") and name not in hidden
        ]
    )
    if constants:
        sections.append("Constants:\n" + "\n".join(f"    {c}" for c in constants))
    members: list[str] = []
    slim_hidden_params: dict[str, Any] = (
        dict(getattr(robot_cls, "SLIM_HIDDEN_PARAMS", {})) if slim_only else {}
    )
    for name, member in all_members.items():
        if name in all_hidden:
            continue
        if isinstance(member, property):
            members.append(_render_property(var, name, member))
        else:
            members.append(
                _render_callable(var, name, member, doc_override=doc_overrides.get(name),
                                 hidden_params=frozenset(slim_hidden_params.get(name, ())))
            )
    sections.append("Methods and attributes of `robo`:\n\n" + "\n\n".join(members))
    result_types = tuple(getattr(robot_cls, "RESULT_TYPES", ()) or RESULT_TYPES)
    results = [
        _render_result_type(cls, slim=slim_only)
        for cls in result_types
        if is_dataclass(cls) and cls.__name__ not in hidden_types
    ]
    sections.append(
        "Result types (frozen dataclasses; access fields as attributes):\n\n" + "\n\n".join(results)
    )
    if getattr(robot_cls, "COORDINATION_API", False) and not slim_only:
        from .coordination import RESULT_TYPES as MOTION_TYPES
        from .coordination import Pose

        visible_coord_types = (
            {"Pose"} if (intent_mode and "observe" in all_hidden) else {"Pose", "Observation"}
        )
        sections.append("Coordination types:\n\n" + "\n\n".join(
            _render_result_type(cls) for cls in MOTION_TYPES
            if not intent_mode or cls.__name__ in visible_coord_types
        ))
        sections.append(
            "\n\n".join(
                (
                    _render_callable("pose", "shifted", Pose.shifted),
                    _render_callable("pose", "axes", Pose.axes),
                    _render_callable("pose", "rotated", Pose.rotated),
                )
            )
        )
        sections.append(
            "Coarse + Delta bimanual protocol: use `execute_motion` (one/both arms, verified via "
            "`ik`/`ik_both`) for C2 transport and `delta_grasp`, `align_feature`, `nudge` (`arm='both'` "
            "supported) directly (no `once()` wrapper) for <= 4 cm contact. Call `show('all')` on "
            "decision turns, never abandon useful work from cost forecasts, never infer held-object "
            "3D pose from table-height geometry (`image_consistent` is 2D; `unknown` != empty), and "
            "do not catch `CoordinationPause`, `SupervisionPause`, or `ActionContractPause`."
        )
    # A robot without ``done`` never ends an episode as "terminated".
    absent = frozenset(getattr(robot_cls, "ABSENT_MEMBERS", ()))
    reasons = "truncated | timeout | cancelled"
    if "done" not in absent:
        reasons = "terminated | " + reasons
    slim_exc_lines = ""
    if slim_only:
        slim_exc_lines = (
            "    NotExecuted(ToolError): target pose/path unreachable (0 steps; message suggests reachable alternatives).\n"
            "    Blocked(ToolError): non-contact `goto` stalled/stopped short, or `gripper` wedged on open.\n"
            "    Dropped(ToolError): held object slipped during `goto` transport (trajectory stopped immediately).\n"
        )
    sections.append(
        "Exceptions:\n"
        + slim_exc_lines
        + "    ToolError(RuntimeError): a call was rejected or a service failed; "
        "catch it if you have a fallback.\n"
        "    ValueError: an argument was invalid - nothing was executed.\n"
        "    EpisodeFinished(BaseException): the episode is over "
        f"(reason: {reasons}); return."
    )
    text = "\n\n".join(sections)
    class_section = sections[0]
    if slim_only:
        text = text.replace(
            class_section,
            f"class {robot_cls.__name__}\n"
            "    Two-arm ARX-X5 table station (m, deg). World: `left` at `-x`, `right` at `+x`, "
            "`+y` away, `+z` up; table `z = 0.765`. Three 640x480 colour cameras (`cam_head`, "
            "`cam_left_wrist`, `cam_right_wrist`); pixels are `(row, col)`. Drive finger-pad "
            "centre `tcp_pos` via `goto`, actuate jaws via `gripper`, inspect immediately via "
            "`look`, and map pixels to 3D via `to_world`.",
            1,
        )
        return text
    if primitives in ("no-vla", "no-sam"):
        edits = tuple(getattr(robot_cls, "VLA_REFERENCE_EDITS", ()))
        text = _apply_edits(text, edits, f"{robot_cls.__name__} docstrings")
        for old, new in edits:
            class_section = class_section.replace(old, new)
    if primitives == "no-sam":
        sam_edits = tuple(getattr(robot_cls, "SAM_REFERENCE_EDITS", ()))
        text = _apply_edits(text, sam_edits, f"{robot_cls.__name__} no-sam docstrings")
        for old, new in sam_edits:
            class_section = class_section.replace(old, new)
    if intent_mode:
        text = text.replace(class_section, f"class {robot_cls.__name__}\n"
                            "    Two-arm robot. Declare coarse motion through execute_motion "
                            "and close-range contact through delta_grasp / align_feature / nudge; "
                            "the executor owns spacing, timing, corrections and continuation. "
                            "Positions are world TCP metres; angles follow robot conventions "
                            "below. Low-level motion methods are disabled in this session.", 1)
    return text


def knowledge_stem(name: str, primitives: str = "full") -> str:
    """Knowledge file stem: ``<name>`` for full, ``<name>-nosam`` when packaged, else ``<name>-novla``."""

    if primitives not in PRIMITIVE_SETS:
        raise ValueError(f"primitives must be one of {PRIMITIVE_SETS}, got {primitives!r}")
    if name == "robodojo_xpl":
        name = "robodojo"
    if primitives == "full":
        return name
    if primitives == "no-sam":
        package = resources.files(__package__ or "codeaspolicy")
        if package.joinpath(f"knowledge/{name}-nosam.md").is_file():
            return f"{name}-nosam"
    return f"{name}-novla"


KNOWLEDGE_VARIANTS: tuple[str, ...] = ("fat", "compact")


def knowledge_text(name: str = "libero", primitives: str = "full", *,
                   intent_only: bool | None = None,
                   variant: str | None = None,
                   api_profile: str | None = None) -> str:
    """Return the packaged operating-knowledge markdown for a backend.

    ``primitives="no-vla"`` reads ``knowledge/<name>-novla.md``: the same
    document with the sections and sentences about the VLA removed.
    RoboDojo defaults to the shared operation protocol; ``intent_only=False``
    explicitly includes legacy controller guidance. ``variant`` selects
    ``"fat"`` (default, full manipulation strategy) or ``"compact"`` (lean
    44k-budget edition), falling back to ``$CODEASPOLICY_KNOWLEDGE_VARIANT``.
    """

    eff_variant = (
        variant
        if variant is not None
        else (os.environ.get("CODEASPOLICY_KNOWLEDGE_VARIANT") or "").strip() or "fat"
    )
    if eff_variant not in KNOWLEDGE_VARIANTS:
        raise ValueError(
            f"knowledge variant must be one of {KNOWLEDGE_VARIANTS}, got {eff_variant!r}"
        )
    profile = effective_api_profile(api_profile, intent_only=intent_only)
    is_xpl = name == "robodojo_xpl"
    if is_xpl:
        name = "robodojo"
    stem = knowledge_stem(name, primitives)
    package = resources.files(__package__ or "codeaspolicy")
    text = package.joinpath(f"knowledge/{stem}.md").read_text(encoding="utf-8")
    if is_xpl:
        xpl_progress = (
            "- Intermediate actions return no partial-score flag, whereas 100% task completion "
            "ends the episode immediately (`EpisodeFinished` on every native step check, "
            "including arm reset when required). If code is still running after arrangement + "
            '`robo.home("both", open_gripper=True)`, something is unmet: inspect fresh views '
            + ("(`crop_grid`, wrist/head) " if stem.endswith("-nosam") and profile != "slim" else "")
            + "and fix it while budget remains rather than stopping early."
        )
        for old_line in (
            "- Nothing reports task success mid-run: judge from fresh views and robot state.",
            "- Nothing reports task success while `run` executes: judge progress from fresh images and robot state.",
            "- Nothing reports task success while `run` executes: judge progress from fresh images (`crop_grid`, wrist/head views) and robot state.",
        ):
            text = text.replace(old_line, xpl_progress)
    if profile == "slim" and name in {"robodojo", "robodojo_xpl_rgb"}:
        sections = {part.split("\n", 1)[0]: "## " + part for part in text.split("\n## ")[1:]}
        slim_body = package.joinpath("knowledge/robodojo-slim.md").read_text(encoding="utf-8")
        tail_sections = []
        for key in ("Judging progress", "Safety and recovery"):
            if key in sections:
                sec = sections[key].rstrip()
                if key == "Judging progress":
                    # The arm contract's scoring section already states how completion ends
                    # the episode; keep only the observation-side guidance here.
                    sec = "\n".join(
                        line for line in sec.splitlines()
                        if not line.startswith("- Intermediate actions return no partial-score flag")
                    )
                if primitives == "no-sam":
                    sec = (
                        sec.replace("(`locate` / views)", "(fresh views)")
                        .replace("via `observe_hold` / `triangulate` ", "")
                        .replace("(`crop_grid`, wrist/head)", "(wrist/head `look` crops)")
                    )
                tail_sections.append(sec)
        return "\n\n".join([slim_body.rstrip()] + tail_sections) + "\n"
    if profile == "intent" and name in {"robodojo", "robodojo_xpl_rgb"}:
        # Share sensing/acceptance facts with the adapter-specific knowledge;
        # legacy controller tuning instructions do not enter the policy prompt.
        sections = {part.split("\n", 1)[0]: "## " + part for part in text.split("\n## ")[1:]}
        intent_file = (
            "knowledge/robodojo-intent-fat.md"
            if eff_variant == "fat" and package.joinpath("knowledge/robodojo-intent-fat.md").is_file()
            else "knowledge/robodojo-intent.md"
        )
        motion = package.joinpath(intent_file).read_text(encoding="utf-8")
        return "\n\n".join([motion.rstrip()] + [sections[key].rstrip() for key in (
            "The VLA", "Perception",
            "Judging progress", "Safety and recovery",
        ) if key in sections]) + "\n"
    return text


@dataclass
class TaskCard:
    """What the policy author is told about one evaluation cell.

    The host assembles benchmark instructions, public observations and optional
    executor capabilities. Sources can identify native data, derived values and
    configuration fallbacks. The planner does not author the card; no privileged
    object poses or evaluator verdicts are included.
    """

    suite: str
    task: int | str
    seed: int
    task_language: str
    object_names: list[str]
    #: Initial gripper pose of a single-arm robot (LIBERO).  Robots with
    #: several arms leave these ``None`` and describe each arm in ``facts``.
    eef_pos: list[float] | None = None
    eef_quat: list[float] | None = None
    gripper_opening: float | None = None
    images: dict[str, str] = field(default_factory=dict)
    max_env_steps: int = 10000
    #: ``False``: the program runs on exactly this cell (per-cell single shot).
    #: ``True``: the program will be run on other seeds of the same task, so
    #: the images are only an example layout (transfer mode).
    transfer: bool = False
    #: Which robot the card describes (one of :data:`codeaspolicy.robots.ROBOTS`).
    robot: str = "libero"
    #: Robot-specific initial facts rendered as extra bullets (non-LIBERO
    #: robots put their identifiers and initial pose here).
    facts: dict[str, Any] = field(default_factory=dict)
    #: Origin of host-assembled fields; optional for older cards and other robots.
    sources: dict[str, str] = field(default_factory=dict)
    #: Unrounded public robot measurements used to derive the displayed initial facts.
    initial_state: dict[str, Any] = field(default_factory=dict)
    #: Source identifiers, clock domains and artifact digests retained in card.json.
    provenance: dict[str, Any] = field(default_factory=dict)
    #: Supplemental public requirements and their coverage/source, never hidden scoring rules.
    #: The original task_language remains authoritative; an empty list means unspecified.
    acceptance: dict[str, Any] = field(default_factory=dict)
    #: Official benchmark task description and scoring criteria (e.g. RoboDojo
    #: ``obs["extra_info"]["detailed_instruction"]``), copied verbatim when supplied.
    detailed_instruction: str | None = None

    def __post_init__(self):
        self.acceptance = normalize_acceptance(self.acceptance)

    def with_acceptance(
        self, source: str | Path | dict[str, Any] | None
    ) -> TaskCard:
        """Return a copy with validated public acceptance requirements and provenance."""
        contract, artifact = load_acceptance(source, suite=self.suite, task=self.task)
        sources = dict(self.sources)
        if contract["requirements"] or contract["coverage_source"]:
            label = contract["coverage_source"] or "supplied"
            sources["task acceptance"] = (
                f"public acceptance specification ({label}); coverage={contract['coverage']}"
            )
        elif "task acceptance" in sources:
            sources["task acceptance"] = (
                "none supplied; only recorded step-0 instruction is available (coverage=unknown)"
            )
        provenance = dict(self.provenance)
        if provenance or artifact is not None:
            provenance["acceptance_sha256"] = acceptance_sha256(contract)
            provenance["acceptance_artifact"] = artifact
        return replace(self, acceptance=contract, sources=sources, provenance=provenance)

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, path: str | Path) -> TaskCard:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def _render_detailed_instruction(self) -> list[str]:
        if not isinstance(self.detailed_instruction, str) or not self.detailed_instruction.strip():
            return []
        body = "\n".join(
            f"  {line}" if line else ""
            for line in self.detailed_instruction.rstrip("\n").splitlines()
        )
        return ["- official task description and scoring (verbatim from benchmark):\n" + body]

    def render(self, *, compact: bool = False, slim: bool = False) -> str:
        """Render full audit detail, or a concise startup view without changing stored data.

        ``slim=True`` (the Slim API profile) also omits executor capability summaries,
        observation identities and acceptance boilerplate that name methods the policy
        cannot call; supplied acceptance requirements are kept.
        """
        if self.robot != "libero" or self.eef_pos is None or self.gripper_opening is None:
            return self._render_generic(compact=compact and self.robot.startswith("robodojo"),
                                        slim=slim)
        eef = ", ".join(f"{v:.3f}" for v in self.eef_pos)
        lines = [
            "# Task card",
            f"- suite: {self.suite}",
            f"- task: {self.task}",
            f"- seed: {self.seed}",
            f"- task instruction (authoritative): {self.task_language!r}",
            *self._render_detailed_instruction(),
            f"- movable objects in the scene: {', '.join(self.object_names)}",
            f"- initial gripper position [x, y, z]: [{eef}] m, opening "
            f"{self.gripper_opening:.3f} (open, pointing down)",
            f"- simulator step budget: {self.max_env_steps}",
        ]
        if self.images:
            names = ", ".join(f"{k} ({Path(v).name})" for k, v in self.images.items())
            if self.transfer:
                lines.append(
                    f"- attached images: {names}. They show ONE example layout "
                    f"(seed {self.seed}) of this task.  Your program will be run "
                    "on OTHER seeds of the same task, where the objects and the "
                    "container are placed differently, so the images only tell "
                    "you what the objects look like and what the task means.  "
                    "Do not hard-code pixel coordinates or world positions read "
                    "off these images; localise everything at runtime with "
                    "`robo.segment`, `robo.back_project`, `robo.region_center` "
                    "and `robo.world_map`."
                )
            else:
                lines.append(
                    f"- attached images: {names}. They are step 0 of your run, "
                    "exactly what `robo.image('agentview')` / "
                    "`robo.image('wrist')` return before any motion; a pixel "
                    "(row, col) you read off the 1024x1024 agentview image can be "
                    "turned into world coordinates at runtime with "
                    "`robo.back_project(row, col, step=0)`."
                )
        lines.extend(render_acceptance(self.acceptance))
        return "\n".join(lines)

    def _render_generic(self, *, compact: bool = False, slim: bool = False) -> str:
        """Card of a non-LIBERO robot: identifiers, instruction, facts, images."""

        lines = [
            "# Task card",
            f"- robot: {self.robot}",
            f"- task: {self.task}",
        ]
        if self.suite:
            lines.append(f"- variant: {self.suite}")
        lines += [
            f"- seed: {self.seed}",
            f"- task instruction (authoritative): {self.task_language!r}",
            *self._render_detailed_instruction(),
        ]
        if self.object_names:
            lines.append(f"- objects named by the benchmark: {', '.join(self.object_names)}")
        else:
            lines.append(
                "- scene objects: not pre-listed by the benchmark; inspect step-0 images "
                "to account for all task-relevant object groups, supply stacks and target areas"
            )
        if not compact:
            for key, value in self.sources.items():
                lines.append(f"- source of {key}: {value}")
        for key, value in self.facts.items():
            if compact and key == "motion capabilities at episode start":
                if not slim:
                    lines.extend(self._motion_summary(value))
                continue
            if isinstance(value, dict):
                lines.append(f"- {key}:\n\n```json\n"
                             + json.dumps(value, indent=2, ensure_ascii=False) + "\n```\n")
            else:
                lines.append(f"- {key}: {value}")
        if "native action budget" not in self.facts:
            lines.append(f"- simulator step budget: {self.max_env_steps}")
        if compact and not slim:
            lines.extend(self._startup_summary())
        elif compact and not self.task_language:
            lines.append("- task instruction unavailable; do not infer it from the task identifier")
        elif not compact and self.provenance:
            lines.append("\nTask-card provenance:\n\n```json\n"
                         + json.dumps(self.provenance, indent=2, ensure_ascii=False) + "\n```\n")
        if self.images:
            names = ", ".join(f"{k} ({Path(v).name})" for k, v in self.images.items())
            cameras = ", ".join(f"`robo.image({k!r})`" for k in self.images)
            if self.transfer:
                lines.append(
                    f"- attached images: {names}. They show ONE example layout "
                    f"(seed {self.seed}) of this task; your program will run on "
                    "other seeds where objects are placed differently, so do "
                    "not hard-code pixels or world positions read off them."
                )
            elif compact:
                lines.append(f"- initial images: {names}; copied from recorded step 0.")
            else:
                lines.append(
                    f"- attached images: {names}. They are step 0 of your run, "
                    f"exactly what {cameras} return before any motion."
                )
        lines.extend(render_acceptance(self.acceptance, slim=slim))
        return "\n".join(lines)

    @staticmethod
    def _motion_summary(caps: dict) -> list[str]:
        def flag(name):
            value = caps.get(name)
            return "yes" if value is True else "no" if value is False else "unknown"

        lines = [f"- timed joint commands: {flag('speed_control')}; "
                 f"continuous via trajectory: {flag('continuous_trajectory')}"]
        if caps.get("motion_intents"):
            lines.extend([
                "- execute_motion(id, ...): supply goals, interaction, allowed directions, "
                "holding requirements, completion conditions, constraints= and step allocation",
                "- following=[...] chains multi-leg waypoint segments; preview=True estimates "
                "or validates envelopes without moving",
                "- executor chooses spacing/speed in simulation time and bounded arrival "
                "corrections; resume_motion(id) continues known remaining work",
                "- a completed intent never dispatches again; direction/grasp/path changes "
                "require a new intent; semantic completion still needs observation",
                "- low-level motion profiles remain available for explicit control requirements",
            ])
        elif caps.get("speed_control") is True:
            defaults = caps.get("trajectory_defaults") or {}
            values = ", ".join(f"{name}={defaults.get(name, 'unknown')} {unit}"
                               for name, unit in (("velocity", "rad/s"),
                                                  ("acceleration", "rad/s²"), ("jerk", "rad/s³")))
            lines.append(f"- default joint-command limits: {values}; "
                         "simulation time, no measured-speed guarantee")
            if caps.get("motion_phases"):
                lines.append("- motion phases: transit / approach / carry / precision; "
                             "choose explicitly from task intent and observed clearance")
            if caps.get("motion_preview"):
                lines.append("- move_to/move_both(preview=True): read-only step/time estimate; "
                             "execution replans from current state")
            if caps.get("motion_window"):
                lines.append("- motion_window(far, near, distance_m=0.02, at='end'/'start'): "
                             "slow only a nominal endpoint region in one continuous move")
        lines.append("- force capabilities: " + "; ".join(
            f"{name}={flag(name)}" for name in
            ("force_control", "force_feedback", "gripper_force_control", "impedance_control")))
        checks = ", ".join(caps.get("collision_checks", [])) or "unknown"
        lines.append(f"- collision checks: {checks}; "
                     f"inter-arm clearance={flag('inter_arm_clearance')}; "
                     f"object collision={flag('object_collision')}")
        return lines

    def _startup_summary(self) -> list[str]:
        source = self.provenance.get("initial_observation") or {}
        identity = source.get("observation_id") or "unavailable"
        native = source.get("native_steps")
        alignment = "reported aligned" if source.get("aligned") is True else "unverified"
        images = self.provenance.get("images") or {}
        if any(item.get("aligned") is not True for item in images.values()):
            alignment = "unverified"
        if any(item.get("image_source_id") and any(
                   state_id and state_id != item["image_source_id"]
                   for state_id in (source.get("source_id"), item.get("image_state_source_id")))
               for item in images.values()):
            alignment = "mismatched"
        lines = [f"- initial observation: {identity}; recorded step 0; native actions "
                 f"{native if native is not None else 'unknown'}; "
                 f"image/state alignment {alignment}"]
        budget = self.provenance.get("budget_at_card_creation") or {}
        if budget.get("remaining") is not None:
            lines.append(f"- native actions remaining at card creation: {budget['remaining']}")
        if "fallback" in self.sources.get("native action budget", ""):
            lines.append("- budget source: configured fallback; native limit unavailable")
        if not self.task_language:
            lines.append("- task instruction unavailable; do not infer it from the task identifier")
        lines.append("- startup snapshot only; use robo.state() and robo.motion_capabilities() "
                     "for current data. Full source records are saved in card.json.")
        return lines


@dataclass(frozen=True)
class PromptBundle:
    """System text, task text and image attachments for one generation."""

    system: str
    user: str
    images: tuple[str, ...] = ()

    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]

    def text(self) -> str:
        return self.system + "\n\n" + self.user


CONTRACT = """\
# What you are asked to do

You control {robot_blurb} by WRITING A
PROGRAM, not by chatting with the robot.  Reply with one complete Python file
that defines

    def run(robo):

The host imports the file, constructs `robo` (a `{cls}` bound to the
live simulator{services}) and calls
`run(robo)` exactly once.  No language model runs while the program executes:
every decision has to be made in code, from the return values and images
documented below.

# How the episode is scored

{scoring_head}
- The return value of `run` is ignored.
{scoring_limits}
{scoring_tail}

# Output format

Reply with the complete source of `policy.py` in a single ```python fenced
block and nothing else.  The program may import `math`, `time` and `numpy`
(as `np`); `monitor` (`check_distance`, `check_tilt`, `check_in_bounds`,
`check_above`, `check_hold`, `check_fact`, `proactive_constraints`,
`paint_elements`) and `plan(..., contract=...)` are available.  Do not import
anything else, read files or start threads.  Keep it self-contained: helper
functions live in the same file.  Print short progress lines with `print(...)`;
stdout is saved with the episode.
"""


#: The scoring bullets of :data:`CONTRACT` (first, limits, last): ``True`` for
#: a robot whose benchmark reports success while ``run`` executes, ``False``
#: for one judged from the scene the program leaves behind
#: (``RobotAdapter.live_success``), where a limit is not itself a failure.
SCORING_NOTES = {
    True: (
        "- Success = the benchmark's own task predicate fires (`terminated`) at any\n"
        "  moment while `run` executes.  The simulator checks it, not you.",
        "- The episode counts as a failure when `run` raises an uncaught exception,\n"
        "  when the host's wall-clock budget of {budget_s} s runs out, or when the\n"
        "  simulator step budget ({max_env_steps} steps) is exhausted.",
        "- Once the task terminates, every further motion call raises\n"
        "  `EpisodeFinished` (a BaseException): just return.",
    ),
    False: (
        "- Success is judged by the benchmark from the scene `run` leaves behind.\n"
        "  Nothing reports it while `run` executes: no result carries a task-success\n"
        "  flag, so the program must decide from its own observations when the\n"
        "  instruction is satisfied, and return.",
        "- `run` is stopped by an uncaught exception, by the host's wall-clock budget\n"
        "  of {budget_s} s or by the simulator step budget ({max_env_steps} steps); the\n"
        "  scene is judged as it is then.",
        "- Once the simulator step budget is exhausted, every further motion call\n"
        "  raises `EpisodeFinished` (a BaseException): just return.",
    ),
    "auto_final": (
        "- No method returns a `done` flag while `run` executes, EXCEPT full completion:\n"
        "  the evaluation client checks completion on every native action and ends the\n"
        "  episode automatically (`EpisodeFinished`) the instant 100% of task conditions\n"
        "  (including arm reset when required) hold.  If `run` continues after\n"
        '  `robo.home("both", open_gripper=True)`, at least one condition is unmet:\n'
        "  re-check fresh views and fix it while budget remains.",
        "- `run` is also stopped by an uncaught exception, by the host's wall-clock\n"
        "  budget of {budget_s} s or by the simulator step budget ({max_env_steps} steps);\n"
        "  partial credit is judged from the scene as it stands then.",
        "- Once full completion or the simulator step budget ends the episode, every\n"
        "  further motion call raises `EpisodeFinished` (a BaseException): just return.",
    ),
}


def render_prompt(
    card: TaskCard | None = None,
    *,
    budget_s: int = 1200,
    knowledge: str | None = None,
    robot_cls: type | None = None,
    primitives: str = "full",
    delta_vla: bool | None = None,
    knowledge_variant: str | None = None,
    api_profile: str | None = None,
) -> PromptBundle:
    """Assemble the generation prompt for one cell (or a cell-less preview).

    The robot comes from ``card.robot`` (``libero`` when there is no card):
    its class supplies the API reference, its knowledge file the operating
    knowledge and its adapter the wording of the contract.  ``primitives``
    is the primitive set (:data:`codeaspolicy._robot.PRIMITIVE_SETS`).
    """

    from .robots import get_adapter

    adapter = get_adapter(card.robot if card is not None else "libero")
    primitives = effective_primitives(robot_cls or adapter.robot_cls, primitives)
    max_env_steps = card.max_env_steps if card is not None else 10000
    services = (
        adapter.services_for(primitives)
        if hasattr(adapter, "services_for")
        else (adapter.services if primitives == "full" else adapter.services_novla)
    )
    scoring_key = (
        "auto_final"
        if getattr(adapter, "scoring_mode", None) == "auto_final"
        else bool(adapter.live_success)
    )
    scoring_head, scoring_limits, scoring_tail = SCORING_NOTES[scoring_key]
    contract = CONTRACT.format(
        budget_s=budget_s,
        max_env_steps=max_env_steps,
        robot_blurb=adapter.blurb,
        cls=(robot_cls or adapter.robot_cls).__name__,
        services=f", {services}" if services else "",
        scoring_head=scoring_head,
        scoring_limits=scoring_limits.format(budget_s=budget_s, max_env_steps=max_env_steps),
        scoring_tail=scoring_tail,
    )
    reference = api_reference(
        robot_cls or adapter.robot_cls,
        primitives=primitives,
        delta_vla=delta_vla,
        api_profile=api_profile,
    )
    know = (
        knowledge
        if knowledge is not None
        else knowledge_text(
            adapter.knowledge,
            primitives=primitives,
            variant=knowledge_variant,
            api_profile=api_profile,
        )
    )
    system = "\n\n".join(
        [
            contract.rstrip(),
            "# API reference (generated from the library the host injects)\n\n" + reference,
            know.strip(),
        ]
    )
    if card is None:
        user = "# Task card\n(no cell selected; render with a TaskCard for a real run)"
        images: tuple[str, ...] = ()
    else:
        user = card.render(compact=True, slim=effective_api_profile(api_profile) == "slim")
        images = tuple(card.images.values())
    return PromptBundle(system=system, user=user, images=images)


__all__ = [
    "API_PROFILES",
    "CONTRACT",
    "KNOWLEDGE_VARIANTS",
    "PromptBundle",
    "TaskCard",
    "api_reference",
    "effective_api_profile",
    "knowledge_stem",
    "knowledge_text",
    "render_prompt",
    "vla_hidden",
]
