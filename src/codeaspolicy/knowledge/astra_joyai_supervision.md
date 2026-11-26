# Astra–JoyAI continuous visual supervision & Code-as-Monitor skill

- **Closed-loop Python code correction (`JoyAI` + `Code-as-Monitor`)**:
  - `JoyAI-VL-Interaction` continuously observes the synchronized 3-camera stream (`cam_head`, `cam_left_wrist`, `cam_right_wrist`) plus live controller/gripper telemetry across every primitive endpoint (including partial/stalled motions), while `monitor.*` (`Code-as-Monitor`) checks programmatic geometric/hold invariants.
  - Whenever JoyAI detects a physical anomaly (`joyai_alert`: empty/missed grasp, object slipped during lift/carry, collision/snag on a container wall, or placed object perched on a rim/divider) or an invariant fails (`constraint_violation`), execution **immediately pauses mid-cell (`execution_paused=True`)** before downstream motions run, returning `last_action`, fresh 3-view images, and `supervision.reports[-1]`.
- **Phase-persistent `watch(...)` & programmatic invariants**:
  - Declare `watch(phase, alerts=[...], done_when=None, invariants=None)` at the start of each manipulation phase (e.g. `watch("grasp and seat shaft in lower recess", alerts=["gripper closed empty or shaft slipped", "tool snags tray wall or overhangs rim/divider"])`).
  - Your declared `watch(...)` **persists automatically across subsequent cells and `operation_resume` steps** until you call `watch(new_phase, ...)`. You can combine visual alerts with `Code-as-Monitor` invariants (`invariants=[lambda r: monitor.check_inside_xy(...)]` or `monitor.check_constraints(...)`).
- **Uninterrupted normal execution**:
  - Smooth approach, solid grasp, and clean transport return `</silence>` (`event="clear"`), letting multi-step Python cells run uninterrupted.
- **How to rewrite corrective Python code after a pause**:
  1. Inspect `last_action`, `robo.state()`, `supervision.reports[-1]["joyai_decision"]` (or `last_violation`), and the attached 3-camera images. Earlier statements in the paused cell already ran—**never replay completed motions**.
  2. Fix the root cause in your next Python cell:
     - **Missed/empty grasp or tilted stall**: re-localize on a fresh snapshot (`robo.snapshot()`), use `axis="tcp"` on tilted (`pitch < 75°`) `delta_grasp`, widen `opening >= 0.8` if isolated, and lift `0.07–0.09 m` clear of walls.
     - **Slipped/dropped object or wall snag**: back off `3–5 cm` vertically (`+z`), park the non-working arm at `home_pose` so only one arm enters a central receptacle at a time, re-localize via two-view `triangulate`, and re-grasp securely across parallel flat faces.
     - **Rim/divider overhang**: use `robo.nudge(..., allow_table_contact=True)` or re-pick to seat the entire object flat inside its matching cavity AABB.
- **Final completion discipline & image currency**:
  - Ignore stale historical images (including initial `step=0` task-card images after context compaction); always judge from the latest `cam_head` + wrist views. Before `robo.home("both", open_gripper=True)` and `finish(status="success", ...)`, verify every target object lies completely flat inside its matching bounds with zero rim/divider overhang and reserve `>= 25–30` steps for `home("both")`.
