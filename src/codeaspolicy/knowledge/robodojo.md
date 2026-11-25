# Operating knowledge for RoboDojo: how the tools behave (no task recipes)

## Robot conventions and gripper geometry
- Two 6-DoF ARX-X5 arms (`"left"` at negative `x`, `"right"` at positive `x`) stand at `x = ±0.30, y = -0.45`; `y` points away, `z` up; table top is `z = 0.765` m. `robo.task` is authoritative.
- Targets drive `tcp_pos` (finger-pad centre, `0.145 m` beyond `eef_pos` along `+x_tcp`). Fingertips extend `+1.3 cm` past TCP; closed pads are `~2.4 cm` wide (`±1.2 cm`), the fixed jaw-rail crossbar `5–7 cm` behind TCP spans `±5 cm` even at `opening=0.0`, and the wrist-camera housing protrudes along `+z_link6`.
- Gripper commands are signed (`CLOSE=1`, `OPEN=-1`, `KEEP=0`; `move_both` uses `"close"/"open"/"keep"`), acting from the first native step. Measured `opening` is `1.0` open / `0.0` closed (`width ≈ 0.002 + 0.109 * opening` m; `GRIP_ZERO_M ≈ 2.3 mm`). Never infer thin-part (`< 3.5 mm`) holding from `opening` alone; verify a short lift visually.
- Angles are degrees (`pitch` 0 level / 90 down, `yaw` 0 away / +90 left, `roll` about `+x_tcp`; at `pitch=90`, `yaw` sets the closing line and `roll=0`). Build poses with `robo.pose_from_axes(xyz, point_dir, close_dir, roll_deg=...)` and preflight chained poses with `robo.ik(..., jaw_symmetry=True, twist_rad=..., check_other_arm=True)`.

## Motion, timed splines, and Coarse + Delta controls
- `execute_motion(intent_id, ...)` handles coarse C2 transport to `2.5–4 cm` pre-action hover poses; `delta_grasp`, `align_feature`, and `nudge` handle close-range (`<= 4 cm`) pickup, handoff, alignment, seating, and pressing.
- For low-level calls when `speed_control` is true, `move_to` and `move_both` use C2 timed joint splines with `motion=robo.motion_profile(velocity=1.0, acceleration=4.0, jerk=40.0)` (rad/s, rad/s², rad/s³) or phases (`"native"`, `"transit"`, `"approach"`, `"carry"`, `"precision"`, or `motion_window`). `move_both(left=final_left, right=final_right, via=[...], motion=profile)` joins waypoints continuously in simulation time; `preview=True` checks feasibility without moving.
- Straight-down (`pitch=90`) reach stays low (`y <= 0.0` at `z=0.80`, `y <= -0.05` at `z=0.90`, unreachable near `z=1.0`); tilted/level reaches farther and higher. Point along any required rotation axis (`pitch=90` for a vertical twist) so rotation runs on `joint6`. Lift held objects so `object_bottom_z = tcp_z - L_below` clears obstacles (`+0.03` m) before lateral travel.
- Prefer supported `place-and-regrasp` on a clear central patch for compact uniform objects (`< ~6–7 cm`), reserving in-air handoffs for elongated parts (`>= 5 cm` free span) or orthogonal 90° flat-face head clamps; enforce sequential single-arm clearance in shared central zones.
- Current adapters report `force_control=False`, `force_feedback=False`, `gripper_force_control=False`, and `impedance_control=False`: neither obstructed closure nor tracking lag measures force.
- In dynamic scenes or tasks with a benchmark-driven third arm, keep both arms at their starting poses and call `robo.wait(steps=..., until_scene_still=True, still_steps=12)` while watching `cam_head` until the third arm both finishes acting and fully retracts to rest; always reserve `>= 25–30` native steps for final `robo.home("both", open_gripper=True)` cleanup.

## The VLA
- `pi0_pick(prompt=None, arm, max_chunks)` runs frozen Pi0.5 closed-loop on all 3 views and both arms (`arm` is a label; <=50 actions/chunk).
- `Pick.success` is heuristic: verify `Pick.left`/`Pick.right` and wrist views (`prompt=None` uses `robo.task`; no `<...>`). Switch to Coarse + Delta if Pi0.5 drifts.

## Perception
- Take `view = robo.snapshot()` (or `refresh=True`); pass `step=view['step']` to `image` and `observation_id=view['observation_id']` to `locate`, `segment`, `back_project`, `crop_grid`, `ray_at_z`, `rays_at_z`, `match_shapes`, `stereo_elevation`, `match_cavities`, `triangulate`, and `camera_meta`. Check `robo.require_current(result)`; motion invalidates currentness.
- Three 640x480 views: `cam_head` (global) and `cam_left_wrist` / `cam_right_wrist` (close-up). Pixels are `(row, col)` (0,0 top-left).
- `locate(text, camera)` uses SAM3 + depth for 3D `center_xyz`, `top_z`, footprint, and `grasp_yaw` (verify mask vs image; handles/occlusion shift footprint). `segment` + `back_project` measure pixels.
- For tight features or after any tip/drop, inspect `display(robo.crop_grid(...))` and prefer two-view `triangulate` (`miss_m < 0.005` m) over single-view `ray_at_z` (pass true `z = z_support + h`, never stale height). Clear obstructing arms and re-observe after contact.

## Judging progress
- Nothing reports task success mid-run: judge from fresh views and robot state.
- Confirm grasps by seeing the object move with the arm (add 2–3 cm lift for sag/slip) and placements after opening + withdrawing (on a rim or beside target is not placed).
- Final checks are strict (~1 cm, a few deg, all named/plural items handled, exact press counts, undisturbed upright neighbours, articulated parts at travel end, containers returned upright after pouring). Re-check and fix while budget remains.
- Most tasks require BOTH arms back at start pose (`<= 0.15 m`, `<= 20°`) with BOTH grippers open (`opening > 0.8`, sometimes `> 0.9`) once satisfied. Ensure stable support before releasing and homing.

## Safety and recovery
- One episode, no reset: inspect after motion, stop if unstable/obstructed, and recover in place.
- After any failure, diagnose the cause (wrong target, missed grasp, slip, IK limit, rim contact, early release) and change one variable; never repeat an identical failing call.
- Re-observe and verify clearance before every recovery move.
