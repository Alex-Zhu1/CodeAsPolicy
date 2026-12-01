# Operating knowledge for RoboDojo (Slim Orthogonal API, no task recipes)

## Robot frame and gripper geometry
- Two 6-DoF ARX-X5 arms (`"left"` at `-x`, `"right"` at `+x`) stand at `x = ±0.30, y = -0.45`; `+y` points away, `+z` up; table top is `z = 0.765` m. `robo.task` is authoritative.
- `robo.goto(arm, xyz, ...)` drives the finger-pad centre `tcp_pos` (`0.145 m` ahead of `eef_pos`). Fingertips extend `+1.3 cm` beyond `tcp_pos`; closed pads are `~2.4 cm` wide (`±1.2 cm`), the jaw-rail crossbar `5–7 cm` behind `tcp_pos` spans `±5 cm` even when closed, and the wrist camera protrudes above the wrist.
- Angles are degrees: `pitch=90` points straight down, `pitch=0` points level; at `pitch=90`, `yaw` sets the jaw closing line (`yaw=0` closes along world `x`, `yaw=90` along world `y`, i.e. across an object's narrow width when `yaw = long_axis_deg ± 90`), and `roll=0`.
- Gripper `opening` is `0.0` closed to `1.0` fully open (`jaw_gap ≈ 0.0023 + 0.1091 * opening` m; `GRIP_ZERO_M ≈ 2.3 mm`). Thin items (`< 3.5 mm`) read `opening ≈ 0.0` even when held: confirm lifts visually with `robo.look(...)`.

## Single-arm-first motion, grasping, and error fuses
- **Default to sequential single-arm work**: use `"left"` for `-x` items and `"right"` for `+x` items while keeping the idle arm parked near `robo.home(idle_arm)` so it never occludes `cam_head` or collides over central containers. Only move both arms when the task physically requires two-handed action. For cross-workspace transfer or 180° reorientation of compact objects, prefer `place-and-regrasp` on a clear table patch.
- **Preflight reachability in 0 steps**: straight-down (`pitch=90`) reach stays near `y <= 0.0` at `z=0.80` (`y <= -0.05` at `z=0.90`); tilted poses (`pitch=45..70`) reach farther and higher. Call `robo.goto(arm, goal_xyz, pitch=..., yaw=..., dry_run=True)` BEFORE picking an object so you choose a pickup yaw/arm that can reach the destination without hitting joint limits mid-air.
- **Stable pickup, gentle carry, and clean release**:
  1. Approach hover `3–4 cm` above target with `grip=0.5` (or `'open'`), descend to grasp height, and call `robo.gripper(arm, 'close')`. Grasp elongated tools near their rigid centre of mass or metal neck — avoid round rubber handle ends that twist and slip during rotation.
  2. Lift vertically (`by=(0, 0, 0.05)`, `gentle=True`) so `object_bottom_z = tcp_z - L_below` clears container rims and dividers by `>= 3 cm` before lateral travel, and check `robo.look(wrist_cam)` when hold or orientation is uncertain.
  3. Always pass `gentle=True` when transporting or rotating held tools (`robo.goto(arm, place_hover, pitch=..., yaw=goal_yaw, gentle=True)`).
  4. Descend into the target slot (`contact=True` for final seating/pressing), then release with `robo.gripper(arm, 'open')` AFTER arriving — never pass `grip='open'` on a carrying `goto` (which opens at the start of motion). Withdraw straight up (`by=(0, 0, 0.05)`) before moving laterally.
- **Automatic physical fuses (`NotExecuted`, `Blocked`, `Dropped`)**:
  - `NotExecuted` (0 steps): target/path unreachable — read the suggested reachable `pitch` / `z` in the error message.
  - `Dropped`: held object slipped mid-carry; the trajectory stopped immediately and skipped the rest of the cell, attaching post-stop views. Locate where the object landed and re-grasp nearer its rigid centre with `gentle=True`.
  - `Blocked`: non-contact move stalled or gripper wedged on open; inspect the attached views, clear the rim/wall, and retry (`contact=True` disables `Blocked` for intentional presses, seating strokes, or wall pushes).
- In scenes with a benchmark-driven third arm, wait at start poses with `robo.wait(steps=..., until_scene_still=True)` until it finishes and retracts; reserve `>= 30` steps for final `robo.home("both", open_gripper=True)`.

## Immediate visual inspection and 3D localisation
- `robo.look(cams, grid=True, crop=(r0, c0, r1, c1), zoom=3, marks=..., tile=True)` captures at the exact moment it is called (0 steps). Pixels everywhere are `(row, col)` (`row=0` top, `col=0` left — never swap with `(x, y)`). Always visually verify candidate pixels on a `grid=True` crop rather than trusting blind colour thresholds alone.
- Prefer two-view triangulation `robo.to_world(cam1, (r1, c1), pair=(cam2, (r2, c2)))` for unknown 3D heights (e.g. `cam_head` + an overhead wrist view; checks ray skew `miss_m`). On known horizontal surfaces use `robo.to_world(cam, (r, c), z=0.765 + h)`. Verify 3D targets by projecting back with `robo.to_pixel(xyz, cam)` or `marks=[('world', xyz, 'goal')]`.
- **Check asymmetric slot polarity before placing**: for contoured recesses or asymmetric tools (head vs handle, wide end vs narrow end), inspect a zoomed crop `robo.look('cam_head', crop=..., zoom=3, grid=True)` (and if monochrome/low-contrast, scan 3–4 near-nadir wrist `robo.state()` poses `4–5 cm` apart into `robo.stereo_elevation` + `robo.match_cavities`) to verify which end of the cavity holds the wider/deeper head — never guess 180° polarity.
