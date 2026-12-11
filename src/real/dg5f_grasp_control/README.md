# dg5f_grasp_control

DG5F-S real-hand grasp controller package.

This package keeps the existing DG5F-S effort controller launch file and moves the custom grasp algorithm from a single experimental script into a ROS 2 Python package.

## Build

Place this package under your workspace `src/` directory, then build:

```bash
cd /home/chu/hand
colcon build --symlink-install
source install/setup.bash
```

## Recommended Execution

Left hand, terminal 1: start the effort controller.

```bash
ros2 launch dg5f_s_driver dg5f_s_left_effort_controller.launch.py
```

Terminal 2: start the grasp controller.

```bash
ros2 launch dg5f_grasp_control grasp_real.launch.py
```

You can also run the node directly:

```bash
ros2 run dg5f_grasp_control grasp_real
```

For the right hand, use the combined launch below. It selects the right joint
state/effort topics, analytic FK/Jacobian, poses, measured friction parameters,
gain overlay, and `dg5fs_right_w_mount.urdf` gravity model.

## One-Command Execution

If the existing `dg5f_s_driver` package is available in the same workspace,
these launches start both the effort controller and grasp node:

```bash
# Left
ros2 launch dg5f_grasp_control grasp_with_effort.launch.py

# Right (friction scale 1.0)
ros2 launch dg5f_grasp_control grasp_with_effort_right.launch.py
```

Common settings live in `config/grasp_real_common.yaml`; hand-specific gains
live in `config/grasp_real_left_gains.yaml` and
`config/grasp_real_right_gains.yaml`.

## General grasp force policy (`grasp_type=1~5`)

The ordinary grasp modes always use the geometric centroid as the force
centroid: `Cv = Cg`. Following the corrected interpretation confirmed with the
professor, nominal force magnitude is proportional to fingertip distance from
`Cg`. Finger ID `1` is the thumb, and its magnitude is the user command
`alpha1`.

```text
d_i         = ||Cg - P_i||
alpha_thumb = alpha1
alpha_i     = alpha1 * d_i / d_thumb
fhat_i      = (Cg - P_i) / d_i
```

For a three-finger grasp, `Cg` is the arithmetic mean of the three contacts,
so this distribution directly satisfies `sum(alpha_i * fhat_i) = 0`. For four
or five fingers, the polygon signed-area centroid is generally different from
the vertex mean. The controller therefore keeps the thumb at `alpha1` and
uses a non-negative 3-D force-balance solver to find the solution closest to
the nominal distance-proportional distribution.

If a bounded non-negative solution is unavailable, the controller does not
fall back to the unbalanced legacy policy. It ramps the last valid regular
Cartesian force to zero over `force_balance_error_ramp_sec` while remapping it
through the current Jacobians, latches
`controller_phase=force_balance_error`, and rejects relative-rotation targets
until a grasp type is selected again.

Every inactive finger in regular grasp types 1-5 holds all four joints at the
currently selected pre-grasp pose. Because a newly selected finger is already
waiting there, it joins the Jacobian-transpose grasp immediately without a
separate PD preparation delay or force blend. A 2F-I/2F-M switch still holds
the three-finger bridge for 0.5 s to preserve grasp continuity; relative-
rotation targets are rejected during that bridge.

Regular grasp types use adjacent-joint following for inactive-finger collision
avoidance. The monitored chain is index J1 -> middle J1 -> ring J1 -> pinky J2.
When adjacent values approach or cross within 2 degrees, their current offset
is stored. The inactive finger then tracks the adjacent joint displacement and
velocity with dedicated PD control. A following inactive finger can become the
source for the next inactive finger, so avoidance propagates from middle to
ring to pinky in the same control cycle. Downstream targets use the propagated
command target instead of waiting for upstream joint feedback. Following ends
when the source moves at least 2 degrees away on the safe side; ordinary pose
PD completes the follower's return to pre-grasp. Joint limits keep a 0.03 rad
margin; defaults
are `Kp=0.5`, `Kd=0.10`, and `limit=0.25 N.m`. The remaining three joints stay
at pre-grasp, and ENV does not use this avoidance path.

## Relative rotation command

The former sphere diameter/center estimator, its debug fields and UI feedback
topics have been removed. Blind continuous rotation captures the first settled
5F joint pose directly, then advances between release/regrasp phases without
an added initial shape-estimation wait. Index/middle/ring release J1 uses the
shortest PCA-center-to-virtual-contact 3D radius among those three fingers.
Its equivalent diameter maps 55..75 mm to 8°..the configured upper angle
(19° by default), clamped at the endpoints. The 9 mm tip correction is already
in the virtual contacts. Initial and final post-pinky 5F captures cache the angle;
existing direction ratios and all other release joints retain their paths.
Sphere-height IK correction and sphere-height stops remain removed. Tactile contact-point reporting and optional
missed-thumb-contact feedback remain independent of object shape.

The first settled 5F joint configuration is saved as a copy. Pinky release
uses its current J1 minus `blind_pinky_release_deg` (7 degrees), with J2..J4
from the Pre-rotation pose (pose type 5), clipped to joint limits. Existing joint
PD holds that target through the 3F rotation/alignment. The former 10 mm
Cartesian IK and PCA-center-dependent release gate are removed. Re-enabling
5F releases pinky position PD and resumes the ordinary Jacobian-transpose grasp
policy. The post-regrasp five-sample slope stability requirement is unchanged.

The web Rotation button and the real/simulation angle-topic adapters now use
**2F..5F thumb-pair rotation**. The command is a signed relative angle, limited by
`ellipse_rotation_max_deg` (default 45 degrees). A valid command-time rotation
frame and a successful ordinary force-balance cycle are required. Both 2F-I
(`grasp_type=1`, thumb/index) and 2F-M (`grasp_type=2`, thumb/middle) are supported,
as are 3F, 4F and 5F (`grasp_type=3..5`).

For 5F, command-time FK fingertip centers are fitted to an ellipse in their
PCA/SVD UV plane using 5 mm fingertip normal offsets, exactly as before. For
3F/4F, the existing grasp geometric centroid and best-fit SVD contact plane are
used; an underdetermined ellipse is not fitted to three/four points. For 2F,
the grasp midpoint is the center and the configured palm normal defines the
plane, since two points cannot determine it. A zero projected pair vector or
collinear 3F/4F contact constellation is rejected. The center `C0` and normal `n0`
define the fixed rotation axis for this command. The normal faces hand +X;
when perpendicular to +X, its largest component is made positive. A positive
angle follows the right-hand rule about this normal (not the legacy -X axis).

All active fingers, including the thumb, receive a balanced rotation wrench.
The previous tangential rule sets the requested axial moment; a minimum-norm
allocation removes its unintended net force:

```text
e = theta_reference - theta_thumb_pair
t_i = normalize(n0 × (Pi - C0))
Fr_raw_i = (Kp * e - Kd * omega_thumb_pair) / max(norm(Pi - C0), radius_min) * t_i
M = sum(dot(cross(Pi - C0, Fr_raw_i), n0))
sum(Fr_i) = 0; sum(cross(Pi - C0, Fr_i)) = M * n0
Ftotal_i = Fordinary_grasp_i + Fr_i + Fhold_i
tau = existing limited Jacobian-transpose force mapping
```

`ellipse_rotation_kp` defaults to 0.4 (N·m per radian per finger), giving about
0.87 N per finger at a 5-degree error and 40 mm contact radius before allocation
when angular velocity is zero.
`ellipse_rotation_kd` defaults to 0.05 (N·m·s per radian per finger).
It opposes the measured thumb-pair vector angular velocity, including during reference
motion; setting it to zero restores P-only forces. Angular velocity is the
unfiltered finite difference between pair-angle sample timestamps. D gain
must be finite and nonnegative. Reference ramp and reached logic are unchanged;
on reaching the angle tolerance both P and D rotation forces are removed.

The former 80%-speed-drop stop has been removed. Normal completion now depends
only on absolute fingertip angle error entering the configured tolerance
(default ±1 degree), regardless of speed or reference-ramp progress. Both P and
D rotation forces are removed immediately and do not resume for that command.
Ordinary grasp force stays active. Commands already within 1 degree can finish
without moving. Timeout and invalid-feedback shutdown remain fallbacks.

The ordinary grasp, collision handling, gravity/friction compensation and torque limits
remain active. The command-start fingertip mean is rotated around the frozen
pivot using the observed thumb-pair angle. Its difference from the current
fingertip mean is the **FK grasp-reference displacement**, not an independently
observed object center. This compensates for the mean moving during a rigid
rotation of an asymmetric contact layout. Both observations use the same
worker snapshot and timestamp, at the existing angle-sampling rate.
The corrective net force is `-Kcenter * displacement - Dcenter * velocity`;
velocity uses `relative_rotation_velocity_alpha` filtering. Defaults are
`ellipse_rotation_center_kp=180 N/m`, `ellipse_rotation_center_kd=2 N s/m`, and
`ellipse_rotation_center_force_limit=8.4 N` (net force). Its allocated contact
forces have zero moment about the frozen pivot when geometry permits.
Two contacts cannot independently control all torque axes; in that case the
allocation preserves net force and the commanded-axis moment, while off-axis
moments can remain. The combined rotation/hold forces are scaled together to
the per-contact `relative_rotation_force_limit`, preserving their balance.
Displacement above `relative_rotation_position_error_limit_m` (default 25 mm),
invalid data, timeout or completion removes both additions. No position hold
persists after the rotation command ends. Rolling/slip can bias this proxy;
the controller does not guarantee a fixed true object center. Joint torque
saturation, friction and contact loss can also change the achieved wrench.
The
existing reference ramp, rotation timeout (1 second), force and radius limits
are reused; hardware gain YAML files can override the ramp.

The controller samples the **thumb->middle FK vector** in the command-time UV
plane at `ellipse_rotation_fit_period_sec` (default 0.05 s; parameter name kept
for compatibility). Sampling uses the existing worker; no UI feedback is needed.
Only the command-start frame defines the center/plane; there is no new
ellipse fit or center estimate in the angle-observation path. Finger 1 is thumb,
finger 2 is index and finger 3 is middle. The angle estimator uses middle when
present in the supplied active IDs, otherwise index; thumb is always required.
It accepts noncontiguous/reordered active ID lists. Thumb->index fallback is
used in actual 2F-I rotation, while 2F-M/3F/4F/5F prefer thumb->middle. Worker
snapshots and force outputs contain only command-time active finger IDs;
changing the grasp cancels rotation. The angle is computed from normalized projected vectors:

```text
partner = middle if active else index
d0 = UV_start.T * (Ppartner_start - Pthumb_start)
d  = UV_start.T * (Ppartner_current - Pthumb_current)
theta_thumb_pair = atan2(cross2(normalize(d0), normalize(d)), dot(normalize(d0), normalize(d)))
```

This directed vector has a 360-degree period, independent of ellipse anisotropy,
other-finger movement and changes in thumb-pair separation. Common translation
cancels without estimating a new center. No minimum separation or separation-change
gate is applied; a projected norm <=1e-12 m is rejected as numerically zero.
The old five-contact rigid-rotation RMS check is removed. The UV plane remains
fixed, even if the current fingertip constellation tilts. The tangential force
direction, command-time pivot/normal and signed command convention remain
unchanged. Reached means absolute target-minus-estimated angle error is within
`ellipse_rotation_tolerance_deg` (default 1 degree, with no target-relative cap
or dwell requirement); added rotation force is
then zero and is not re-enabled by subsequent observation updates.

`ellipse_rotation_observation_sec` defaults to 1.5 seconds **from command start**.
After reached, timeout or error, valid angle samples continue
updating the displayed fingertip estimate and remaining angle within that window.
Observation does not change the stopped phase, reapply force or extend the force
timeout. Invalid samples leave the last valid estimate unchanged. Once the
window expires, pending observation work is discarded and the last values remain.
If an existing force timeout is longer than 1.5 seconds, an actively rotating
command still receives its required feedback until its ordinary stop condition;
the observation window only governs updates after force removal. Release, pose
or grasp changes clear the reference and end observation immediately.
The UI labels are `손끝 추정각` and `손끝 기준 남은 각도`, not object-angle readings.

A zero/invalid projected pair vector, >30-degree intersample jump, missing fingers,
invalid gains, stale feedback (>max(0.15 s, three fit periods)) or timeout
removes added rotation force. Release/pose/grasp changes cancel the command.
Failed command validation leaves the previous command untouched. The web UI
removes the old TEST button and permits Rotate for active 2F..5F grasps with
thumb and index/middle; the controller validates the rotation frame again.
Ellipse visualization remains 5F-only; no 2F/3F/4F object contour is inferred.

This is a **thumb-pair FK vector angle**, not independently measured object rotation.
Rolling/slip, changed contact distribution or nonplanar motion can affect it.
Commission with a small signed angle; gain/timing are not hardware-validated.
SciPy is required (`python3-scipy` ROS dependency).

### Legacy direct controller path

The following describes `prepare_relative_rotation(..., ellipse=False)`, kept
for existing direct callers and tests. The real/simulation angle-topic adapters
explicitly select `ellipse=True`.

`/dg5f_grasp_control/relative_rotation_deg_cmd` contains a signed angle in
degrees relative to the current fingertip contact constellation. For regular
`grasp_type=1~5`, command time captures the thumb pivot `Pt,0` and every
`Pi,0`. The thumb receives only its ordinary grasp force. For each non-thumb
finger a fixed target is formed as
`Pi,d=Pt+R(theta_ref)(Pi,0-Pt,0)`, where current `Pt` allows common translation
without changing the stored relative geometry. The additional force is
`Fr,i=[kr(Pi,d-Pi)+kd(Pdot_i,d-Pdot_i)]/max(rho_i,rho_min)`. The defaults are
`relative_rotation_position_kp=24.0` and `relative_rotation_position_kd=0.0`;
set the latter above zero to use `Pdot_i` from `Ji*qdot` and `Pdot_i,d` from
the smooth reference-ramp velocity.
The ordinary grasp force remains active, so `Fi=Fg,i+Fr,i` and
`tau_i=Ji.T Fi`. All target coordinates and `rho_i` remain based on the
command-time geometry. Positive commands follow the right-hand rule about
`link_base -X`.

The phase is `rotating`, `rotation_reached`, `rotation_timeout`, or
`rotation_error`. Once every driven fingertip is within the configured
final-position tolerance, the phase becomes `rotation_reached`; the Cartesian
position term remains active as a hold only until the command timeout. At 1 second
the additional rotation force is removed even if the target was reached. The
estimated angle uses non-thumb contact vectors relative to the current thumb,
but it is not an object-pose measurement:
rolling or slipping contacts can make it differ from the physical object
angle. There is no timed `Cv -> Cg` transition; the obsolete
centroid-transition stage has been removed.

For the right hand, `/dg5f_grasp_control/right/continuous_rotation_cmd=true`
starts a repeating sequence from `pose_type=5`: middle, ring+index, thumb, and
pinky move in order. After the thumb move, fingers 1--4 return to the
Pre-rotation pose while only pinky J1 releases. Pinky J1 returns when the next
middle release starts. The sequence uses the Pre-rotation pose PD; pinky J1
keeps its configured gain scale.

From right-hand `pose_type=6`, the same command starts a five-finger blind
grasp, waits `blind_rotation_grasp_settle_sec`, and releases middle alone for
0.18 seconds with its fixed J1 offset, J2/J3 opened by 3 degrees, and J4 at its
initial value. After a 0.28-second regrasp, index and ring release together for
0.18 seconds and regrasp for 0.28 seconds. Thumb then releases together with
middle and ring for 0.18 seconds: thumb uses J1=0.2436, J2=-1.5139, J3=0.1232,
and J4=0.8207 rad; middle and ring open J2/J3 by 3 degrees from their current
angles while keeping J1/J4 fixed. All three regrasp for 0.28 seconds. Pinky J1
then opens by 10 degrees and stays released while fingers 1--4 return to
`RIGHT_HAND_BLIND_GRASP_INITIAL_POSE` for 0.28 seconds. The sequence repeats
from the middle-only release, regrasping pinky at the same instant.

## Relative task-space translation

`/dg5f_grasp_control/relative_translation_cmd` uses
`geometry_msgs/msg/Vector3Stamped`. Send meters with `frame_id=world` (converted
through the latest hand-to-world rotation) or `frame_id=link_base`. A valid
command for `grasp_type=1~5` captures the current geometric centroid and stores

```text
C_target = C_start + delta_link_base
```

The maximum command norm defaults to `relative_translation_max_m=0.020`. At
command time the controller captures every active fingertip and sets

```text
P_target_i = P_start_i + delta_link_base
```

The Cartesian reference advances with a 0.7-second smoothstep instead of a
position step. Every fingertip uses its own full 3-D target error and velocity:

```text
F_translation_i = (Kp (P_reference_i - P_i)
                  + Kd (Pdot_reference - Pdot_i)) / N_contacts
F_total_i = F_grasp_i + F_translation_i
tau_i = Ji.T F_total_i
```

The per-finger and total translation-force limits, a 3-second timeout, full
3-D fingertip settle checks, and normal grasp torque clipping remain active.
Start real-hand commissioning with a 1 mm command and keep RELEASE ready.

`GraspDebug` reports the start, target, delta, remaining error, centroid
velocity, commanded Cartesian force, per-finger translation forces, and the
exact 20-joint translation contribution in `translation_torques`. These are
controller commands, not force sensor measurements. The phase is one of `translating`,
`translation_reached`, `translation_timeout`, or `translation_error`.

## Floor-card pinch (`grasp_type=7`)

CARD starts only from card pre-grasp (`pose_type=4`). Thumb and index first receive 3 N in
World `-Z`; if both FK fingertip positions stay within 0.2 mm for 0.2 seconds,
the index additionally receives 4 N toward the thumb in the World XY plane.
Both fingers keep World `-Z` contact-height feedback, and a second 0.1-second
stall stores the current index J1–J3 angles and holds them while index J4 moves
toward 80 degrees. J1–J3 use the ordinary pre-grasp PD (`Kp=0.285`, `Kd=0.05`,
limit `0.25 N·m`), while J4 uses `Kp=6.0`, `Kd=1.4`, limit `0.50 N·m`.
The pinch forces remain active and this final phase has no timeout. Pose, grasp,
Teaching, RELEASE,
or stale JointState commands cancel CARD control. The command sequence is:

```bash
ros2 topic pub --once /pose_type std_msgs/msg/Int32 "{data: 4}"
ros2 topic pub --once /grasp_type std_msgs/msg/Int32 "{data: 7}"
```

## Tuning

Common limits/timing and hand-specific gains are in:

```text
config/grasp_real_common.yaml
config/grasp_real_left_gains.yaml
config/grasp_real_right_gains.yaml
```

Current Translation tuning differs by hand:

```yaml
# grasp_real_left_gains.yaml
relative_translation_kp: 600.0
relative_translation_kd: 6.0

# grasp_real_right_gains.yaml
relative_translation_kp: 1200.0
relative_translation_kd: 20.0
relative_translation_velocity_alpha: 0.50
```

## File Roles

```text
dg5f_grasp_control/grasp_real_node.py   ROS 2 node and state machine
dg5f_grasp_control/kinematics.py        left/right FK and analytic Jacobian selector
dg5f_grasp_control/kinematics_*.py      hand-specific FK and analytic Jacobian
dg5f_grasp_control/grasp_policy.py      alpha, centroid, collision avoidance, J.T force mapping
dg5f_grasp_control/friction.py          friction compensation function
dg5f_grasp_control/friction_params_*.py measured left/right friction coefficients
dg5f_grasp_control/poses.py             left/right normal and pre-grasp poses
dg5f_grasp_control/mujoco_gravity.py    MuJoCo gravity compensation
dg5f_grasp_control/hand_model.py        joint names and finger index mapping
```

## Shared controller architecture

The grasp equations and state machine are implemented once in:

```text
dg5f_grasp_control/grasp_controller.py
```

Both adapters use this controller:

- `grasp_real_node.py`: ROS joint-state/effort I/O, gravity compensation, and friction compensation.
- `src/mujoco/grasp_sim.py`: MuJoCo state/actuator I/O and simulation gravity compensation.

The shared controller includes pose control, grasp types 1–6, finger switching,
inactive-finger targets, envelop grasp, polygon-centroid groped grasp, collision
repulsion, and relative Cartesian manipulation. Therefore changes to
`grasp_policy.py`, `poses.py`, `hand_model.py`, or `grasp_controller.py` are
used by both real hardware and MuJoCo.

Run MuJoCo from the workspace source tree:

```bash
cd ~/hand
source install/setup.bash
python3 src/mujoco/grasp_sim.py
```

The simulator reads `config/grasp_real_common.yaml` and subscribes to the same
`/grasp_type`, `/pose_type`, alpha1, relative-rotation-degree, and
rotation-matrix topics as the real node. The relative command topic is
`/dg5f_grasp_control/relative_rotation_deg_cmd`; it runs the same shared
relative-rotation controller.


## Thumb endpoint correction and Pre-rotation 2 rotation pivot

The left/right control FK uses 36.8 mm for the thumb terminal segment,
including the measured 5 mm tip extension. The right analytic Jacobian and
left finite-difference Jacobian use this corrected endpoint. Remove separate
thumb-extension additions in consumers: virtual surface contacts now apply
only their existing 9 mm radial offset to incoming FK points. Other finger
lengths and the URDF mesh/reference vendor formula files are unchanged.

Manual Rotation in pose 6 uses the captured regular grasp `cg` as a fixed
pivot and the FK best-fit plane normal as its axis. It skips ellipse fitting
for the rotation frame, uses the perpendicular FK lever arm, and retains
thumb-pair angle observation plus balanced rotation/position-hold force
allocation. This does not change the continuous joint-PD rotation sequence.


Pose 6 adds bounded startup P assistance only for 5..<15-degree manual rotation
commands: at rest it uses at most the existing 15-degree P effort, ramped with
the original reference. In 5F, forward FK motion (raw and filtered rate >=2 deg/s for 10 ms) starts
a 30 ms smooth fade. The first-degree travel cap remains a fallback, and
assistance does not re-arm after recoil. Original damping,
force/torque limits, goal tolerance, position hold and timeout remain active.
Set `pose2_rotation_startup_reference_deg=0` to disable this experiment.


### Pose-6 5F planar point registration

Manual 5F Rotation in pose 6 now fits a planar rotation of all FK endpoints
against their initial positions, removing each set's mean translation. It
keeps the persistent grasp-centroid reference and command-time axis fixed. The old pair angle is a
diagnostic. The D angular rate comes from J*qdot least-squares point motion
and a 20 ms low-pass filter, independently of the 10 ms position angle fit.
Centered 3-D fit RMS scales P rotation effort linearly
between 2 and 5 mm; at 5 mm it latches braking. D damping remains independent
of RMS and ordinary grasp remains active. Thresholds/time constant
are exposed as `pose2_rotation_fit_good_rms_m`, `pose2_rotation_fit_bad_rms_m`,
and `pose2_rotation_velocity_filter_sec`. These are test settings, not a
physical contact-confidence guarantee. Existing goal/timeout latches remain;
post-stop observation cannot restart torque. New GraspDebug diagnostic fields
require controller AND rosbridge restart after rebuilding the interfaces.


Pose-6 5F controlled stop now latches `rotation_braking` on target approach,
crossing, high RMS or timeout. Independent centroid hold remains active; FK
D damping remains until a stable low speed (2 deg/s for 50 ms), bounded by a
0.5 s brake window. The allocator rejects positive-power D forces and fades
D in the final 20% of the brake window. Stop does not reverse/re-arm P drive.
Fresh manual rotation requests are rejected until braking completes. These
changes apply to manual 5F Rotation in pose 6; continuous joint-PD rotation
and legacy pair-angle paths retain their previous stop behavior.


The motion-triggered startup fade applies only to pose-6 5F manual rotation.
Its threshold/detection/fade times use `pose2_rotation_startup_speed_deg_s`,
`pose2_rotation_startup_detect_sec`, and `pose2_rotation_startup_fade_sec`.
Stationary maximum assistance and all controlled-braking limits are retained.


### Persistent YZ position PD (pose-6 manual 5F)

Initial corrected-FK polygon centroid is captured after 200 ms of low joint
speed, or when a valid manual Rotate starts earlier. It remains the hand-local
reference across Rotate commands. This is grasp geometry, not measured object COM.
The reference survives partial regrasp; correction pauses until 5F resumes.
New pose/release/Teaching/intentional translation clears the reference.
Continuous joint-PD rotation retains its existing behavior and pauses this loop.

Only current YZ position error and its filtered velocity are used. There is no
integrated target, no 2 mm/s velocity ramp and no anti-windup state:

```
e = current_FK_centroid - reference_centroid
r_YZ = limit_norm(-e_YZ, 0.008 m)
v_YZ = -filtered_centroid_velocity_YZ
J_YZ = fingertip_Jacobian[1:3, :]
J_dagger = J_YZ.T @ inverse(J_YZ @ J_YZ.T + 0.003**2 * I)
delta_q = J_dagger @ r_YZ
delta_qdot = J_dagger @ v_YZ
tau_YZ = 1.2 * delta_q + 0.05 * delta_qdot
```

YZ gains are set independently by `pose2_yz_joint_kp` and `pose2_yz_joint_kd`.
They target smaller FK-centroid error without integral action; sub-millimeter
physical object-center accuracy is not guaranteed by this encoder-only estimate.

The same error/velocity/Jacobian gives the same output on every cycle. When
error and velocity are both zero, correction is zero immediately. The
instantaneous correction is mapped through the existing equivalent-force/J.T
pipeline and torque budgets; it does not introduce an actuator position controller.
X is free, so allocated YZ correction forces are `[0,Fy,Fz]`. X height feedback
remains in regrasp. No initial joint posture is locked against rotation.

Current bounds: 8 mm instantaneous position correction
(`pose2_yz_offset_limit_m`, legacy name; not a cumulative state), 10 degrees
joint correction, 10 degrees/s mapped derivative error, 8.4 N net force and
0.14 Nm added per joint. Ordinary grasp receives priority, then YZ correction,
then rotation. Final compensation/actuator clipping remains active. More than
25 mm YZ reference drift or invalid inputs stops added manipulation.
The old `pose2_yz_velocity_gain` and `pose2_yz_speed_limit_m_s` parameters are
removed. Legacy XYZ center-force gains do not set pose-6 manual 5F PD gains.

Position error updates every 10 ms with the existing 20 ms velocity filter;
force calculation runs in the 5 ms target loop. Correction continues after
ordinary angular stopping, independently of rotation-fit RMS. Real object
movement can differ because rolling/slip and fingertip geometry are unobserved.
Physical performance is not yet verified.

### YZ diagnostics and focused console log

The panel reads `YZ position PD · X via regrasp`. `PD correction` shows the
current (clipped) correction magnitude and signed Y/Z components. It is not
an accumulated displacement. `LIMITED_POSITION_ERROR` / `CLAMPED` indicates the
instantaneous 8 mm error clip. Other bounds are `LIMITED_NET_FORCE`,
`LIMITED_JOINT_TORQUE`, `LIMITED_JOINT_RATE`, `LIMITED_IK_STEP` and
`LIMITED_GRASP_BUDGET`. Force/joint limits take display priority.

Rotation budget min is a large numeric card retaining the smallest forward-drive
budget during the command, including after stop. It resets on a new command. During active rotation,
a torque-bound reduction appends `ROT_LIMIT joint_f_j`; other reductions report
FORCE or GRASP_BUDGET. The live allocation fraction remains in the console as `budget`, with the
remembered value as `minBudget`. Stopped frames no longer misleadingly report
100% merely because requested rotation is zero.
Same-geometry model checks can show direction-dependent headroom because
ordinary grip torque adds to rotation in one direction and subtracts in the other.

Torque maxima include allocated YZ torque, its final-command delta after
limits, final motor command and encoder speed, with joint names. `20 joint
values` expands signed joint-aligned values. `Ring · joint_4_1` shows grasp
J.T F, YZ increment, final command without/with YZ, IK delta-q and encoder speed.
`Adds/Opposes grasp component` compares command signs; it does not determine
contact pressing/release. The ring tip Y/Z contribution is a first-order FK
calculation for that joint, not predicted object motion.

`<debug_topic>/yz_hold_diagnostics` uses standard Float64MultiArray at 20 Hz:
`[time_s,active,velocity_valid,JointState_callback_age_s, allocated[20],
YZ_command_delta[20], final_command[20], filtered_qdot[20],
PD_y_m,PD_z_m,PD_limit_m,0,0,PD_clamped,
ring_grasp_tau,ring_dy_dq,ring_dz_dq,ring_delta_q]` (94 values).
The two zero slots retain wire compatibility with removed velocity targets.
The frontend accepts older 84/90-value packets with unavailable missing fields.
Joint arrays use `joint_1_1` through `joint_5_4`, Nm and rad/s; ring derivatives
use m/rad. Command delta removes only YZ hold, reapplies policy/final actuator
limits, and keeps current rotation/compensation fixed. It is not measured torque.
Missing velocity or callback age >=100 ms shows Unavailable; snapshots older
than one second show STALE. Callback age is receipt age, not sensor latency.

Old grasp/pinky/Teaching bulk console dumps are removed. One `[YZ]` line runs
every `log_dt` (default 0.25 s) during pose-6 5F with a reference, reporting
phase/status, YZ error, instantaneous PD correction, joint-aligned torques and
speed, plus the focused ring comparison. Warnings/errors and zero-effort
shutdown remain visible; ordinary controller events use ROS DEBUG.

Rebuild/restart the controller and refresh the UI. This change reuses the
standard diagnostic topic; no interface rebuild or rosbridge restart is needed.

### Manual 5F ALPHA-dependent additional angular drive

Pose-6 manual 5F preserves its original angular P at ALPHA <=3 and adds drive
only for grip above that reference:

`gain_scale = 1 + pose2_rotation_alpha_gain_slope * max(0, alpha1/reference_alpha - 1)`

`relative_rotation_alpha1_reference=3.0` and
`pose2_rotation_alpha_gain_slope=0.5` give 1x at ALPHA 3, 1.5x at 6 and
1.6667x at 7. The relationship is continuous at the reference. The slope was
reduced from 1.4375 after torque redistribution made rotation too strong;
ALPHA 7 angular P is approximately 43% lower, while ALPHA 3 is unchanged. The old global
`pose2_rotation_drive_gain_scale` parameter is removed. The legacy direct
rotation exponent parameter remains unchanged on its separate path.

This is a tuned load-dependent gain, not identified physical friction.
Angular D uses the same ALPHA factor as P, preserving the reference P/D ratio:
ALPHA 3 keeps D=0.05; ALPHA 7 uses D=0.08333. YZ PD, ordinary grasp,
goal/timeout and force/torque caps are unchanged. The nominal 5F stationary 15-degree full-reference moment is
0.524 Nm at ALPHA 3 and 0.873 Nm at ALPHA 7 before fit/force/torque limits,
assuming all five leverages exceed the minimum radius. If Rotation budget is
exhausted, gain cannot create headroom. Restart only the controller; physical
performance and overshoot remain unverified.


### Redistribute rotation when a joint restricts one direction

Pose-6 manual 5F first tries the original balanced minimum-norm rotation field.
Only when torque budgeting scales it down, a single weighted allocation is
tried. Each finger weight comes from its available signed joint-torque fraction
(squared, floored at 0.05), so all five contacts remain involved. Weighted
centering/inertia preserve zero net rotation force and the requested axial
moment. Ordinary grasp and YZ hold requests are untouched, and the same force/
joint-torque bounds are reapplied. The candidate is accepted only if delivered
axial moment improves. This is a bounded heuristic allocation, not an optimal
contact planner; it never raises actuator limits.

The fallback is disabled during braking and rejects a force field that would
make angular D add energy under the observed FK velocities. Already-feasible
commands retain their original forces, preserving the working direction.
Status/log marks `ROT_REDISTRIBUTED F5` when finger 5's rotation contribution
has been reduced (its grasp remains). The marker persists until the next
rotation command. Model-only initial-pose checks at ALPHA 7 under the prior higher drive improved
positive budget from about 21% to 97%, with pinky J1 below its 0.5 Nm bound; negative
rotation stayed unchanged. Physical contact/rolling behavior is unverified.
Restart controller and refresh UI; no ROS schema/rosbridge change is required.


High-ALPHA angular damping now follows the same load gain as angular P, during
both rotating and controlled braking. This follows a high-ALPHA FK overshoot /
brake-timeout report; actual object overshoot was not visually confirmed.
Initial zero-speed drive is unchanged, and ALPHA <=3 retains its original PD
profile. P is still latched off during braking and the existing damping-power
checks and brake timeout remain. No position integral is added. Physical
performance and contact/rolling-estimator accuracy still need validation.
