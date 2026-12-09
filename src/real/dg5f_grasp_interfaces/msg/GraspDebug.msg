# All positions and Cartesian forces use header.frame_id.
# Arrays indexed by finger_ids always have matching lengths.
std_msgs/Header header

uint8[] finger_ids
uint8[] active_finger_ids
geometry_msgs/Point[] fingertip_positions

# Cached 5F virtual-contact slope used for the next blind regrasp X IK.
bool surface_feedback_valid
bool surface_feedback_final_valid
# Final mean virtual-contact snapshot for the pose-6 pre-middle estimation gate.
uint64 surface_feedback_snapshot_id
geometry_msgs/Point[] surface_feedback_contact_points
float64 surface_feedback_slope
float64 surface_feedback_offset_m
float64[] surface_feedback_applied_m
bool[] surface_feedback_applied_valid
string surface_feedback_ik_status

geometry_msgs/Point geometric_centroid
geometry_msgs/Point virtual_centroid

# Relative rotation about the configured palm-normal axis. The current angle
# is estimated from the fingertip contact constellation, not an object sensor.
# The command-time thumb position is the pivot. Thumb rotation force is zero;
# non-thumb fingers use normalized Cartesian PD target tracking.
geometry_msgs/Point relative_rotation_start_centroid
geometry_msgs/Point relative_rotation_pivot
geometry_msgs/Vector3 relative_rotation_axis
float64 relative_rotation_target_rad
float64 relative_rotation_current_rad
float64 relative_rotation_error_rad
float64 relative_rotation_angular_velocity
float64 relative_rotation_command_moment
# Pose-6 5F point registration diagnostics. RMS is centered 3-D mismatch in meters.
bool rotation_pointcloud_valid
bool rotation_pair_angle_valid
float64 rotation_pair_angle_rad
float64 rotation_fit_rms_m
float64 rotation_fit_drive_scale
# Pose-6 persistent hand-frame grasp-centroid position reference (not object COM).
bool grasp_position_reference_valid
bool grasp_position_hold_active
geometry_msgs/Point grasp_position_reference
geometry_msgs/Vector3 grasp_position_error
geometry_msgs/Vector3 grasp_position_force
float64 grasp_position_rotation_scale
string grasp_position_status
string relative_rotation_phase
string relative_rotation_control_mode

# Relative task-space centroid target diagnostics in header.frame_id.
geometry_msgs/Point relative_translation_start_centroid
geometry_msgs/Point relative_translation_target_centroid
geometry_msgs/Vector3 relative_translation_delta
geometry_msgs/Vector3 relative_translation_error
geometry_msgs/Vector3 relative_translation_centroid_velocity
geometry_msgs/Vector3 relative_translation_command_force
float64 relative_translation_force_scale
string relative_translation_phase
string relative_translation_control_mode
float64[] relative_translation_position_torques

# Inactive-finger adjacent-joint following diagnostics.
# Arrays use fixed finger order 1..5.
float64[] inactive_collision_avoidance_offsets_rad
bool[] inactive_collision_avoidance_active

float64[] alpha

geometry_msgs/Vector3[] grasp_forces
geometry_msgs/Vector3[] translation_forces
geometry_msgs/Vector3[] rotation_forces
geometry_msgs/Vector3[] collision_forces
# Cartesian policy force sum. During relative rotation this is Fg,i + Fr,i.
geometry_msgs/Vector3[] total_forces

# Controller torque excludes gravity/friction compensation. Commanded effort
# is the final actuator command after compensation and command limiting.
# Translation torque is the difference between the combined Cartesian
# grasp/translation command and the ordinary grasp torque after clipping.
float64[] translation_torques
float64[] controller_torques
float64[] commanded_efforts

int32 grasp_type
int32 pose_type
bool teaching_mode
string controller_state
string controller_phase
