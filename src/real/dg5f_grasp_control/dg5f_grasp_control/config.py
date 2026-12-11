from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimeConfig:
    hand_side: str = "left"
    start_teaching_mode: bool = False
    joint_state_topic: str = "/dg5f_s_left/joint_states"
    tactile_topic: str = ""
    effort_topic: str = "/dg5f_s_left/effort_controller/commands"
    command_topic: str = "/grasp_type"
    pose_topic: str = "/pose_type"
    alpha1_topic: str = "/dg5f_grasp_control/alpha1_cmd"
    relative_translation_topic: str = "/dg5f_grasp_control/relative_translation_cmd"
    relative_rotation_deg_topic: str = "/dg5f_grasp_control/relative_rotation_deg_cmd"
    continuous_rotation_topic: str = "/dg5f_grasp_control/continuous_rotation_cmd"
    rotation_matrix_topic: str = "/dg5f_grasp_control/rotation_matrix_cmd"
    teaching_mode_topic: str = "/dg5f_grasp_control/teaching_mode"
    compensation_mode_topic: str = "/dg5f_grasp_control/compensation_mode"
    debug_topic: str = "/dg5f_grasp_control/debug"
    debug_frame_id: str = "link_base"
    debug_publish_hz: float = 20.0
    dt: float = 0.005
    hand_limit: float = 7.5
    log_dt: float = 0.25
    surface_feedback_enabled: bool = True
    surface_feedback_target_slope: float = 0.0
    surface_feedback_positive_mm: float = 15.0
    surface_feedback_negative_mm: float = 17.0
    surface_feedback_pose2_positive_mm: float = 10.0
    surface_feedback_pose2_negative_mm: float = 20.0
    surface_feedback_max_offset_m: float = 0.004
    surface_feedback_sample_sec: float = 0.05

    use_finger_count: int = 0

    pose_kp: float = 0.285
    pose_kd: float = 0.05
    pose_pd_limit: float = 0.25
    pre_rotation_pose_kp: float = 0.60
    pre_rotation_pose_kd: float = 0.085
    pre_rotation_pose_pd_limit: float = 0.50
    pre_rotation_pinky_j1_kp: float = 1.00
    pre_rotation_pinky_j1_kd: float = 0.09
    pre_rotation_pinky_j1_tau_limit: float = 0.60
    blind_grasp_pre_rotation_pose_kp: float = 1.0
    blind_grasp_pre_rotation_pose_kd: float = 5.0

    continuous_rotation_release_deg: float = 15.0
    continuous_rotation_index_ring_release_deg: float = 20.0
    continuous_rotation_ring_j2_release_deg: float = 30.0
    continuous_rotation_thumb_j2_release_deg: float = 20.0
    continuous_rotation_release_sec: float = 0.18
    continuous_rotation_move_sec: float = 0.28
    blind_rotation_grasp_settle_sec: float = 0.50
    blind_pinky_regrasp_sec: float = 0.50
    blind_motion_min_sec: float = 0.08
    blind_motion_stable_sec: float = 0.08
    blind_joint_velocity_threshold_rad_s: float = 0.05
    blind_regrasp_speed_drop_ratio: float = 0.80
    blind_pre_estimate_speed_drop_ratio: float = 0.95
    blind_finger_release_deg: float = 8.0
    blind_middle_release_deg: float = 2.0
    blind_forward_middle_j3_release_deg: float = 5.0
    blind_pinky_release_deg: float = 7.0
    blind_finger_j1_release_deg: float = 19.0
    blind_thumb_j1_target_rad: float = 0.1168
    blind_thumb_j2_target_rad: float = -1.6596
    blind_thumb_j3_target_rad: float = -0.1108
    blind_thumb_j4_target_rad: float = 0.9184
    blind_thumb_missed_down_j1_target_rad: float = 0.0799
    blind_thumb_missed_down_j2_target_rad: float = -1.6336
    blind_thumb_missed_down_j3_target_rad: float = 0.2443
    blind_thumb_missed_down_j4_target_rad: float = 0.2649
    blind_reverse_thumb_missed_down_j1_target_rad: float = 0.3368
    blind_reverse_thumb_missed_down_j2_target_rad: float = -1.3441
    blind_reverse_thumb_missed_down_j3_target_rad: float = 0.2843
    blind_reverse_thumb_missed_down_j4_target_rad: float = 0.2733
    blind_reverse_thumb_j1_target_rad: float = 0.3238
    blind_reverse_thumb_j2_target_rad: float = -1.3102
    blind_reverse_thumb_j3_target_rad: float = -0.1991
    blind_reverse_thumb_j4_target_rad: float = 0.8927
    blind_reverse_pinky_release_deg: float = 8.0

    fric_scale: float = 0.7
    fric_tanh_k: float = 20.0
    fric_limit: float = 0.5
    qdot_alpha: float = 0.5

    alpha1: float = 3.0
    groped_tau_limit: float = 3.0
    groped_force_direction_sign: float = 1.0
    thumb_centroid_bias: float = 0.5
    # Maximum alpha/alpha1 ratio accepted by the regular-grasp proportional
    # distribution and its four/five-contact force-balance correction.
    rotation_force_balance_max_alpha_ratio: float = 10.0
    # On a regular-grasp balance failure, fade the most recent valid bounded
    # Cartesian command to zero instead of switching to the legacy policy.
    force_balance_error_ramp_sec: float = 0.5
    relative_translation_max_m: float = 0.020
    # Per-fingertip Cartesian PD force added to the ordinary grasp force.
    relative_translation_kp: float = 600.0
    relative_translation_kd: float = 6.0
    relative_translation_reference_ramp_sec: float = 0.7
    # Hard limits for the Cartesian translation force calculation.
    relative_translation_force_limit: float = 8.50
    relative_translation_per_finger_force_limit: float = 5.50
    relative_translation_velocity_alpha: float = 0.20
    relative_translation_position_tolerance_m: float = 0.0005
    relative_translation_velocity_tolerance_mps: float = 0.003
    relative_translation_settle_sec: float = 0.20
    relative_translation_timeout_sec: float = 3.0
    jacobian_eps: float = 1e-6

    min_tip_distance: float = 0.018
    collision_repel_gain: float = 100.0
    collision_repel_limit: float = 0.8

    # Adjacent-joint following for fingers that are inactive in a regular
    # grasp. Index/middle/ring use joint 1; pinky uses joint 2.
    inactive_collision_avoidance_enable: bool = True
    inactive_collision_joint_match_tolerance_rad: float = 0.0349066
    inactive_collision_joint_release_margin_rad: float = 0.0349066
    inactive_collision_pd_kp: float = 0.5
    inactive_collision_pd_kd: float = 0.10
    inactive_collision_pd_limit: float = 0.25
    inactive_collision_joint_limit_margin_rad: float = 0.03

    # Closed-loop relative rotation for regular grasp types 1..5.  At command
    # time C0 and every Pi,0 are frozen.  The controller tracks
    # Pi,d=C0+R(theta_ref)(Pi,0-C0) with a normalized Cartesian position
    # force, adds the ordinary grasp force, and maps the result through each
    # J.T.  Explicit D gain defaults to zero because the real transmission and
    # joint friction already provide substantial physical damping.
    # No centroid/null-space controller is used in this rotation path.
    relative_rotation_reference_ramp_sec: float = 0.5
    relative_rotation_position_kp: float = 24.0
    relative_rotation_position_kd: float = 0.0
    relative_rotation_alpha1_reference: float = 3.0
    relative_rotation_alpha1_double_gain_scale: float = 1.67
    relative_rotation_negative_direction_gain_scale: float = 1.2
    relative_rotation_positive_direction_damping_scale: float = 1.0
    relative_rotation_position_error_limit_m: float = 0.025
    relative_rotation_position_tolerance_m: float = 0.002
    relative_rotation_force_limit: float = 10.00
    relative_rotation_radius_min: float = 0.015
    relative_rotation_velocity_alpha: float = 0.20
    relative_rotation_timeout_sec: float = 1.0

    # 2F..5F thumb-pair UV angle feedback; prefer middle, fall back to index.
    ellipse_rotation_kp: float = 0.4
    ellipse_rotation_kd: float = 0.05
    pose2_rotation_alpha_gain_slope: float = 0.5  # extra P only above reference ALPHA
    # Pose 6: startup assistance fades on detected forward motion, with a travel cap.
    pose2_rotation_startup_min_deg: float = 5.0
    pose2_rotation_startup_reference_deg: float = 15.0  # 0 disables assistance
    pose2_rotation_startup_fade_deg: float = 1.0  # fallback travel cap
    pose2_rotation_startup_speed_deg_s: float = 2.0
    pose2_rotation_startup_detect_sec: float = 0.01
    pose2_rotation_startup_fade_sec: float = 0.03
    ellipse_rotation_tolerance_deg: float = 1.0
    ellipse_rotation_max_deg: float = 45.0
    ellipse_rotation_fit_period_sec: float = 0.05
    pose2_rotation_velocity_filter_sec: float = 0.02
    pose2_rotation_angle_period_sec: float = 0.01
    pose2_rotation_hold_fade_sec: float = 0.15
    pose2_position_reference_settle_sec: float = 0.2
    pose2_yz_joint_kp: float = 1.2  # Nm/rad, independent of ordinary pose PD
    pose2_yz_joint_kd: float = 0.05  # Nm s/rad, YZ hold only
    pose2_yz_offset_limit_m: float = 0.008  # current PD error cap; not accumulated
    pose2_yz_ik_damping: float = 0.003  # m/rad
    pose2_yz_joint_tau_limit: float = 0.14  # added Nm per joint
    pose2_yz_joint_step_limit_deg: float = 10.0
    pose2_rotation_stop_speed_deg_s: float = 2.0
    pose2_rotation_stop_stable_sec: float = 0.05
    pose2_rotation_brake_timeout_sec: float = 0.5
    pose2_rotation_fit_good_rms_m: float = 0.002
    pose2_rotation_fit_bad_rms_m: float = 0.005
    ellipse_rotation_observation_sec: float = 1.5
    ellipse_rotation_center_kp: float = 180.0  # N/m, FK centroid position reference
    ellipse_rotation_center_kd: float = 2.0  # N s/m
    ellipse_rotation_center_force_limit: float = 8.4  # net N


    rotation_palm_normal_x: float = -1.0
    rotation_palm_normal_y: float = 0.0
    rotation_palm_normal_z: float = 0.0

    # grasp_type=7: World -Z floor contact followed by thumb/index pinch hold.
    card_floor_force_n: float = 3.0
    card_floor_hold_force_n: float = 3.0
    card_pinch_force_n: float = 4.0
    card_index_tip_target_deg: float = 80.0
    card_index_tip_kp: float = 1.0
    card_index_tip_kd: float = 0.1
    card_index_tip_tau_limit: float = 0.50
    card_index_tip_return_deg: float = 0.0
    card_index_tip_tolerance_deg: float = 3.0
    card_index_tip_stable_sec: float = 0.10
    card_tip_stall_threshold_m: float = 0.0002
    card_floor_stall_sec: float = 0.20
    card_pinch_stall_sec: float = 0.10
    card_post_pinch_delay_sec: float = 2.0
    card_thumb_j1_hold_kp: float = 0.60
    card_thumb_j1_hold_kd: float = 0.10
    card_thumb_j1_hold_tau_limit: float = 0.40
    card_floor_timeout_sec: float = 2.0
    card_pinch_timeout_sec: float = 1.0
    card_joint_state_timeout_sec: float = 0.10

    # grasp_type=6: enveloping grasp mode
    # - Time-only joint-stage sequence:
    #   1) index/middle/ring J2 + pinky J3
    #   2) index/middle/ring J3 + pinky J4 + thumb J3
    #   3) index/middle/ring J4 + thumb J4
    # - Previous alpha1*0.25 was too strong on hardware, so the default is reduced.
    envelop_tau_scale: float = 0.10
    envelop_joint_delay: float = 0.20
    envelop_non_thumb_tau_sign: float = 1.0
    envelop_thumb_tau_sign: float = -1.0


def load_runtime_config_yaml(path, node_name="grasp_real"):
    """Load RuntimeConfig values from a ROS 2 parameter YAML file.

    Unknown YAML keys are ignored so older/newer config files remain usable.
    """
    from pathlib import Path

    import yaml

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream) or {}

    params = document.get(node_name, {}).get("ros__parameters", {})
    defaults = RuntimeConfig()
    values = {
        name: params.get(name, default)
        for name, default in defaults.__dict__.items()
    }
    return RuntimeConfig(**values)
