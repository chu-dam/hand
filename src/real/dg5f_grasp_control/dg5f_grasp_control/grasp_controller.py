from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional

import numpy as np

from dg5f_grasp_control.config import RuntimeConfig
from dg5f_grasp_control.control_utils import pose_pd
from dg5f_grasp_control.grasp_policy import (
    ALPHA_DISTRIBUTION_LEGACY,
    ALPHA_DISTRIBUTION_THUMB_DISTANCE_PROPORTIONAL,
    BASE_JOINT_TAU_LIMIT,
    GraspPolicy,
    GraspPolicyResult,
    polygon_centroid_3d,
)
from dg5f_grasp_control.hand_model import (
    FINGER_AVOIDANCE_JOINT_LOCAL_INDEX,
    FINGER_JOINT_INDEX,
    GRASP_TAU_SIGN,
    JOINT_COUNT,
    TACTILE_Y_ORIGIN_OFFSET_M,
    get_finger_avoidance_joint_limits,
    selected_fingers,
)
from dg5f_grasp_control.kinematics import (
    tip_jacobian,
    tip_position,
)
from dg5f_grasp_control.poses import (
    RIGHT_HAND_BLIND_GRASP_INITIAL_POSE,
    RIGHT_HAND_BLIND_GRASP_REVERSE_ROTATION_POSE,
    RIGHT_HAND_CONTINUOUS_ROTATION_POSE,
    get_pose_type_targets,
)
from dg5f_grasp_control.ellipse_estimation import fit_ellipse_section, estimate_thumb_pair_rotation, grasp_rotation_frame, allocate_rotation_wrench, allocate_damped_rotation_wrench, prioritize_hold_forces, estimate_planar_cloud_rotation, planar_cloud_angular_velocity
from dg5f_grasp_control.surface_feedback import virtual_contacts, radius_slope, slope_to_offset, regrasp_x_ik, regrasp_j1_release_deg

FINGER_SWITCH_VIA_THREE_DELAY = 0.5
# Offset from the old FK reference point to the old tip interior reference,
# plus the requested 3 mm reduction for the replacement tactile tip.
TACTILE_TIP_CORRECTION_M = {
    1: 0.0059 + 0.0030,
    2: 0.00478 + 0.0030,
    3: 0.0059 + 0.0030,
    4: 0.0059 + 0.0030,
    5: 0.0059 + 0.0030,
}

ENVELOP_FINGER_ORDER = [2, 3, 4, 5]
ENVELOP_FINGER_TORQUE_LOCAL_JOINTS = [1, 2, 3]
ENVELOP_PINKY_TORQUE_LOCAL_JOINTS = [2, 3]
ENVELOP_THUMB_TORQUE_LOCAL_JOINTS = [2, 3]

PINKY_FINGER_ID = 5
INACTIVE_COLLISION_CHAIN = (2, 3, 4, 5)
CARD_THUMB_ID = 1
CARD_INDEX_ID = 2
CONTINUOUS_ROTATION_GROUPS = ((3,), (4, 2), (1,), (5,))
CONTINUOUS_ROTATION_GROUP_NAMES = ("middle", "ring_index", "thumb", "pinky")
CONTINUOUS_ROTATION_RELEASE_JOINTS = {
    1: ((1, -1.0), (2, -1.0)),
    2: ((1, -1.0), (2, 1.0)),
    3: ((1, -1.0), (2, 1.0)),
    4: ((1, -1.0), (2, 1.0)),
    5: ((0, -1.0),),
}
BLIND_RELEASE_PHASE_FINGERS = {
    "blind_middle_release": (3,),
    "blind_index_ring_release": (2, 4),
    "blind_thumb_down": (1, 3, 4),
    "blind_thumb_release": (1, 3, 4),
    "blind_pinky_release": (5,),
    "blind_pose_rotation": (3, 5),
    "blind_pose_alignment": (5,),
}
BLIND_RELEASE_PHASE_GROUP = {
    "blind_middle_release": 0,
    "blind_index_ring_release": 1,
    "blind_thumb_down": 2,
    "blind_thumb_release": 2,
    "blind_pinky_release": 3,
    "blind_pose_rotation": 3,
    "blind_pose_alignment": 3,
}
BLIND_ROTATION_PD_INDICES = np.array([
    *FINGER_JOINT_INDEX[1],
    *FINGER_JOINT_INDEX[2][:3],
    *FINGER_JOINT_INDEX[3][:3],
    *FINGER_JOINT_INDEX[4][:3],
], dtype=int)
BLIND_SEQUENCE_ROTATION_PD_INDICES = np.array([
    *FINGER_JOINT_INDEX[1],
    *FINGER_JOINT_INDEX[2][:3],
    *FINGER_JOINT_INDEX[4][:3],
], dtype=int)
BLIND_SEQUENCE_ALIGNMENT_PD_INDICES = np.arange(16, dtype=int)
TACTILE_FILTER_WINDOW = 5
TACTILE_FILTER_ALPHA = 0.4
TACTILE_GEOMETRY_UPDATE_SEC = 0.02
BLIND_POSE_ROTATION_MIDDLE_KP_SCALE = 0.7
BLIND_RELEASE_JOINT_LIMITS = {
    1: (
        [-0.2792526803, -1.8500490071, -np.pi / 2, -np.pi / 2],
        [0.9250245036, 0.0, np.pi / 2, np.pi / 2],
    ),
    2: (
        [-0.8377580410, 0.0, -np.pi / 2, -np.pi / 2],
        [0.2617993878, 2.1991148575, np.pi / 2, np.pi / 2],
    ),
    3: (
        [-0.5759586532, 0.0, -np.pi / 2, -np.pi / 2],
        [0.7330382858, 2.2689280276, np.pi / 2, np.pi / 2],
    ),
    4: (
        [-0.2094395102, 0.0, -np.pi / 2, -np.pi / 2],
        [0.8377580410, 2.2165681500, np.pi / 2, np.pi / 2],
    ),
    5: (
        [0.0, -0.6457718232, -np.pi / 2, -np.pi / 2],
        [np.pi / 3, np.pi / 2, np.pi / 2, np.pi / 2],
    ),
}




def _copy_finger_vectors(values: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
    return {
        int(finger): np.asarray(vector, dtype=np.float64).copy()
        for finger, vector in values.items()
    }


@dataclass
class ControlOutput:
    tau: np.ndarray
    state: str
    state_elapsed: float
    err: np.ndarray = field(default_factory=lambda: np.zeros(JOINT_COUNT, dtype=np.float64))
    grasp_tau: np.ndarray = field(default_factory=lambda: np.zeros(JOINT_COUNT, dtype=np.float64))
    translation_torques: np.ndarray = field(
        default_factory=lambda: np.zeros(JOINT_COUNT, dtype=np.float64)
    )
    inactive_pd: np.ndarray = field(default_factory=lambda: np.zeros(JOINT_COUNT, dtype=np.float64))
    alpha: Dict[int, float] = field(default_factory=dict)
    cg: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    cv: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    fingertip_positions: Dict[int, np.ndarray] = field(default_factory=dict)
    grasp_forces: Dict[int, np.ndarray] = field(default_factory=dict)
    translation_forces: Dict[int, np.ndarray] = field(default_factory=dict)
    rotation_forces: Dict[int, np.ndarray] = field(default_factory=dict)
    center_hold_forces: Dict[int, np.ndarray] = field(default_factory=dict)
    collision_forces: Dict[int, np.ndarray] = field(default_factory=dict)
    total_forces: Dict[int, np.ndarray] = field(default_factory=dict)
    use_fingers: List[int] = field(default_factory=list)
    active_finger_count: int = 0
    inactive_pd_target: np.ndarray = field(
        default_factory=lambda: np.full(JOINT_COUNT, np.nan, dtype=np.float64)
    )
    inactive_collision_min_clearance_m: float = -1.0
    inactive_collision_avoidance_offsets_rad: np.ndarray = field(
        default_factory=lambda: np.zeros(5, dtype=np.float64)
    )
    inactive_collision_avoidance_active: List[bool] = field(
        default_factory=lambda: [False] * 5
    )
    envelop_info: Dict[str, object] = field(default_factory=dict)
    relative_rotation_phase: str = "idle"
    relative_rotation_target_rad: float = 0.0
    relative_rotation_current_rad: float = 0.0
    relative_rotation_error_rad: float = 0.0
    relative_rotation_angular_velocity: float = 0.0
    relative_rotation_command_moment: float = 0.0
    relative_rotation_axis: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    relative_rotation_pivot: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    relative_rotation_control_mode: str = "idle"
    relative_translation_phase: str = "idle"
    relative_translation_start_centroid: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    relative_translation_target_centroid: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    relative_translation_delta: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    relative_translation_error: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    relative_translation_centroid_velocity: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    relative_translation_command_force: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    relative_translation_torque_target: float = 0.0
    relative_translation_force_scale: float = 0.0
    relative_translation_control_mode: str = "idle"
    relative_translation_dls_sigma_min: float = 0.0
    relative_translation_dls_condition: float = 0.0
    relative_translation_joint_error: np.ndarray = field(
        default_factory=lambda: np.zeros(JOINT_COUNT, dtype=np.float64)
    )
    relative_translation_position_torques: np.ndarray = field(
        default_factory=lambda: np.zeros(JOINT_COUNT, dtype=np.float64)
    )
    relative_translation_nullspace_grasp_torques: np.ndarray = field(
        default_factory=lambda: np.zeros(JOINT_COUNT, dtype=np.float64)
    )
    effective_thumb_centroid_bias: float = 0.0
    relative_rotation_force_balance_blend: float = 0.0


class GraspController:
    """Hardware-independent DG5F grasp state machine and torque controller.

    This class owns the grasp/pose state, finger switching, groped-grasp
    policy, inactive-finger PD, envelop grasp, and Cartesian manipulation.
    It intentionally does not know about ROS, MuJoCo data structures, gravity
    compensation, friction compensation, or effort publishers.
    """

    def __init__(
        self,
        cfg: RuntimeConfig,
        log: Optional[Callable[[str], None]] = print,
    ):
        self.cfg = cfg
        self._log_fn = log
        self.hand_q = np.zeros(JOINT_COUNT, dtype=np.float64)
        self.hand_qdot = np.zeros(JOINT_COUNT, dtype=np.float64)
        self.blind_initial_grasp_q = None
        self.blind_pinky_reference_center = None
        self.blind_reverse_base_q = None
        self.surface_feedback_slope = None
        self.surface_feedback_contact_points = np.empty((0, 3))
        self._surface_latest_contacts = None
        self.surface_feedback_offset_m = 0.
        self.surface_feedback_applied_m = np.zeros(5)
        self.surface_feedback_ik_status = "IDLE"
        self.surface_feedback_final_valid = False
        self.surface_feedback_applied_valid = np.zeros(5, dtype=bool)
        self.surface_feedback_samples = deque(maxlen=5)
        self.surface_feedback_snapshot_id = 0
        self.blind_cached_j1_release_deg = None
        self.blind_measured_j1_release_deg = None
        self.pose_type = 1
        self.pose_type_targets = get_pose_type_targets(cfg.hand_side)
        self.blind_release_pose_targets = {
            finger: self._build_blind_release_pose(finger)
            for finger in range(1, 6)
        }
        self.finger_avoidance_joint_limits = (
            get_finger_avoidance_joint_limits(cfg.hand_side)
        )

        self.pre_grasp_pose_type = 2
        self.state = "NORMAL_POSE"
        self.state_start = 0.0
        self.active_finger_count = 0

        self.deferred_finger_count = None
        self.deferred_finger_count_at = None

        self.inactive_pd_target = np.full(JOINT_COUNT, np.nan, dtype=np.float64)
        self.inactive_collision_avoidance_offsets_rad = np.zeros(
            5,
            dtype=np.float64,
        )
        self.inactive_collision_avoidance_active = [False] * 5
        self.inactive_collision_follow_source = np.zeros(
            5,
            dtype=np.int64,
        )
        self.inactive_collision_follow_offset_rad = np.zeros(
            5,
            dtype=np.float64,
        )
        self.inactive_collision_approach_direction = np.zeros(
            5,
            dtype=np.float64,
        )
        self.inactive_collision_previous_joint_positions = None
        self.inactive_collision_min_clearance_m = -1.0

        self.envelop_hold_pose = None
        self.envelop_started_at = None
        self.envelop_thumb_enabled = False
        self.envelop_thumb_start_at = None
        self.envelop_last_joint_stall_since = None
        self.envelop_last_info = {}

        # Generic grasp types (1..5) already use Cv == Cg and balanced grasp
        # forces. Relative rotation stores the command-time contact geometry
        # and drives non-thumb fingertips around the current thumb pivot.
        self.relative_rotation_phase = "idle"
        self.relative_rotation_target_rad = 0.0
        self.relative_rotation_started_at = None
        self.relative_rotation_pivot = np.zeros(3, dtype=np.float64)
        self.relative_rotation_start_fingertips = {}
        self.relative_rotation_current_rad = 0.0
        self.relative_rotation_error_rad = 0.0
        self.relative_rotation_angular_velocity = 0.0
        self.relative_rotation_command_moment = 0.0
        self.relative_rotation_axis = np.zeros(3, dtype=np.float64)
        self.relative_rotation_last_wrapped_angle = None
        self.relative_rotation_reference_progress = 0.0
        self.rotation_startup_travel_rad = 0.0
        self.rotation_startup_motion_since = None
        self.rotation_startup_fade_started_at = None
        self.rotation_pointcloud_valid = False
        self.rotation_pair_angle_valid = False
        self.rotation_pair_angle_rad = 0.0
        self.rotation_fit_rms_m = 0.0
        self.rotation_fit_drive_scale = 0.0
        self.rotation_velocity_updated_at = None
        self.rotation_raw_angular_velocity = 0.0
        self.rotation_fk_velocities = None
        self.rotation_brake_started_at = None
        self.rotation_brake_stable_since = None
        self.rotation_brake_reason = "rotation_stopped"
        self.rotation_brake_hold_force = np.zeros(3)
        self.rotation_last_hold_force = np.zeros(3)
        self.rotation_ellipse = None
        self.rotation_ellipse_updated_at = None
        self.ellipse_fit_executor = None
        self.ellipse_fit_future = None
        self.ellipse_fit_requested_at = None
        self.ellipse_fit_requested_mean = None
        self.rotation_center_error = np.zeros(3)
        self.rotation_center_velocity = np.zeros(3)
        self.rotation_center_hold_forces = {}
        self.reset_grasp_position_reference()
        self.continuous_rotation_active = False
        self.continuous_rotation_phase = "idle"
        self.continuous_rotation_phase_started_at = None
        self.continuous_rotation_stable_since = None
        self.continuous_rotation_peak_speed = 0.0
        self.continuous_rotation_group_index = 0
        self.continuous_rotation_pose_target = None
        self.joint_rotation_test_active = False
        self.blind_direction_change_pending = False
        self.blind_rotation_direction = 1
        self.blind_pose_rotation_thumb_contact_seen = False
        self.blind_thumb_missed_rotation_count = 0
        self.blind_use_tactile_feedback = False
        self.tactile_geometry_last_update_at = -float("inf")
        self.tactile_contacts = np.zeros((5, 5), dtype=np.float64)
        self.tactile_sample_queues = [
            deque(maxlen=TACTILE_FILTER_WINDOW) for _ in range(5)
        ]
        self.tactile_filtered = [None] * 5
        self.tactile_contact_points = {}
        self.tactile_link_pose_provider = None
        self.tactile_contact_geometry_provider = None
        # Relative translation stores each fingertip position at command time
        # and tracks the translated targets with Cartesian PD forces.
        self.relative_translation_phase = "idle"
        self.relative_translation_start_centroid = np.zeros(3, dtype=np.float64)
        self.relative_translation_target_centroid = np.zeros(3, dtype=np.float64)
        self.relative_translation_delta = np.zeros(3, dtype=np.float64)
        self.relative_translation_error = np.zeros(3, dtype=np.float64)
        self.relative_translation_centroid_velocity = np.zeros(3, dtype=np.float64)
        self.relative_translation_command_force = np.zeros(3, dtype=np.float64)
        self.relative_translation_shape_forces = {}
        self.relative_translation_start_fingertips = {}
        self.relative_translation_target_fingertips = {}
        self.relative_translation_fingertip_velocities = {}
        self.relative_translation_contact_weights = {}
        self.relative_translation_max_axis_fingertip_error = 0.0
        self.relative_translation_reference_progress = 0.0
        self.relative_translation_control_axis_error = 0.0
        self.relative_translation_control_axis_drive_force = 0.0
        self.relative_translation_started_at = None
        self.relative_translation_reached_since = None
        self.regular_force_balance_error_started_at = None
        self.last_regular_policy_result = None
        self.last_regular_policy_fingers = ()

        self.rotation_hand_to_world = np.eye(3, dtype=np.float64)
        self.card_phase = "idle"
        self.card_phase_started_at = None
        self.card_stall_reference_positions = {}
        self.card_stall_since = None
        self.card_stall_max_motion_m = 0.0
        self.card_stable_elapsed_sec = 0.0
        self.card_floor_stall_since = {}
        self.card_floor_stable_elapsed_sec = {}
        self.card_floor_motion_m = {}
        self.card_floor_contact_detected = {}
        self.card_floor_contact_positions = {}
        self.card_thumb_j1_hold_target = None
        self.card_thumb_j1_hold_error_rad = 0.0
        self.card_thumb_j1_hold_tau = 0.0
        self.card_index_flex_hold_target = None
        self.card_index_tip_reached_since = None

        initial_count = cfg.use_finger_count if 1 <= cfg.use_finger_count <= 5 else 1
        self.use_fingers = selected_fingers(initial_count)
        self.policy = GraspPolicy(self.use_fingers, cfg)

    def _log(self, message: str) -> None:
        if self._log_fn is not None:
            self._log_fn(message)

    def update_config(self, cfg: RuntimeConfig) -> None:
        self.cfg = cfg
        self.policy = GraspPolicy(self.use_fingers, cfg)

    def set_alpha1(self, alpha1: float) -> None:
        if alpha1 < 0.0 or not np.isfinite(alpha1):
            raise ValueError("alpha1 must be finite and >= 0")
        self.update_config(replace(self.cfg, alpha1=float(alpha1)))

    def reset_grasp_position_reference(self):
        self.grasp_position_reference = None
        self.grasp_position_error = np.zeros(3)
        self.grasp_position_velocity = np.zeros(3)
        self.grasp_position_force = np.zeros(3)
        self.grasp_position_last_centroid = None
        self.grasp_position_updated_at = None
        self.grasp_position_stable_since = None
        self.grasp_position_hold_active = False
        self.grasp_position_fault = False
        self.grasp_position_status = "WAIT_REFERENCE"
        self.grasp_position_rotation_scale = 1.
        self.grasp_yz_offset = np.zeros(3)
        self.grasp_yz_joint_delta = np.zeros(JOINT_COUNT)
        self.grasp_yz_limit_reason = ""
        self.grasp_yz_offset_limited = False
        self.rotation_min_drive_budget = None
        self.rotation_last_limit_reason = ""
        self.rotation_redistributed_finger = None

    def _capture_grasp_position_reference(self, centroid, now):
        if self.grasp_position_reference is not None:
            return
        centroid = np.asarray(centroid, dtype=float)
        if centroid.shape != (3,) or not np.all(np.isfinite(centroid)):
            return
        self.grasp_position_reference = centroid.copy()
        self.grasp_position_last_centroid = centroid.copy()
        self.grasp_position_updated_at = now
        self._log(f"[GRASP_POSITION] captured FK centroid mm={np.round(1000*centroid, 3).tolist()}")

    def _update_grasp_position_hold(self, tip_positions, now):
        self.grasp_position_force[:] = 0.
        if self.grasp_position_fault:
            return False
        parameters = [self.cfg.pose2_position_reference_settle_sec,
                      self.cfg.pose2_rotation_velocity_filter_sec,
                      self.cfg.ellipse_rotation_center_kp, self.cfg.ellipse_rotation_center_kd,
                      self.cfg.ellipse_rotation_center_force_limit,
                      self.cfg.relative_rotation_position_error_limit_m,
                      self.cfg.pose2_rotation_angle_period_sec]
        if (not np.isfinite(now) or not np.all(np.isfinite(parameters)) or min(parameters) < 0
                or min(parameters[1], parameters[4], parameters[5], parameters[6]) <= 0
                or set(tip_positions) != {1, 2, 3, 4, 5}):
            self.grasp_position_status = "INVALID_GEOMETRY_OR_CONFIG"
            self.grasp_position_fault = True
            return False
        if self.grasp_position_reference is None:
            if np.max(np.abs(self.hand_qdot)) > self.cfg.blind_joint_velocity_threshold_rad_s:
                self.grasp_position_stable_since = None
                self.grasp_position_status = "WAIT_STABLE_5F"
                return False
            if self.grasp_position_stable_since is None:
                self.grasp_position_stable_since = now
            if now-self.grasp_position_stable_since+1e-9 < parameters[0]:
                self.grasp_position_status = "WAIT_STABLE_5F"
                return False
        dt = None if self.grasp_position_updated_at is None else now-self.grasp_position_updated_at
        if dt is not None and dt < 0:
            self.grasp_position_status = "INVALID_TIME"
            self.grasp_position_fault = True
            return False
        if dt is None or dt+1e-9 >= self.cfg.pose2_rotation_angle_period_sec:
            try:
                centroid = polygon_centroid_3d(np.array([tip_positions[i] for i in range(1, 6)]))
            except (ValueError, np.linalg.LinAlgError):
                self.grasp_position_status = "INVALID_GEOMETRY"
                self.grasp_position_fault = True
                return False
            if not np.all(np.isfinite(centroid)):
                self.grasp_position_status = "INVALID_GEOMETRY"
                self.grasp_position_fault = True
                return False
            self._capture_grasp_position_reference(centroid, now)
            if dt is not None and dt > 0 and self.grasp_position_last_centroid is not None:
                alpha = -np.expm1(-dt/parameters[1])
                raw = (centroid-self.grasp_position_last_centroid)/dt
                self.grasp_position_velocity += alpha*(raw-self.grasp_position_velocity)
            self.grasp_position_error = centroid-self.grasp_position_reference
            self.grasp_position_last_centroid = centroid.copy()
            self.grasp_position_updated_at = now
        if np.linalg.norm(self.grasp_position_error[1:]) > parameters[5]:
            self.grasp_position_status = "REFERENCE_LOST"
            self.grasp_position_fault = True
            return False
        self.grasp_position_status = "ACTIVE"
        return True

    def _yz_position_pd_hold(self, jacobians):
        """PD from current YZ error/rate only; no accumulated target or velocity ramp."""
        cfg = self.cfg
        self.grasp_yz_offset_limited = False
        self.grasp_yz_joint_delta[:] = 0.
        parameters = [cfg.pose2_yz_offset_limit_m, cfg.pose2_yz_ik_damping,
                      cfg.pose2_yz_joint_tau_limit, cfg.pose2_yz_joint_kp,
                      cfg.pose2_yz_joint_kd, cfg.pose2_yz_joint_step_limit_deg,
                      cfg.ellipse_rotation_center_force_limit]
        if (not np.all(np.isfinite(parameters)) or min(parameters[:4]) <= 0
                or parameters[4] < 0 or min(parameters[5:]) <= 0
                or not np.all(np.isfinite(jacobians))):
            return None
        correction = -self.grasp_position_error.copy()
        correction[0] = 0.
        self.grasp_yz_offset_limited = np.linalg.norm(correction) > parameters[0]+1e-12
        correction *= min(1., parameters[0]/max(np.linalg.norm(correction), 1e-12))
        velocity_error = -self.grasp_position_velocity.copy()
        velocity_error[0] = 0.
        forces, deltas, rates = [], [], []
        try:
            for jacobian in jacobians:
                yz_jacobian = jacobian[1:, :]
                task = np.linalg.solve(yz_jacobian@yz_jacobian.T+parameters[1]**2*np.eye(2),
                                       np.column_stack((correction[1:], velocity_error[1:])))
                dq, dqdot = (yz_jacobian.T@task).T
                deltas.append(dq)
                rates.append(dqdot)
                # J.T-equivalent joint PD; X motion remains free for regrasp.
                yz_force = parameters[3]*task[:, 0]+parameters[4]*task[:, 1]
                forces.append(np.array([0., yz_force[0], yz_force[1]]))
        except np.linalg.LinAlgError:
            return None
        forces = np.asarray(forces)
        torques = np.einsum("nij,ni->nj", jacobians, forces)
        limits = {
            "IK_STEP": np.deg2rad(parameters[5])/max(np.max(np.abs(deltas)), 1e-12),
            "JOINT_RATE": np.deg2rad(10.)/max(np.max(np.abs(rates)), 1e-12),
            "JOINT_TORQUE": parameters[2]/max(np.max(np.abs(torques)), 1e-12),
            "NET_FORCE": parameters[6]/max(np.linalg.norm(forces.sum(axis=0)), 1e-12),
        }
        reason = min(limits, key=limits.get)
        scale = min(1., limits[reason])
        self.grasp_yz_limit_reason = reason if scale < 1.-1e-9 else ""
        # Retained only for diagnostics; overwritten from current error every call.
        self.grasp_yz_offset = correction
        self.grasp_yz_joint_delta = np.asarray(deltas).reshape(JOINT_COUNT)*scale
        return forces*scale, scale

    def cancel_relative_rotation(self) -> None:
        """Cancel the stored generic relative-rotation request."""

        self.rotation_min_drive_budget = None
        self.rotation_last_limit_reason = ""
        self.rotation_redistributed_finger = None

        self.relative_rotation_phase = "idle"
        self.relative_rotation_target_rad = 0.0
        self.relative_rotation_started_at = None
        self.relative_rotation_pivot[:] = 0.0
        self.relative_rotation_start_fingertips = {}
        self.relative_rotation_current_rad = 0.0
        self.relative_rotation_error_rad = 0.0
        self.relative_rotation_angular_velocity = 0.0
        self.relative_rotation_command_moment = 0.0
        self.relative_rotation_axis[:] = 0.0
        self.relative_rotation_last_wrapped_angle = None
        self.relative_rotation_reference_progress = 0.0
        self.rotation_startup_travel_rad = 0.0
        self.rotation_startup_motion_since = None
        self.rotation_startup_fade_started_at = None
        self.rotation_pointcloud_valid = False
        self.rotation_pair_angle_valid = False
        self.rotation_pair_angle_rad = 0.0
        self.rotation_fit_rms_m = 0.0
        self.rotation_fit_drive_scale = 0.0
        self.rotation_velocity_updated_at = None
        self.rotation_raw_angular_velocity = 0.0
        self.rotation_fk_velocities = None
        self.rotation_brake_started_at = None
        self.rotation_brake_stable_since = None
        self.rotation_brake_reason = "rotation_stopped"
        self.rotation_brake_hold_force = np.zeros(3)
        self.rotation_last_hold_force = np.zeros(3)
        self.rotation_ellipse = None
        self.rotation_ellipse_updated_at = None
        if self.ellipse_fit_future is not None:
            self.ellipse_fit_future.cancel()
        self.ellipse_fit_future = None
        self.ellipse_fit_requested_at = None
        self.ellipse_fit_requested_mean = None
        self.rotation_center_error[:] = 0.
        self.rotation_center_velocity[:] = 0.
        self.rotation_center_hold_forces = {}

    def close(self):
        self.cancel_relative_rotation()
        if self.ellipse_fit_executor is not None:
            self.ellipse_fit_executor.shutdown(wait=False, cancel_futures=True)
            self.ellipse_fit_executor = None

    def set_tactile_contacts(self, contacts) -> None:
        values = np.asarray(contacts, dtype=np.float64)
        if values.shape != (5, 5) or not np.all(np.isfinite(values)):
            return
        if (
            self.continuous_rotation_phase in (
                "blind_pose_rotation",
                "blind_pose_alignment",
            )
            and (
                abs(values[0, 0]) > 1e-6
                or abs(values[0, 1]) > 1e-6
            )
        ):
            self.blind_pose_rotation_thumb_contact_seen = True
        released = BLIND_RELEASE_PHASE_FINGERS.get(
            self.continuous_rotation_phase,
            (),
        )
        for index, sample in enumerate(values):
            finger = index + 1
            if finger in released:
                continue
            if abs(sample[0]) <= 1e-6 and abs(sample[1]) <= 1e-6:
                self._reset_tactile_filters((finger,))
                continue
            samples = self.tactile_sample_queues[index]
            samples.append(sample.copy())
            if len(samples) < TACTILE_FILTER_WINDOW:
                continue
            median = np.median(np.asarray(samples), axis=0)
            previous = self.tactile_filtered[index]
            filtered = (
                median
                if previous is None
                else TACTILE_FILTER_ALPHA * median
                + (1.0 - TACTILE_FILTER_ALPHA) * previous
            )
            self.tactile_filtered[index] = filtered
            self.tactile_contacts[index] = filtered

    def _reset_tactile_filters(self, fingers) -> None:
        for finger in fingers:
            index = int(finger) - 1
            self.tactile_sample_queues[index].clear()
            self.tactile_filtered[index] = None
            self.tactile_contacts[index] = 0.0

    def set_tactile_link_pose_provider(self, provider) -> None:
        self.tactile_link_pose_provider = provider

    def set_tactile_contact_geometry_provider(self, provider) -> None:
        self.tactile_contact_geometry_provider = provider

    def cancel_continuous_rotation(self) -> None:
        self.blind_cached_j1_release_deg = None
        self.blind_measured_j1_release_deg = None
        self.surface_feedback_final_valid = False
        self.surface_feedback_applied_valid[:] = False
        self.surface_feedback_samples.clear()
        self.surface_feedback_slope = None
        self.surface_feedback_contact_points = np.empty((0, 3))
        self._surface_latest_contacts = None
        self.surface_feedback_offset_m = 0.
        self.surface_feedback_applied_m[:] = 0.
        self.surface_feedback_ik_status = "IDLE"
        self.continuous_rotation_active = False
        self.continuous_rotation_phase = "idle"
        self.continuous_rotation_phase_started_at = None
        self.continuous_rotation_stable_since = None
        self.continuous_rotation_group_index = 0
        self.continuous_rotation_pose_target = None
        self.blind_pinky_reference_center = None

    def request_blind_direction_change(self) -> None:
        if self.continuous_rotation_active and self.pose_type in (5, 6):
            self.blind_direction_change_pending = True

    def set_blind_use_tactile_feedback(self, enabled: bool) -> None:
        self.blind_use_tactile_feedback = bool(enabled)
        if not self.blind_use_tactile_feedback:
            self.blind_thumb_missed_rotation_count = 0

    def _blind_motion_ready(
        self,
        now: float,
        fingers,
        timeout: float,
        speed_drop_ratio=None,
    ) -> bool:
        elapsed = float(now) - float(self.continuous_rotation_phase_started_at)
        if elapsed >= float(timeout):
            return True
        indices = np.concatenate([
            np.asarray(FINGER_JOINT_INDEX[finger], dtype=int)
            for finger in fingers
        ])
        speed = float(np.max(np.abs(self.hand_qdot[indices])))
        self.continuous_rotation_peak_speed = max(
            self.continuous_rotation_peak_speed,
            speed,
        )
        velocity_threshold = float(
            self.cfg.blind_joint_velocity_threshold_rad_s
        )
        use_speed_drop = speed_drop_ratio is not None or (
            self.continuous_rotation_phase.endswith("regrasp")
        )
        if use_speed_drop:
            if speed_drop_ratio is None:
                speed_drop_ratio = self.cfg.blind_regrasp_speed_drop_ratio
        if (
            use_speed_drop
            and self.continuous_rotation_peak_speed > velocity_threshold
            and speed <= self.continuous_rotation_peak_speed * (
                1.0 - float(speed_drop_ratio)
            )
        ):
            return elapsed >= float(self.cfg.blind_motion_min_sec)
        stopped = speed <= velocity_threshold
        if not stopped:
            self.continuous_rotation_stable_since = None
            return False
        if self.continuous_rotation_stable_since is None:
            self.continuous_rotation_stable_since = float(now)
        return (
            elapsed >= float(self.cfg.blind_motion_min_sec)
            and float(now) - self.continuous_rotation_stable_since
            >= float(self.cfg.blind_motion_stable_sec)
        )

    def _set_continuous_rotation_phase(self, phase: str, now: float) -> None:
        self.surface_feedback_samples.clear()
        if (
            self.blind_use_tactile_feedback
            and self.continuous_rotation_phase in (
                "blind_pose_rotation",
                "blind_pose_alignment",
            )
            and phase not in ("blind_pose_rotation", "blind_pose_alignment")
        ):
            self.blind_thumb_missed_rotation_count = (
                0
                if self.blind_pose_rotation_thumb_contact_seen
                else self.blind_thumb_missed_rotation_count + 1
            )
        if phase == "blind_pose_rotation":
            self.blind_pose_rotation_thumb_contact_seen = False
        self.continuous_rotation_phase = str(phase)
        self.continuous_rotation_phase_started_at = float(now)
        self.continuous_rotation_stable_since = None
        self.continuous_rotation_peak_speed = 0.0
        self._reset_tactile_filters(BLIND_RELEASE_PHASE_FINGERS.get(phase, ()))
        self._log(f"[CONTINUOUS_ROTATION] phase={phase}")

    def _update_tactile_contact_points(self) -> None:
        if not self.blind_use_tactile_feedback or self.state != "GROPED_GRASP":
            self.tactile_contact_points = {}
            return
        estimate_fingers = tuple(self.use_fingers)
        contact_points = {}
        for finger in estimate_fingers:
            sample = self.tactile_contacts[finger - 1]
            if abs(sample[0]) <= 1e-6 and abs(sample[1]) <= 1e-6:
                continue
            local = np.array(
                [
                    -TACTILE_TIP_CORRECTION_M[finger]
                    + TACTILE_Y_ORIGIN_OFFSET_M
                    + sample[1] * 0.001,
                    0.0,
                    sample[0] * 0.001,
                ],
                dtype=np.float64,
            )
            try:
                geometry = (
                    self.tactile_contact_geometry_provider(
                        self.hand_q,
                        finger,
                        sample[0],
                        sample[1],
                    )
                    if self.tactile_contact_geometry_provider is not None
                    else None
                )
            except Exception:
                geometry = None
            if geometry is not None:
                point, _normal = geometry
                contact_points[finger] = np.asarray(point, dtype=np.float64)
            else:
                try:
                    pose = (
                        self.tactile_link_pose_provider(self.hand_q, finger)
                        if self.tactile_link_pose_provider is not None
                        else None
                    )
                except Exception:
                    pose = None
                if pose is None:
                    continue
                link_position, link_rotation = pose
                contact_points[finger] = link_position + link_rotation @ local
        self.tactile_contact_points = contact_points

    def _build_blind_release_pose(self, finger: int) -> np.ndarray:
        indices = np.asarray(FINGER_JOINT_INDEX[finger], dtype=int)
        target = RIGHT_HAND_BLIND_GRASP_INITIAL_POSE[indices].copy()
        if finger == 1:
            target[:] = [
                self.cfg.blind_thumb_j1_target_rad,
                self.cfg.blind_thumb_j2_target_rad,
                self.cfg.blind_thumb_j3_target_rad,
                self.cfg.blind_thumb_j4_target_rad,
            ]
        elif finger in (2, 3, 4):
            target[0] -= np.deg2rad(
                float(self.cfg.blind_finger_j1_release_deg)
            )
            if finger != 2:
                release_deg = (
                    self.cfg.blind_middle_release_deg
                    if finger == 3
                    else self.cfg.blind_finger_release_deg
                )
                target[1:3] -= np.deg2rad(float(release_deg))
        else:
            target[0] -= np.deg2rad(float(self.cfg.blind_pinky_release_deg))
        return target

    def _blind_release_target(self, finger: int) -> np.ndarray:
        indices = np.asarray(FINGER_JOINT_INDEX[finger], dtype=int)
        target = self.hand_q[indices].copy()
        j1_release_deg = float(self.cfg.blind_finger_j1_release_deg)
        if finger in (2, 3, 4) and self.blind_cached_j1_release_deg is not None:
            j1_release_deg = self.blind_cached_j1_release_deg
        if self.blind_rotation_direction >= 0:
            target[0] -= np.deg2rad(
                0.6 * j1_release_deg if finger == 4 else j1_release_deg
            )
        else:
            target[0] += np.deg2rad(
                0.7 * j1_release_deg if finger == 2 else j1_release_deg
            )
        if finger == 3:
            target[2] -= np.deg2rad(
                float(self.cfg.blind_forward_middle_j3_release_deg)
            )
        elif self.blind_rotation_direction >= 0 and finger == 2:
            target[1] -= np.deg2rad(2.0)
            target[2:4] += np.deg2rad(2.0)
        elif self.blind_rotation_direction >= 0 and finger == 4:
            target[1] -= np.deg2rad(15.0)
            target[2:4] += np.deg2rad(2.0)
        elif self.blind_rotation_direction < 0 and finger == 2:
            target[1] -= np.deg2rad(15.0)
            target[2:4] += np.deg2rad(2.0)
        elif self.blind_rotation_direction < 0 and finger == 4:
            target[1] -= np.deg2rad(2.0)
            target[2:4] += np.deg2rad(2.0)
        return target

    def _blind_thumb_release_target(self, direction=None) -> np.ndarray:
        direction = (
            self.blind_rotation_direction if direction is None else direction
        )
        if direction >= 0:
            target = self.blind_release_pose_targets[1].copy()
        else:
            target = np.array([
                self.cfg.blind_reverse_thumb_j1_target_rad,
                self.cfg.blind_reverse_thumb_j2_target_rad,
                self.cfg.blind_reverse_thumb_j3_target_rad,
                self.cfg.blind_reverse_thumb_j4_target_rad,
            ], dtype=np.float64)
        return target

    def _blind_fk_release_target(self, finger, target):
        offset = self.surface_feedback_offset_m if self.cfg.surface_feedback_enabled else 0.
        if abs(offset) <= 1e-12:
            return np.asarray(target).copy()
        lower, upper = np.asarray(BLIND_RELEASE_JOINT_LIMITS[finger], dtype=float)
        adjusted, applied, status = regrasp_x_ik(self.hand_q, finger, target, offset, lower, upper)
        self.surface_feedback_applied_m[finger-1] = applied
        self.surface_feedback_applied_valid[finger-1] = True
        self.surface_feedback_ik_status = f"finger_{finger}: {status}"
        self._log(f"[SURFACE_X_REGRASP] slope={self.surface_feedback_slope} "
                  f"finger={finger} requested_dx={offset*1000:.3f}mm applied_dx={applied*1000:.3f}mm status={status}")
        return adjusted

    def _start_blind_middle_release(self, now: float) -> None:
        if self.pose_type == 6:
            if set(self.use_fingers) != {1, 2, 3, 4, 5}:
                self.apply_grasp_type(5, now, internal=True)
            self._set_continuous_rotation_phase("blind_surface_estimate", now)
            return
        self._release_blind_middle(now)

    def _release_blind_middle(self, now: float) -> None:
        self.use_fingers = [1, 2, 4, 5]
        self.policy = GraspPolicy(self.use_fingers, self.cfg)
        self.active_finger_count = 4
        self._reset_regular_force_balance_state()
        target = RIGHT_HAND_BLIND_GRASP_INITIAL_POSE.copy()
        middle = np.asarray(FINGER_JOINT_INDEX[3], dtype=int)
        target[middle] = self._blind_release_target(3)
        self.continuous_rotation_pose_target = target
        self._set_continuous_rotation_phase("blind_middle_release", now)

    def _start_blind_index_ring_release(self, now: float) -> None:
        self.use_fingers = [1, 3, 5]
        self.policy = GraspPolicy(self.use_fingers, self.cfg)
        self.active_finger_count = 3
        self._reset_regular_force_balance_state()
        target = RIGHT_HAND_BLIND_GRASP_INITIAL_POSE.copy()
        for finger in (2, 4):
            indices = np.asarray(FINGER_JOINT_INDEX[finger], dtype=int)
            target[indices] = self._blind_release_target(finger)
            limits = BLIND_RELEASE_JOINT_LIMITS[finger]
            target[indices[0]] = np.clip(target[indices[0]], limits[0][0], limits[1][0])
            if not self.blind_use_tactile_feedback and (self.blind_rotation_direction < 0 or self.blind_reverse_base_q is not None):
                target[indices] = self._blind_fk_release_target(finger, target[indices])
        self.continuous_rotation_pose_target = target
        self._set_continuous_rotation_phase("blind_index_ring_release", now)

    def _start_blind_thumb_release(self, now: float) -> None:
        down = self.blind_use_tactile_feedback and self.blind_thumb_missed_rotation_count >= 1
        self.use_fingers = [2, 5]
        self.policy = GraspPolicy(self.use_fingers, self.cfg)
        self.active_finger_count = 2
        self._reset_regular_force_balance_state()
        target = RIGHT_HAND_BLIND_GRASP_INITIAL_POSE.copy()
        thumb = np.asarray(FINGER_JOINT_INDEX[1], dtype=int)
        target[thumb] = self._blind_thumb_release_target()
        if down:
            target[thumb] = (
                [self.cfg.blind_thumb_missed_down_j1_target_rad,
                 self.cfg.blind_thumb_missed_down_j2_target_rad,
                 self.cfg.blind_thumb_missed_down_j3_target_rad,
                 self.cfg.blind_thumb_missed_down_j4_target_rad]
                if self.blind_rotation_direction >= 0 else
                [self.cfg.blind_reverse_thumb_missed_down_j1_target_rad,
                 self.cfg.blind_reverse_thumb_missed_down_j2_target_rad,
                 self.cfg.blind_reverse_thumb_missed_down_j3_target_rad,
                 self.cfg.blind_reverse_thumb_missed_down_j4_target_rad]
            )
        target[thumb[2:4]] = self.hand_q[thumb[2:4]] - np.deg2rad(4.0)
        limits = BLIND_RELEASE_JOINT_LIMITS[1]
        target[thumb[0]] = np.clip(target[thumb[0]], limits[0][0], limits[1][0])
        if not self.blind_use_tactile_feedback and (self.blind_rotation_direction < 0 or self.blind_reverse_base_q is not None):
            target[thumb] = self._blind_fk_release_target(1, target[thumb])
        for finger in (3, 4):
            indices = np.asarray(FINGER_JOINT_INDEX[finger], dtype=int)
            target[indices] = self.hand_q[indices]
        self.continuous_rotation_pose_target = target
        self._set_continuous_rotation_phase(
            "blind_thumb_down" if self.blind_use_tactile_feedback else "blind_thumb_release", now)

    def _capture_blind_pinky_center(self, *, log=True, estimate=False):
        if self.state != "GROPED_GRASP" or set(self.use_fingers) != {1, 2, 3, 4, 5}:
            return
        points = np.array([tip_position(self.hand_q, i) for i in range(1, 6)])
        section = fit_ellipse_section(points)
        self.blind_pinky_reference_center = None if section is None else section.center.copy()
        contacts = None if section is None else virtual_contacts(points, section.center)
        self.blind_measured_j1_release_deg = regrasp_j1_release_deg(
            contacts, None if section is None else section.center, self.cfg.blind_finger_j1_release_deg)
        if self.pose_type == 6 and not estimate:
            if log and not self.surface_feedback_final_valid:
                self.blind_cached_j1_release_deg = self.blind_measured_j1_release_deg
            return None
        self._surface_latest_contacts = contacts
        measured_slope = radius_slope(contacts)
        if log and not self.surface_feedback_final_valid:
            self.blind_cached_j1_release_deg = self.blind_measured_j1_release_deg
            self.surface_feedback_slope = measured_slope
            self.surface_feedback_offset_m = slope_to_offset(measured_slope, self.cfg, self.pose_type)
            self.surface_feedback_applied_m[:] = 0.
            self.surface_feedback_applied_valid[:] = False
            self.surface_feedback_ik_status = "READY" if measured_slope is not None else "NO_VALID_SLOPE"
            self._log(f"[SURFACE_X_CAPTURE] slope={self.surface_feedback_slope} dx={self.surface_feedback_offset_m*1000:.3f}mm")
        return measured_slope

    def _surface_slope_stable(self, now):
        samples = self.surface_feedback_samples
        interval = max(self.cfg.dt, self.cfg.surface_feedback_sample_sec)
        if samples:
            elapsed = now-samples[-1][0]
            if elapsed < 0 or elapsed > max(.15, 3*interval):
                samples.clear()
            elif elapsed+1e-9 < interval:
                return False
        slope = self._capture_blind_pinky_center(log=False, estimate=self.pose_type == 6)
        if (self.state != "GROPED_GRASP" or set(self.use_fingers) != {1, 2, 3, 4, 5}
                or slope is None or not np.isfinite(slope)):
            samples.clear()
            self.surface_feedback_ik_status = "WAIT_VALID_5F_SLOPE"
            return False
        samples.append((float(now), float(slope), self._surface_latest_contacts.copy())
                       if self.pose_type == 6 else (float(now), float(slope)))
        self.surface_feedback_ik_status = f"WAIT_STABLE_5F_{len(samples)}/5"
        if len(samples) < 5:
            return False
        values = np.array([sample[1] for sample in samples])
        mean = float(values.mean())
        if np.max(np.abs(values-mean)) > .006+1e-12:
            return False
        if self.pose_type == 6:
            contacts = np.mean([sample[2] for sample in samples], axis=0)
            # Fit and feedback share the exact final contact snapshot shown by the UI.
            final_slope = radius_slope(contacts)
            if final_slope is None or not np.isfinite(final_slope):
                self.surface_feedback_ik_status = "WAIT_VALID_5F_SNAPSHOT"
                return False
            mean = final_slope
            self.surface_feedback_contact_points = contacts.copy()
            self.surface_feedback_snapshot_id += 1
        self.surface_feedback_slope = mean
        self.surface_feedback_offset_m = slope_to_offset(mean, self.cfg, self.pose_type)
        self.surface_feedback_final_valid = True
        if self.blind_initial_grasp_q is None:
            self.blind_initial_grasp_q = self.hand_q.copy()
        self.blind_cached_j1_release_deg = self.blind_measured_j1_release_deg
        self.surface_feedback_applied_m[:] = 0.
        self.surface_feedback_applied_valid[:] = False
        self.surface_feedback_ik_status = "STABLE_5F"
        self._log(f"[SURFACE_X_STABLE] slope={mean:.6f} samples=5 dx={self.surface_feedback_offset_m*1000:.3f}mm "
                  f"j1_release_deg={self.blind_cached_j1_release_deg}")
        return True

    def _blind_pinky_release_target(self):
        """Release J1 relative to the current grasp; align J2..J4 to Pre-rotation."""
        ids = np.asarray(FINGER_JOINT_INDEX[5], dtype=int)
        target = self.pose_type_targets[5][ids].copy()
        target[0] = self.hand_q[ids[0]]-np.deg2rad(self.cfg.blind_pinky_release_deg)
        if not np.all(np.isfinite(target)):
            return None
        lower, upper = np.asarray(BLIND_RELEASE_JOINT_LIMITS[5], dtype=float)
        return np.clip(target, lower, upper)

    def _start_blind_pinky_release(self, now: float) -> None:
        pinky_target = self._blind_pinky_release_target()
        if pinky_target is None:
            self._log("[PINKY_RELEASE] invalid joint target; returning to 5F grasp")
            self._start_blind_regrasp(3, now)
            self._set_continuous_rotation_phase("blind_pinky_release_error", now)
            return
        self.use_fingers = [1, 2, 3, 4]
        self.policy = GraspPolicy(self.use_fingers, self.cfg)
        self.active_finger_count = 4
        self._reset_regular_force_balance_state()
        target = RIGHT_HAND_BLIND_GRASP_INITIAL_POSE.copy()
        pinky = np.asarray(FINGER_JOINT_INDEX[5], dtype=int)
        target[pinky] = pinky_target
        self.continuous_rotation_pose_target = target
        self._set_continuous_rotation_phase("blind_pinky_release", now)
        self._log(f"[PINKY_RELEASE] joint target deg={np.round(np.rad2deg(pinky_target), 2).tolist()}")

    def _start_blind_pose_rotation(self, now: float) -> None:
        self.use_fingers = [1, 2, 4]
        self.policy = GraspPolicy(self.use_fingers, self.cfg)
        self.active_finger_count = 3
        self._reset_regular_force_balance_state()
        rotation_pose = self._blind_rotation_pose_target()
        self.continuous_rotation_pose_target[:16] = rotation_pose[:16]
        middle = np.asarray(FINGER_JOINT_INDEX[3], dtype=int)
        self.continuous_rotation_pose_target[middle[1:3]] -= np.deg2rad(
            float(self.cfg.blind_middle_release_deg)
        )
        self._set_continuous_rotation_phase("blind_pose_rotation", now)

    def _start_blind_pose_alignment(self, now: float) -> None:
        rotation_pose = self._blind_rotation_pose_target()
        self.continuous_rotation_pose_target[:16] = rotation_pose[:16]
        self._set_continuous_rotation_phase("blind_pose_alignment", now)

    def _blind_rotation_pose_target(self) -> np.ndarray:
        if self.blind_rotation_direction > 0 and self.blind_initial_grasp_q is not None:
            return self.blind_initial_grasp_q.copy()
        if self.blind_rotation_direction < 0 and self.blind_reverse_base_q is not None:
            return self.blind_reverse_base_q.copy()
        return (
            RIGHT_HAND_BLIND_GRASP_INITIAL_POSE.copy()
            if self.blind_rotation_direction > 0
            else RIGHT_HAND_BLIND_GRASP_REVERSE_ROTATION_POSE.copy()
        )

    def _apply_blind_direction_change(self) -> None:
        self.blind_direction_change_pending = False
        self.blind_rotation_direction *= -1
        self._log(
            "[BLIND_ROTATION] direction="
            f"{'forward' if self.blind_rotation_direction > 0 else 'reverse'}"
        )

    def _start_blind_regrasp(self, group: int, now: float) -> None:
        self.apply_grasp_type(5, now, internal=True)
        phase = (
            "blind_middle_regrasp",
            "blind_index_ring_regrasp",
            "blind_thumb_regrasp",
            "blind_pinky_regrasp",
        )[group]
        if group == 3 and self.blind_rotation_direction < 0:
            phase = "blind_reverse_pinky_regrasp"
        self._set_continuous_rotation_phase(phase, now)

    def _advance_blind_rotation(self, completed_group: int, now: float, *, capture=True) -> None:
        if capture:
            self._capture_blind_pinky_center()
        if self.blind_direction_change_pending:
            self._apply_blind_direction_change()
            next_group = completed_group
        else:
            next_group = (completed_group + self.blind_rotation_direction) % 4
        {
            0: self._start_blind_middle_release,
            1: self._start_blind_index_ring_release,
            2: self._start_blind_thumb_release,
            3: self._start_blind_pinky_release,
        }[next_group](now)

    def _start_continuous_release(self, now: float) -> None:
        group = CONTINUOUS_ROTATION_GROUPS[
            self.continuous_rotation_group_index
        ]
        target = self.continuous_rotation_pose_target.copy()
        if group == (5,):
            for finger in range(1, 5):
                indices = np.asarray(FINGER_JOINT_INDEX[finger], dtype=int)
                target[indices] = self.pose_type_targets[self.pose_type][indices]
        elif group == (3,):
            pinky_j1 = int(FINGER_JOINT_INDEX[5][0])
            target[pinky_j1] = self.pose_type_targets[self.pose_type][pinky_j1]
        for finger in group:
            if finger in (2, 3, 4):
                joint_1 = int(FINGER_JOINT_INDEX[finger][0])
                target[joint_1] = RIGHT_HAND_CONTINUOUS_ROTATION_POSE[joint_1]
            release_deg = (
                self.cfg.continuous_rotation_index_ring_release_deg
                if finger in (2, 4)
                else self.cfg.continuous_rotation_release_deg
            )
            for local_joint, direction in CONTINUOUS_ROTATION_RELEASE_JOINTS[finger]:
                joint_release_deg = (
                    self.cfg.continuous_rotation_ring_j2_release_deg
                    if finger == 4 and local_joint == 1
                    else self.cfg.continuous_rotation_thumb_j2_release_deg
                    if finger == 1 and local_joint == 1
                    else release_deg
                )
                release_angle = np.deg2rad(float(joint_release_deg))
                joint = int(FINGER_JOINT_INDEX[finger][local_joint])
                target[joint] += direction * release_angle
        self.continuous_rotation_pose_target = target
        name = CONTINUOUS_ROTATION_GROUP_NAMES[
            self.continuous_rotation_group_index
        ]
        self._set_continuous_rotation_phase(f"continuous_release_{name}", now)

    def _start_continuous_move(self, now: float) -> None:
        group = CONTINUOUS_ROTATION_GROUPS[
            self.continuous_rotation_group_index
        ]
        for finger in group:
            indices = np.asarray(FINGER_JOINT_INDEX[finger], dtype=int)
            self.continuous_rotation_pose_target[indices] = (
                RIGHT_HAND_CONTINUOUS_ROTATION_POSE[indices]
            )
        name = CONTINUOUS_ROTATION_GROUP_NAMES[
            self.continuous_rotation_group_index
        ]
        self._set_continuous_rotation_phase(f"continuous_move_{name}", now)

    def _process_continuous_rotation(self, now: float) -> None:
        if not self.continuous_rotation_active:
            return
        elapsed = float(now) - float(self.continuous_rotation_phase_started_at)
        interrupted_group = BLIND_RELEASE_PHASE_GROUP.get(
            self.continuous_rotation_phase
        )
        if self.blind_direction_change_pending and interrupted_group is not None:
            interrupted_phase = self.continuous_rotation_phase
            self._apply_blind_direction_change()
            if interrupted_phase == "blind_middle_release":
                self._start_blind_middle_release(now)
            elif interrupted_phase == "blind_index_ring_release":
                self._start_blind_index_ring_release(now)
            elif interrupted_phase in ("blind_thumb_down", "blind_thumb_release"):
                self._start_blind_thumb_release(now)
            elif interrupted_phase == "blind_pinky_release":
                self._start_blind_pinky_release(now)
            elif interrupted_phase in (
                "blind_pose_rotation",
                "blind_pose_alignment",
            ):
                self._start_blind_pose_rotation(now)
            else:
                self._start_blind_regrasp(interrupted_group, now)
            return
        if self.continuous_rotation_phase == "blind_surface_estimate":
            if self._blind_motion_ready(now, range(1, 6), self.cfg.blind_rotation_grasp_settle_sec):
                if self._surface_slope_stable(now):
                    if self.blind_direction_change_pending:
                        self._apply_blind_direction_change()
                    self._release_blind_middle(now)
            else:
                self.surface_feedback_samples.clear()
            return
        if self.continuous_rotation_phase == "blind_grasp_settle":
            if self._blind_motion_ready(
                now,
                range(1, 6),
                self.cfg.blind_rotation_grasp_settle_sec,
                self.cfg.blind_pre_estimate_speed_drop_ratio,
            ):
                if self.blind_initial_grasp_q is None:
                    self.blind_initial_grasp_q = self.hand_q.copy()
                self._capture_blind_pinky_center()
                if self.pose_type != 6 and self.surface_feedback_slope is not None:
                    self.surface_feedback_final_valid = True
                if self.blind_direction_change_pending:
                    self._apply_blind_direction_change()
                if self.blind_rotation_direction < 0:
                    self._start_blind_pinky_release(now)
                else:
                    self._start_blind_middle_release(now)
            return
        if self.continuous_rotation_phase == "blind_middle_release":
            if self._blind_motion_ready(
                now, (3,), self.cfg.continuous_rotation_release_sec
            ):
                self._start_blind_regrasp(0, now)
            return
        if self.continuous_rotation_phase == "blind_middle_regrasp":
            if self._blind_motion_ready(
                now,
                (3,),
                self.cfg.continuous_rotation_move_sec,
            ):
                self._advance_blind_rotation(0, now)
            return
        if self.continuous_rotation_phase == "blind_index_ring_release":
            if self._blind_motion_ready(
                now, (2, 4), self.cfg.continuous_rotation_release_sec
            ):
                self._start_blind_regrasp(1, now)
            return
        if self.continuous_rotation_phase == "blind_index_ring_regrasp":
            if self._blind_motion_ready(
                now, (2, 4), self.cfg.continuous_rotation_move_sec
            ):
                self._advance_blind_rotation(1, now)
            return
        if self.continuous_rotation_phase == "blind_thumb_down":
            if self._blind_motion_ready(
                now, (1,), self.cfg.continuous_rotation_release_sec
            ):
                self._start_blind_regrasp(2, now)
            return
        if self.continuous_rotation_phase == "blind_thumb_release":
            if self._blind_motion_ready(
                now, (1,), self.cfg.continuous_rotation_release_sec
            ):
                self._start_blind_regrasp(2, now)
            return
        if self.continuous_rotation_phase == "blind_thumb_regrasp":
            if self._blind_motion_ready(
                now, (1,), self.cfg.continuous_rotation_move_sec
            ):
                if (
                    self.blind_rotation_direction > 0
                    and self.blind_reverse_base_q is None
                ):
                    self.blind_reverse_base_q = self.hand_q.copy()
                self._advance_blind_rotation(2, now)
            return
        if self.continuous_rotation_phase == "blind_pinky_release":
            if self._blind_motion_ready(
                now, (5,), self.cfg.continuous_rotation_release_sec
            ):
                self._start_blind_pose_rotation(now)
            return
        if self.continuous_rotation_phase == "blind_pose_rotation":
            if self._blind_motion_ready(
                now, (1, 2, 3, 4), self.cfg.continuous_rotation_move_sec
            ):
                self._start_blind_pose_alignment(now)
            return
        if self.continuous_rotation_phase == "blind_pose_alignment":
            if self._blind_motion_ready(
                now, (1, 2, 3, 4), self.cfg.continuous_rotation_move_sec
            ):
                self._start_blind_regrasp(3, now)
            return
        if self.continuous_rotation_phase in ("blind_pinky_regrasp", "blind_reverse_pinky_regrasp"):
            regrasp_sec = (self.cfg.blind_pinky_regrasp_sec
                           if self.continuous_rotation_phase == "blind_pinky_regrasp"
                           else self.cfg.continuous_rotation_move_sec)
            if self._blind_motion_ready(now, (3, 5), regrasp_sec,
                                        self.cfg.blind_pre_estimate_speed_drop_ratio
                                        if not self.blind_direction_change_pending else None):
                if self.pose_type == 6:
                    self._advance_blind_rotation(3, now)
                elif self._surface_slope_stable(now):
                    self._advance_blind_rotation(3, now, capture=False)
            else:
                self.surface_feedback_samples.clear()
            return
        if self.continuous_rotation_phase.startswith("continuous_release_"):
            if elapsed >= float(self.cfg.continuous_rotation_release_sec):
                if self.continuous_rotation_group_index == 3:
                    self._advance_continuous_group(now)
                else:
                    self._start_continuous_move(now)
            return
        if self.continuous_rotation_phase.startswith("continuous_move_"):
            if elapsed < float(self.cfg.continuous_rotation_move_sec):
                return
            self._advance_continuous_group(now)
            return

    def _advance_continuous_group(self, now: float) -> None:
        if self.blind_direction_change_pending:
            self._apply_blind_direction_change()
        self.continuous_rotation_group_index = (
            self.continuous_rotation_group_index + self.blind_rotation_direction
        ) % len(CONTINUOUS_ROTATION_GROUPS)
        self._start_continuous_release(now)

    def start_continuous_rotation(self, now: float) -> bool:
        if (self.cfg.hand_side != "right" or self.pose_type not in (5, 6)
                or not (self.state == "PRE_GRASP_POSE" or
                        (self.state == "GROPED_GRASP" and self.active_finger_count == 5))):
            self._log("[CONTINUOUS_ROTATION] ignored: requires right-hand Pre-rotation or Pre-rotation 2")
            return False
        pose_type = self.pose_type
        if self.state == "GROPED_GRASP":
            self.blind_direction_change_pending = False
            self.blind_rotation_direction = 1
            self.blind_reverse_base_q = None
            self.blind_initial_grasp_q = None
            self.blind_pinky_reference_center = None
            self.blind_pose_rotation_thumb_contact_seen = False
            self.blind_thumb_missed_rotation_count = 0
            self.apply_grasp_type(5, now, internal=True)
            self.continuous_rotation_active = True
            self._set_continuous_rotation_phase("blind_grasp_settle", now)
            return True
        self.continuous_rotation_active = True
        self.blind_rotation_direction = 1
        self.blind_direction_change_pending = False
        self.continuous_rotation_group_index = 0
        self.continuous_rotation_pose_target = self.pose_type_targets[pose_type].copy()
        self._start_continuous_release(now)
        return True

    def start_joint_rotation_test(self, now: float) -> bool:
        if self.cfg.hand_side != "right" or self.state != "GROPED_GRASP":
            self._log(
                "[JOINT_ROTATION_TEST] ignored: requires right-hand active grasp"
            )
            return False
        self.cancel_continuous_rotation()
        self.apply_grasp_type(4, now, internal=True)
        self.joint_rotation_test_active = True
        self._log(
            "[JOINT_ROTATION_TEST] started: thumb J1-J4, "
            "index/middle/ring J1-J3 PD; J4 grasp-only"
        )
        return True

    def stop_continuous_rotation(self, now: float) -> None:
        self.cancel_continuous_rotation()
        self._log("[CONTINUOUS_ROTATION] stopped")

    def cancel_relative_translation(self) -> None:
        """Cancel the stored Cartesian fingertip translation target."""

        self.relative_translation_phase = "idle"
        self.relative_translation_start_centroid[:] = 0.0
        self.relative_translation_target_centroid[:] = 0.0
        self.relative_translation_delta[:] = 0.0
        self.relative_translation_error[:] = 0.0
        self.relative_translation_centroid_velocity[:] = 0.0
        self.relative_translation_command_force[:] = 0.0
        self.relative_translation_shape_forces = {}
        self.relative_translation_start_fingertips = {}
        self.relative_translation_target_fingertips = {}
        self.relative_translation_fingertip_velocities = {}
        self.relative_translation_contact_weights = {}
        self.relative_translation_max_axis_fingertip_error = 0.0
        self.relative_translation_reference_progress = 0.0
        self.relative_translation_control_axis_error = 0.0
        self.relative_translation_control_axis_drive_force = 0.0
        self.relative_translation_started_at = None
        self.relative_translation_reached_since = None

    def set_rotation_hand_to_world(self, rotation: np.ndarray) -> None:
        rotation = np.asarray(rotation, dtype=np.float64)
        if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
            raise ValueError("hand-to-world rotation must be a finite 3x3 matrix")
        self.rotation_hand_to_world = rotation.copy()

    def cancel_card_grasp(self) -> None:
        self.card_phase = "idle"
        self.card_phase_started_at = None
        self.card_stall_reference_positions = {}
        self.card_stall_since = None
        self.card_stall_max_motion_m = 0.0
        self.card_stable_elapsed_sec = 0.0
        self.card_floor_stall_since = {}
        self.card_floor_stable_elapsed_sec = {}
        self.card_floor_motion_m = {}
        self.card_floor_contact_detected = {}
        self.card_floor_contact_positions = {}
        self.card_thumb_j1_hold_target = None
        self.card_thumb_j1_hold_error_rad = 0.0
        self.card_thumb_j1_hold_tau = 0.0
        self.card_index_flex_hold_target = None
        self.card_index_tip_reached_since = None

    def _reset_regular_force_balance_state(self) -> None:
        self.regular_force_balance_error_started_at = None
        self.last_regular_policy_result = None
        self.last_regular_policy_fingers = ()

    @staticmethod
    def _scaled_policy_result(
        result: GraspPolicyResult,
        scale: float,
    ) -> GraspPolicyResult:
        scale = float(np.clip(scale, 0.0, 1.0))

        def scaled_vectors(values):
            return {
                int(finger): scale * np.asarray(vector, dtype=np.float64)
                for finger, vector in values.items()
            }

        return replace(
            result,
            tau=scale * np.asarray(result.tau, dtype=np.float64),
            alpha={
                int(finger): scale * float(value)
                for finger, value in result.alpha.items()
            },
            cg=np.asarray(result.cg, dtype=np.float64).copy(),
            cv=np.asarray(result.cg, dtype=np.float64).copy(),
            fingertip_positions=_copy_finger_vectors(
                result.fingertip_positions
            ),
            grasp_forces=scaled_vectors(result.grasp_forces),
            rotation_forces=scaled_vectors(result.rotation_forces),
            center_hold_forces=scaled_vectors(result.center_hold_forces),
            collision_forces=scaled_vectors(result.collision_forces),
            total_forces=scaled_vectors(result.total_forces),
        )

    def _regular_force_balance_fail_closed_result(
        self,
        now: float,
    ) -> GraspPolicyResult:
        start = self.regular_force_balance_error_started_at
        duration = float(self.cfg.force_balance_error_ramp_sec)
        if (
            start is None
            or not np.isfinite(start)
            or not np.isfinite(now)
            or not np.isfinite(duration)
            or duration <= 0.0
        ):
            scale = 0.0
        else:
            scale = float(np.clip(1.0 - (now - start) / duration, 0.0, 1.0))
            if scale <= 1e-12:
                scale = 0.0

        cache_is_usable = (
            self.last_regular_policy_result is not None
            and self.last_regular_policy_fingers == tuple(self.use_fingers)
        )
        if cache_is_usable and scale > 0.0:
            scaled = self._scaled_policy_result(
                self.last_regular_policy_result,
                scale,
            )
            current_geometry = self.policy.calc_zero_grasp_result(self.hand_q)
            return replace(
                scaled,
                tau=self.policy.calc_tau_from_total_forces(
                    self.hand_q,
                    scaled.total_forces,
                ),
                cg=current_geometry.cg.copy(),
                cv=current_geometry.cv.copy(),
                fingertip_positions=_copy_finger_vectors(
                    current_geometry.fingertip_positions
                ),
            )
        return self.policy.calc_zero_grasp_result(self.hand_q)

    def prepare_relative_rotation(
        self,
        angle_rad: float,
        now: float,
        *,
        internal: bool = False,
        ellipse: bool = False,
    ) -> bool:
        """Start closed-loop rotation relative to the contact configuration."""

        angle_rad = float(angle_rad)
        now = float(now)
        if not np.isfinite(angle_rad) or angle_rad == 0.0:
            raise ValueError("relative rotation angle must be finite and non-zero")
        if not np.isfinite(now):
            raise ValueError("now must be finite")
        if self.relative_rotation_phase == "rotation_braking":
            self._log("[RELATIVE_ROTATION] ignored: controlled braking is still active")
            return False
        if self.continuous_rotation_active and not internal:
            self._log(
                "[RELATIVE_ROTATION] ignored: continuous rotation is active"
            )
            return False
        if self.state != "GROPED_GRASP" or self.active_finger_count not in range(1, 6):
            self._log(
                "[RELATIVE_ROTATION] ignored: requires active grasp_type 1..5 "
                f"(state={self.state}, grasp_type={self.active_finger_count})"
            )
            return False
        if self.deferred_finger_count is not None:
            self._log(
                "[RELATIVE_ROTATION] ignored: finger composition transition "
                "is still active"
            )
            return False
        if (
            self.regular_force_balance_error_started_at is not None
            or self.relative_rotation_phase == "force_balance_error"
        ):
            self._log(
                "[RELATIVE_ROTATION] ignored: regular force balance is in "
                "fail-closed state; select the grasp again after checking "
                "the hand geometry"
            )
            return False
        if (
            self.last_regular_policy_result is None
            or self.last_regular_policy_fingers != tuple(self.use_fingers)
        ):
            self._log(
                "[RELATIVE_ROTATION] ignored: waiting for a successful "
                "regular force-balance control cycle"
            )
            return False

        start_fingertips = _copy_finger_vectors(
            self.last_regular_policy_result.fingertip_positions
        )
        if (
            set(start_fingertips) != set(self.use_fingers)
            or 1 not in start_fingertips
        ):
            self._log(
                "[RELATIVE_ROTATION] ignored: contact geometry is incomplete"
            )
            return False
        axis = np.array(
            [
                self.cfg.rotation_palm_normal_x,
                self.cfg.rotation_palm_normal_y,
                self.cfg.rotation_palm_normal_z,
            ],
            dtype=np.float64,
        )
        axis_norm = float(np.linalg.norm(axis))
        if not np.isfinite(axis_norm) or axis_norm <= 1e-12:
            raise ValueError("rotation palm-normal axis must be finite and non-zero")
        axis /= axis_norm

        section = None
        if ellipse:
            if not 2 <= len(start_fingertips) <= 5:
                return False
            maximum = float(self.cfg.ellipse_rotation_max_deg)
            if not np.isfinite(maximum) or not 0 < maximum < 90 or abs(np.degrees(angle_rad)) > maximum:
                raise ValueError("ellipse rotation exceeds the configured angle limit")
            finger_ids = sorted(start_fingertips)
            points = np.array([start_fingertips[i] for i in finger_ids])
            if self.pose_type == 6:
                # Use the same geometric grasp centroid, without an ellipse/contact-shape assumption.
                if len(points) == 5:
                    self._capture_grasp_position_reference(self.last_regular_policy_result.cg, now)
                center = (self.grasp_position_reference if len(points) == 5
                          else self.last_regular_policy_result.cg)
                section = grasp_rotation_frame(points, center, axis)
            else:
                section = (fit_ellipse_section(points) if len(points) == 5 else
                           grasp_rotation_frame(points, self.last_regular_policy_result.cg, axis))
            if section is None:
                self._log("[ELLIPSE_ROTATION] rejected: invalid rotation center/plane")
                return False
            if not (self.pose_type == 6 and len(points) == 5) and estimate_thumb_pair_rotation(points, points, section, finger_ids) is None:
                self._log("[ELLIPSE_ROTATION] rejected: zero thumb-pair UV vector")
                return False
            axis = section.normal

        self.joint_rotation_test_active = False
        self.cancel_relative_translation()
        self.cancel_relative_rotation()
        self.relative_rotation_target_rad = angle_rad
        self.relative_rotation_pivot = start_fingertips[1].copy()
        if section is not None:
            self.rotation_ellipse = section
            self.rotation_ellipse_updated_at = now
            if self.ellipse_fit_executor is None and not (self.pose_type == 6 and len(start_fingertips) == 5):
                self.ellipse_fit_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rotation-angle")
            self.relative_rotation_pivot = section.center.copy()
        self.relative_rotation_start_fingertips = start_fingertips
        self.relative_rotation_current_rad = 0.0
        self.relative_rotation_error_rad = angle_rad
        self.relative_rotation_angular_velocity = 0.0
        self.relative_rotation_command_moment = 0.0
        self.relative_rotation_axis = axis
        self.relative_rotation_last_wrapped_angle = 0.0
        self.relative_rotation_reference_progress = 0.0
        self.rotation_startup_travel_rad = 0.0
        self.rotation_startup_motion_since = None
        self.rotation_startup_fade_started_at = None
        self.rotation_pointcloud_valid = False
        self.rotation_pair_angle_valid = False
        self.rotation_pair_angle_rad = 0.0
        self.rotation_fit_rms_m = 0.0
        self.rotation_fit_drive_scale = 0.0
        self.rotation_velocity_updated_at = now
        self.relative_rotation_phase = "rotating"
        self.relative_rotation_started_at = now
        self._log(
            "[RELATIVE_ROTATION] closed-loop contact rotation started "
            f"target_delta_deg={np.degrees(angle_rad):.3f}, "
            f"axis={np.round(axis, 4).tolist()}"
        )
        return True

    def prepare_relative_translation(self, delta_hand: np.ndarray, now: float) -> bool:
        """Start a relative Cartesian target for every active fingertip."""

        delta_hand = np.asarray(delta_hand, dtype=np.float64)
        now = float(now)
        if delta_hand.shape != (3,) or not np.all(np.isfinite(delta_hand)):
            raise ValueError("relative translation must be a finite 3-vector")
        distance = float(np.linalg.norm(delta_hand))
        maximum = float(self.cfg.relative_translation_max_m)
        if not np.isfinite(maximum) or maximum <= 0.0:
            raise ValueError("relative translation maximum must be finite and > 0")
        if distance <= 0.0 or distance > maximum + 1e-12:
            raise ValueError(
                "relative translation norm must be within "
                f"(0, {maximum:.6f}] m"
            )
        if not np.isfinite(now):
            raise ValueError("now must be finite")
        if self.continuous_rotation_active:
            self._log(
                "[RELATIVE_TRANSLATION] ignored: continuous rotation is active"
            )
            return False
        if self.state != "GROPED_GRASP" or self.active_finger_count not in range(1, 6):
            self._log(
                "[RELATIVE_TRANSLATION] ignored: requires active grasp_type 1..5 "
                f"(state={self.state}, grasp_type={self.active_finger_count})"
            )
            return False
        if self.deferred_finger_count is not None:
            self._log(
                "[RELATIVE_TRANSLATION] ignored: finger composition transition "
                "is still active"
            )
            return False
        if self.regular_force_balance_error_started_at is not None:
            self._log(
                "[RELATIVE_TRANSLATION] ignored: regular force balance is in "
                "fail-closed state"
            )
            return False
        if (
            self.last_regular_policy_result is None
            or self.last_regular_policy_fingers != tuple(self.use_fingers)
        ):
            self._log(
                "[RELATIVE_TRANSLATION] ignored: waiting for a successful "
                "regular force-balance control cycle"
            )
            return False

        start = np.asarray(self.last_regular_policy_result.cg, dtype=np.float64)
        if start.shape != (3,) or not np.all(np.isfinite(start)):
            raise ValueError("current geometric centroid must be a finite 3-vector")

        start_fingertips = {
            int(finger): np.asarray(position, dtype=np.float64).copy()
            for finger, position in (
                self.last_regular_policy_result.fingertip_positions.items()
            )
        }
        if set(start_fingertips) != set(self.use_fingers) or any(
            position.shape != (3,) or not np.all(np.isfinite(position))
            for position in start_fingertips.values()
        ):
            self._log(
                "[RELATIVE_TRANSLATION] ignored: active fingertip geometry "
                "is incomplete or invalid"
            )
            return False
        contact_weights = {
            finger: 1.0 / len(start_fingertips)
            for finger in start_fingertips
        }

        self.cancel_relative_rotation()
        if self.pose_type == 6:
            self.reset_grasp_position_reference()
        self.relative_translation_start_centroid = start.copy()
        self.relative_translation_delta = delta_hand.copy()
        self.relative_translation_target_centroid = start + delta_hand
        self.relative_translation_error = delta_hand.copy()
        self.relative_translation_centroid_velocity[:] = 0.0
        self.relative_translation_command_force[:] = 0.0
        self.relative_translation_shape_forces = {
            finger: np.zeros(3, dtype=np.float64)
            for finger in start_fingertips
        }
        self.relative_translation_start_fingertips = start_fingertips
        self.relative_translation_target_fingertips = {
            finger: position + delta_hand
            for finger, position in start_fingertips.items()
        }
        self.relative_translation_fingertip_velocities = {
            finger: np.zeros(3, dtype=np.float64)
            for finger in start_fingertips
        }
        self.relative_translation_contact_weights = contact_weights
        self.relative_translation_max_axis_fingertip_error = distance
        self.relative_translation_reference_progress = 0.0
        self.relative_translation_control_axis_error = 0.0
        self.relative_translation_control_axis_drive_force = 0.0
        self.relative_translation_started_at = now
        self.relative_translation_reached_since = None
        self.relative_translation_phase = "translating"
        self._log(
            "[RELATIVE_TRANSLATION] Cartesian fingertip target started "
            f"delta_link_base_mm={np.round(1000.0 * delta_hand, 3).tolist()}"
        )
        return True

    def _zero_translation_forces(self, tip_positions):
        return {
            int(finger): np.zeros(3, dtype=np.float64)
            for finger in tip_positions
        }

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return float(np.arctan2(np.sin(angle), np.cos(angle)))

    def _estimate_relative_rotation_angle(
        self,
        tip_positions: Dict[int, np.ndarray],
    ) -> float:
        """Estimate signed contact-constellation rotation about the saved axis."""

        axis = np.asarray(self.relative_rotation_axis, dtype=np.float64)
        weighted_sine = 0.0
        weighted_cosine = 0.0
        usable = 0
        radius_min = max(
            float(self.cfg.relative_rotation_radius_min),
            1e-6,
        )
        current_pivot = tip_positions.get(1)
        if current_pivot is None:
            raise ValueError("thumb pivot is unavailable")
        current_pivot = np.asarray(current_pivot, dtype=np.float64)
        for finger, start_position in self.relative_rotation_start_fingertips.items():
            if finger == 1:
                continue
            current_position = tip_positions.get(finger)
            if current_position is None:
                continue
            start_radius = (
                np.asarray(start_position, dtype=np.float64)
                - self.relative_rotation_pivot
            )
            # Remove any common translation of the thumb pivot when estimating
            # the object/contact-constellation angle.
            current_radius = (
                np.asarray(current_position, dtype=np.float64)
                - current_pivot
            )
            start_planar = start_radius - np.dot(start_radius, axis) * axis
            current_planar = current_radius - np.dot(current_radius, axis) * axis
            start_norm = float(np.linalg.norm(start_planar))
            current_norm = float(np.linalg.norm(current_planar))
            if start_norm < radius_min or current_norm < radius_min:
                continue
            sine = float(
                np.dot(
                    axis,
                    np.cross(start_planar, current_planar),
                )
                / (start_norm * current_norm)
            )
            cosine = float(
                np.dot(start_planar, current_planar)
                / (start_norm * current_norm)
            )
            weight = start_norm * current_norm
            weighted_sine += weight * sine
            weighted_cosine += weight * cosine
            usable += 1

        if usable == 0 or (
            abs(weighted_sine) <= 1e-15
            and abs(weighted_cosine) <= 1e-15
        ):
            raise ValueError("no usable contact radius for angle estimation")
        return float(np.arctan2(weighted_sine, weighted_cosine))

    def _update_5f_rotation_observation(self, tip_positions, now, qdot):
        period = float(self.cfg.pose2_rotation_angle_period_sec)
        filter_sec = float(self.cfg.pose2_rotation_velocity_filter_sec)
        good = float(self.cfg.pose2_rotation_fit_good_rms_m)
        bad = float(self.cfg.pose2_rotation_fit_bad_rms_m)
        if (not np.all(np.isfinite([period, filter_sec, good, bad]))
                or period <= 0 or filter_sec <= 0 or good < 0 or bad <= good):
            return None
        ids = sorted(self.relative_rotation_start_fingertips)
        current = np.array([tip_positions[i] for i in ids])
        qdot = np.asarray(self.hand_qdot if qdot is None else qdot, dtype=float)
        if qdot.shape != (JOINT_COUNT,) or not np.all(np.isfinite(qdot)):
            return None
        velocities = np.array([tip_jacobian(self.hand_q, i, eps=self.cfg.jacobian_eps)
                               @ qdot[np.asarray(FINGER_JOINT_INDEX[i], dtype=int)] for i in ids])
        omega = planar_cloud_angular_velocity(current, velocities, self.rotation_ellipse)
        dt = (self.cfg.dt if self.rotation_velocity_updated_at is None
              else now-self.rotation_velocity_updated_at)
        if omega is None or not np.isfinite(dt) or dt < 0:
            return None
        self.rotation_raw_angular_velocity = omega
        self.rotation_fk_velocities = velocities
        if dt > 0:
            alpha = -np.expm1(-dt/filter_sec)
            self.relative_rotation_angular_velocity += alpha*(omega-self.relative_rotation_angular_velocity)
        self.rotation_velocity_updated_at = now
        sample_dt = now-self.rotation_ellipse_updated_at
        if sample_dt < 0:
            return None
        if self.rotation_pointcloud_valid and sample_dt+1e-9 < period:
            return False
        start = np.array([self.relative_rotation_start_fingertips[i] for i in ids])
        estimate = estimate_planar_cloud_rotation(start, current, self.rotation_ellipse)
        if estimate is None:
            return None
        wrapped, rms = estimate
        step = self._wrap_angle(wrapped-self.relative_rotation_last_wrapped_angle)
        if abs(step) > np.deg2rad(30):
            return None
        self.relative_rotation_current_rad += step
        self.relative_rotation_last_wrapped_angle = wrapped
        self.rotation_pointcloud_valid = True
        self.rotation_fit_rms_m = rms
        self.rotation_fit_drive_scale = float(np.clip((bad-rms)/(bad-good), 0., 1.))
        pair = estimate_thumb_pair_rotation(start, current, self.rotation_ellipse, ids)
        self.rotation_pair_angle_valid = pair is not None and np.isfinite(pair)
        self.rotation_pair_angle_rad = float(pair) if self.rotation_pair_angle_valid else 0.
        # Position control is independent of the angle fit and its RMS gate.
        self.rotation_center_error = self.grasp_position_error.copy()
        self.rotation_center_velocity = self.grasp_position_velocity.copy()
        self.rotation_ellipse_updated_at = now
        self.relative_rotation_error_rad = self.relative_rotation_target_rad-self.relative_rotation_current_rad
        return True

    def _update_ellipse_rotation_observation(self, tip_positions, now, qdot=None):
        """Update angle only: True=new sample, False=waiting, None=invalid."""
        period = float(self.cfg.ellipse_rotation_fit_period_sec)
        if (set(tip_positions) != set(self.relative_rotation_start_fingertips)
                or any(np.shape(p) != (3,) or not np.all(np.isfinite(p)) for p in tip_positions.values())
                or not np.all(np.isfinite([now, period])) or period <= 0):
            return None
        if self.pose_type == 6 and len(self.relative_rotation_start_fingertips) == 5:
            return self._update_5f_rotation_observation(tip_positions, now, qdot)
        updated = False
        if self.ellipse_fit_future is not None and self.ellipse_fit_future.done():
            try:
                current = self.ellipse_fit_future.result()
            except Exception as exc:
                self._log(f"[ELLIPSE_ROTATION] angle observation failed: {exc}")
                current = None
            self.ellipse_fit_future = None
            if current is None or not np.isfinite(current):
                return None
            wrapped = current
            step = self._wrap_angle(wrapped - self.relative_rotation_last_wrapped_angle)
            dt = self.ellipse_fit_requested_at - self.rotation_ellipse_updated_at
            if abs(step) > np.deg2rad(30) or not np.isfinite(dt) or dt <= 0:
                return None
            self.relative_rotation_angular_velocity = step / dt
            self.relative_rotation_current_rad += step
            start_mean = np.mean(list(self.relative_rotation_start_fingertips.values()), axis=0)
            radius = start_mean - self.relative_rotation_pivot
            axis = self.relative_rotation_axis
            angle = self.relative_rotation_current_rad
            expected_mean = (self.relative_rotation_pivot + radius * np.cos(angle)
                             + np.cross(axis, radius) * np.sin(angle)
                             + axis * np.dot(axis, radius) * (1 - np.cos(angle)))
            observed_mean = (self.ellipse_fit_requested_mean if self.ellipse_fit_requested_mean is not None
                             else np.mean(list(tip_positions.values()), axis=0))
            # shortcut: rolling can move the FK reference; true object-center hold needs extra sensing.
            center_error = observed_mean - expected_mean
            alpha = float(self.cfg.relative_rotation_velocity_alpha)
            if not np.isfinite(alpha) or not 0 < alpha <= 1:
                return None
            self.rotation_center_velocity = ((1 - alpha) * self.rotation_center_velocity
                                             + alpha * (center_error - self.rotation_center_error) / dt)
            self.rotation_center_error = center_error
            self.relative_rotation_last_wrapped_angle = wrapped
            self.rotation_ellipse_updated_at = self.ellipse_fit_requested_at
            self.relative_rotation_error_rad = self.relative_rotation_target_rad - self.relative_rotation_current_rad
            updated = True
        if now - self.rotation_ellipse_updated_at > max(0.15, 3 * period):
            return None
        if self.ellipse_fit_future is None and now - self.rotation_ellipse_updated_at >= period:
            self.ellipse_fit_requested_at = now
            finger_ids = sorted(self.relative_rotation_start_fingertips)
            self.ellipse_fit_requested_mean = np.mean([tip_positions[i] for i in finger_ids], axis=0)
            self.ellipse_fit_future = self.ellipse_fit_executor.submit(
                estimate_thumb_pair_rotation,
                np.array([self.relative_rotation_start_fingertips[i] for i in finger_ids]),
                np.array([tip_positions[i] for i in finger_ids]), self.rotation_ellipse, finger_ids,
            )
        return updated

    def _start_rotation_braking(self, reason, now):
        self.relative_rotation_phase = "rotation_braking"
        self.rotation_brake_started_at = now
        self.rotation_brake_stable_since = None
        self.rotation_brake_reason = reason
        self.rotation_brake_hold_force = self.rotation_last_hold_force.copy()

    def _calc_ellipse_rotation_forces(self, tip_positions, now, qdot=None):
        forces = self._zero_translation_forces(tip_positions)
        self.rotation_center_hold_forces = self._zero_translation_forces(tip_positions)
        self.relative_rotation_command_moment = 0.0
        gain = float(self.cfg.ellipse_rotation_kp)
        damping = float(self.cfg.ellipse_rotation_kd)
        tolerance = np.deg2rad(float(self.cfg.ellipse_rotation_tolerance_deg))
        period = float(self.cfg.ellipse_rotation_fit_period_sec)
        timeout = float(self.cfg.relative_rotation_timeout_sec)
        ramp = float(self.cfg.relative_rotation_reference_ramp_sec)
        limit = float(self.cfg.relative_rotation_force_limit)
        radius_min = float(self.cfg.relative_rotation_radius_min)
        center_kp = float(self.cfg.ellipse_rotation_center_kp)
        center_kd = float(self.cfg.ellipse_rotation_center_kd)
        center_limit = float(self.cfg.ellipse_rotation_center_force_limit)
        center_error_limit = float(self.cfg.relative_rotation_position_error_limit_m)
        elapsed = float(now) - self.relative_rotation_started_at
        cloud_mode = self.pose_type == 6 and len(self.relative_rotation_start_fingertips) == 5
        if cloud_mode:
            alpha = float(self.cfg.alpha1)
            reference_alpha = float(self.cfg.relative_rotation_alpha1_reference)
            load_slope = float(self.cfg.pose2_rotation_alpha_gain_slope)
            if (not np.all(np.isfinite([alpha,reference_alpha,load_slope]))
                    or alpha < 0 or reference_alpha <= 0 or load_slope < 0):
                self.relative_rotation_phase = "rotation_error"
                return forces
            # Preserve the reference profile and P/D ratio as high-ALPHA drive increases.
            if alpha > reference_alpha:
                with np.errstate(over="ignore",invalid="ignore"):
                    load_gain = 1.+load_slope*float(np.divide(alpha-reference_alpha,reference_alpha))
                    gain *= load_gain
                    damping *= load_gain
        if (set(tip_positions) != set(self.relative_rotation_start_fingertips)
                or any(np.shape(p) != (3,) or not np.all(np.isfinite(p)) for p in tip_positions.values())
                or not np.all(np.isfinite([now, gain, damping, self.relative_rotation_angular_velocity,
                                           tolerance, period, timeout, ramp, limit, radius_min,
                                           center_kp, center_kd, center_limit, center_error_limit]))
                or min(gain, tolerance, period, timeout, limit, radius_min) <= 0
                or min(center_kp, center_kd) < 0 or min(center_limit, center_error_limit) <= 0
                or damping < 0 or ramp < 0 or elapsed < 0):
            self.relative_rotation_phase = "rotation_error"
            return forces
        if elapsed >= timeout and not cloud_mode:
            self.relative_rotation_phase = "rotation_timeout"
            return forces
        updated = self._update_ellipse_rotation_observation(tip_positions, now, qdot)
        if updated is None:
            self.relative_rotation_phase = "rotation_error"
            return forces
        if (not np.all(np.isfinite([self.rotation_center_error, self.rotation_center_velocity]))
                or np.linalg.norm(self.rotation_center_error[1:] if cloud_mode else self.rotation_center_error) > center_error_limit):
            self.relative_rotation_phase = "rotation_error"
            return forces
        self.relative_rotation_error_rad = self.relative_rotation_target_rad - self.relative_rotation_current_rad
        progress = 1.0 if ramp == 0 else float(np.clip(elapsed / ramp, 0, 1))
        progress = progress * progress * (3 - 2 * progress)
        self.relative_rotation_reference_progress = progress
        braking = False
        hold_fade = damping_fade = 1.
        if cloud_mode:
            hold_sec = float(self.cfg.pose2_rotation_hold_fade_sec)
            stop_speed = np.deg2rad(float(self.cfg.pose2_rotation_stop_speed_deg_s))
            stable_sec = float(self.cfg.pose2_rotation_stop_stable_sec)
            brake_timeout = float(self.cfg.pose2_rotation_brake_timeout_sec)
            if (not np.all(np.isfinite([hold_sec, stop_speed, stable_sec, brake_timeout]))
                    or min(hold_sec, stop_speed, stable_sec) <= 0 or brake_timeout <= hold_sec):
                self.relative_rotation_phase = "rotation_error"
                return forces
            direction = float(np.sign(self.relative_rotation_target_rad))
            remaining = direction*self.relative_rotation_error_rad
            horizon = self.cfg.pose2_rotation_angle_period_sec+self.cfg.pose2_rotation_velocity_filter_sec
            closing_speed = max(0., direction*self.relative_rotation_angular_velocity)
            crossed = remaining <= 0.
            near = abs(self.relative_rotation_error_rad) <= tolerance and self.rotation_fit_drive_scale >= 1.
            anticipated = (direction*self.relative_rotation_current_rad > tolerance
                           and 0. < remaining <= closing_speed*horizon)
            if self.relative_rotation_phase != "rotation_braking":
                if elapsed >= timeout:
                    self._start_rotation_braking("rotation_timeout", now)
                elif self.rotation_fit_drive_scale <= 0.:
                    self._start_rotation_braking("rotation_fit_stopped", now)
                elif near or crossed or anticipated:
                    self._start_rotation_braking("rotation_reached", now)
            braking = self.relative_rotation_phase == "rotation_braking"
            if braking:
                brake_elapsed = now-self.rotation_brake_started_at
                stopped = max(abs(self.relative_rotation_angular_velocity), abs(self.rotation_raw_angular_velocity)) <= stop_speed
                if stopped:
                    if self.rotation_brake_stable_since is None:
                        self.rotation_brake_stable_since = now
                else:
                    self.rotation_brake_stable_since = None
                settled = (self.rotation_brake_stable_since is not None
                           and now-self.rotation_brake_stable_since >= stable_sec)
                if (brake_elapsed >= hold_sec and settled) or brake_elapsed >= brake_timeout:
                    reason = self.rotation_brake_reason if settled else "rotation_brake_timeout"
                    if reason == "rotation_reached" and abs(self.relative_rotation_error_rad) > tolerance:
                        reason = "rotation_stopped"
                    self.relative_rotation_phase = reason
                    self.rotation_last_hold_force[:] = 0.
                    return forces
                hold_fade = 1.-float(np.clip(brake_elapsed/hold_sec, 0., 1.))
                hold_fade = hold_fade*hold_fade*(3.-2.*hold_fade)
                # Bound the brake window and fade its last 20%, including timeout stops.
                damping_fade = float(np.clip((brake_timeout-brake_elapsed)/(.2*brake_timeout), 0., 1.))
        if not cloud_mode and abs(self.relative_rotation_error_rad) <= tolerance:
            self.relative_rotation_phase = "rotation_reached"
            return forces
        if not braking:
            self.relative_rotation_phase = "rotating"
        error = progress * self.relative_rotation_target_rad - self.relative_rotation_current_rad
        control_error = 0. if braking else error
        if self.pose_type == 6 and not braking:
            minimum = np.deg2rad(float(self.cfg.pose2_rotation_startup_min_deg))
            reference = np.deg2rad(float(self.cfg.pose2_rotation_startup_reference_deg))
            fade_travel = np.deg2rad(float(self.cfg.pose2_rotation_startup_fade_deg))
            if (not np.all(np.isfinite([minimum, reference, fade_travel]))
                    or minimum <= 0 or reference < 0 or fade_travel <= 0):
                self.relative_rotation_phase = "rotation_error"
                return forces
            direction = float(np.sign(self.relative_rotation_target_rad))
            self.rotation_startup_travel_rad = max(
                self.rotation_startup_travel_rad, direction*self.relative_rotation_current_rad)
            if minimum-1e-12 <= abs(self.relative_rotation_target_rad) < reference:
                # Never re-arm after motion: boosting again near the target would encourage chatter.
                fade = max(0., 1.-self.rotation_startup_travel_rad/fade_travel)
                if cloud_mode:
                    speed = np.deg2rad(float(self.cfg.pose2_rotation_startup_speed_deg_s))
                    detect_sec = float(self.cfg.pose2_rotation_startup_detect_sec)
                    fade_sec = float(self.cfg.pose2_rotation_startup_fade_sec)
                    if not np.all(np.isfinite([speed, detect_sec, fade_sec])) or min(speed, detect_sec, fade_sec) <= 0:
                        self.relative_rotation_phase = "rotation_error"
                        return forces
                    if self.rotation_startup_fade_started_at is None:
                        moving = (direction*self.rotation_raw_angular_velocity >= speed
                                  and direction*self.relative_rotation_angular_velocity >= speed)
                        if moving:
                            if self.rotation_startup_motion_since is None:
                                self.rotation_startup_motion_since = now
                            if now-self.rotation_startup_motion_since+1e-9 >= detect_sec:
                                self.rotation_startup_fade_started_at = now
                                self._log("[ROTATION_STARTUP] forward FK motion detected; fading assistance")
                        else:
                            self.rotation_startup_motion_since = None
                    if self.rotation_startup_fade_started_at is not None:
                        t = float(np.clip((now-self.rotation_startup_fade_started_at)/fade_sec, 0., 1.))
                        fade = min(fade, 1.-t*t*(3.-2.*t))
                if direction*error > 0:
                    control_error += direction*progress*(reference-abs(self.relative_rotation_target_rad))*fade
        axis, center = self.relative_rotation_axis, self.relative_rotation_pivot
        drive_moment = damping_moment = 0.
        for finger, position in tip_positions.items():
            radius = np.asarray(position) - center
            tangent = np.cross(axis, radius)
            tangent_length = float(np.linalg.norm(tangent))
            if tangent_length <= 1e-6:
                self.relative_rotation_phase = "rotation_error"
                return self._zero_translation_forces(tip_positions)
            lever_arm = tangent_length if self.pose_type == 6 else float(np.linalg.norm(radius))
            if cloud_mode:
                leverage = tangent_length/max(lever_arm, radius_min)
                drive_moment += gain*control_error*leverage
                damping_moment -= damping*self.relative_rotation_angular_velocity*leverage
                continue
            magnitude = (
                (gain * control_error - damping * self.relative_rotation_angular_velocity)
                / max(lever_arm, radius_min)
            )
            forces[finger] = magnitude * tangent / tangent_length
        moment = sum(
            float(np.dot(np.cross(np.asarray(tip_positions[i]) - center, force), axis))
            for i, force in forces.items()
        )
        hold_force = -center_kp * self.rotation_center_error - center_kd * self.rotation_center_velocity
        hold_force *= min(1., center_limit / max(np.linalg.norm(hold_force), 1e-12))
        ids = sorted(tip_positions)
        if cloud_mode:
            drive_moment *= self.rotation_fit_drive_scale
            damping_moment *= damping_fade
            # The persistent centroid loop is allocated separately after rotation.
            hold_force = np.zeros(3)
            allocation = allocate_damped_rotation_wrench(
                [tip_positions[i] for i in ids], self.rotation_fk_velocities, center, axis,
                drive_moment, damping_moment, hold_force, limit)
        else:
            allocation = allocate_rotation_wrench(
                [tip_positions[i] for i in ids], center, axis, moment, hold_force, limit)
        if allocation is None:
            self.relative_rotation_phase = "rotation_error"
            return self._zero_translation_forces(tip_positions)
        rotation, hold = allocation
        forces = {finger: rotation[j] for j, finger in enumerate(ids)}
        self.rotation_center_hold_forces = {finger: hold[j] for j, finger in enumerate(ids)}
        if cloud_mode:
            self.rotation_last_hold_force = hold.sum(axis=0)
        self.relative_rotation_command_moment = sum(
            float(np.dot(np.cross(np.asarray(tip_positions[i]) - center, force + self.rotation_center_hold_forces[i]), axis))
            for i, force in forces.items())
        return forces

    def _prioritize_rotation_wrench(self, base, hold, rotation, points, jacobians, limits):
        result = prioritize_hold_forces(base,hold,rotation,jacobians,limits,self.cfg.relative_rotation_force_limit)
        if (result is None or result[2] >= 1.-1e-9 or self.relative_rotation_phase != "rotating"
                or self.rotation_ellipse is None):
            return result
        axis = self.relative_rotation_axis
        moment_vector = np.cross(points-self.grasp_position_reference,rotation).sum(axis=0)
        moment = float(moment_vector@axis)
        if (abs(moment) < 1e-9 or np.linalg.norm(rotation.sum(axis=0)) > 1e-8
                or np.linalg.norm(moment_vector-moment*axis) > 1e-8):
            return result
        j = np.asarray(jacobians)
        base_tau = np.einsum("nij,ni->nj",j,base+result[1])
        if np.any(np.abs(base_tau) > limits+1e-9):
            return result
        spin_tau = np.einsum("nij,ni->nj",j,rotation)
        weights = np.ones(len(points))
        for i in range(len(points)):
            room = 1.
            for b,d,bound in zip(base_tau[i],spin_tau[i],limits[i]):
                if abs(d) > 1e-12:
                    room = min(room,(bound-b)/d if d > 0 else (-bound-b)/d)
            weights[i] = float(np.clip(max(0.,room)**2,.05,1.))
        if np.all(weights >= 1.-1e-9):
            return result
        candidate = allocate_rotation_wrench(points,self.grasp_position_reference,axis,moment,
                                             np.zeros(3),self.cfg.relative_rotation_force_limit,weights=weights)
        if candidate is None:
            return result
        candidate_moment = np.cross(points-self.grasp_position_reference,candidate[0]).sum(axis=0)
        if (np.linalg.norm(candidate[0].sum(axis=0)) > 1e-8
                or np.linalg.norm(candidate_moment-(candidate_moment@axis)*axis) > 1e-8):
            return result
        # Keep the redistributed D field dissipative under the observed FK motion.
        if abs(self.relative_rotation_angular_velocity) > 1e-9:
            velocities = self.rotation_fk_velocities
            if velocities is None or self.relative_rotation_angular_velocity*moment*np.sum(candidate[0]*velocities) < -1e-12:
                return result
        trial = prioritize_hold_forces(base,hold,candidate[0],j,limits,self.cfg.relative_rotation_force_limit)
        if trial is None:
            return result
        fraction = float(np.cross(points-self.grasp_position_reference,trial[0]).sum(axis=0)@axis)/moment
        if fraction <= result[2]+1e-6:
            return result
        self.rotation_redistributed_finger = int(np.argmin(weights))+1
        return trial[0],trial[1],float(np.clip(fraction,0.,1.)),trial[3]

    def _calc_relative_rotation_forces(self, tip_positions, now, qdot=None, *, base_forces=None):
        eligible = (self.pose_type == 6 and self.state == "GROPED_GRASP"
                    and set(self.use_fingers) == {1, 2, 3, 4, 5}
                    and not self.continuous_rotation_active
                    and self.relative_translation_phase == "idle"
                    and self.regular_force_balance_error_started_at is None)
        self.grasp_position_hold_active = False
        self.grasp_position_rotation_scale = 1.
        if not eligible:
            self.grasp_yz_offset[:] = 0.
            self.grasp_yz_offset_limited = False
            self.grasp_yz_joint_delta[:] = 0.
            self.grasp_position_force[:] = 0.
            self.grasp_position_updated_at = None
            self.grasp_position_last_centroid = None
            self.grasp_position_velocity[:] = 0.
            self.grasp_position_stable_since = None
            if not self.grasp_position_fault:
                self.grasp_position_status = "PAUSED" if self.grasp_position_reference is not None else "WAIT_REFERENCE"
            return self._calc_relative_rotation_forces_base(tip_positions, now, qdot)
        valid = self._update_grasp_position_hold(tip_positions, now)
        rotation = self._calc_relative_rotation_forces_base(tip_positions, now, qdot)
        if self.grasp_position_fault or self.relative_rotation_phase in {"rotation_error", "force_balance_error"}:
            self.grasp_yz_offset[:] = 0.
            self.grasp_yz_offset_limited = False
            self.grasp_yz_joint_delta[:] = 0.
            self.rotation_center_hold_forces = self._zero_translation_forces(tip_positions)
            self.grasp_position_force[:] = 0.
            self.relative_rotation_command_moment = 0.
            if self.grasp_position_fault:
                self.relative_rotation_phase = "rotation_error"
            else:
                self.grasp_position_status = "PAUSED_ROTATION_ERROR"
            return self._zero_translation_forces(tip_positions)
        if not valid:
            return rotation
        ids = sorted(tip_positions)
        points = np.array([tip_positions[i] for i in ids])
        jacobians, limits = [], np.full((5, 4), self.cfg.groped_tau_limit)
        for j, finger in enumerate(ids):
            indices = np.asarray(FINGER_JOINT_INDEX[finger], dtype=int)
            jacobians.append(tip_jacobian(self.hand_q, finger, eps=self.cfg.jacobian_eps)*GRASP_TAU_SIGN[indices])
            for column, index in enumerate(indices):
                if int(index) in BASE_JOINT_TAU_LIMIT:
                    limits[j, column] = min(limits[j, column], BASE_JOINT_TAU_LIMIT[int(index)])
        ik_hold = self._yz_position_pd_hold(np.asarray(jacobians))
        if ik_hold is None:
            self.grasp_position_status = "INVALID_YZ_IK"
            self.grasp_position_fault = True
            self.grasp_position_force[:] = 0.
            self.grasp_yz_offset[:] = 0.
            self.grasp_yz_offset_limited = False
            self.grasp_yz_joint_delta[:] = 0.
            self.relative_rotation_phase = "rotation_error"
            self.relative_rotation_command_moment = 0.
            self.rotation_center_hold_forces = self._zero_translation_forces(tip_positions)
            return self._zero_translation_forces(tip_positions)
        hold_forces, ik_scale = ik_hold
        base = np.array([(base_forces or {}).get(i, np.zeros(3)) for i in ids])
        prioritized = self._prioritize_rotation_wrench(base,hold_forces,np.array([rotation[i] for i in ids]),
                                                      points,jacobians,limits)
        if prioritized is None:
            self.grasp_yz_offset[:] = 0.
            self.grasp_yz_offset_limited = False
            self.grasp_yz_joint_delta[:] = 0.
            self.grasp_position_status = "INVALID_ALLOCATION"
            self.grasp_position_fault = True
            self.grasp_position_force[:] = 0.
            self.relative_rotation_phase = "rotation_error"
            self.relative_rotation_command_moment = 0.
            self.rotation_center_hold_forces = self._zero_translation_forces(tip_positions)
            return self._zero_translation_forces(tip_positions)
        spin, hold, rotation_scale, hold_scale = prioritized
        self.grasp_yz_joint_delta *= hold_scale
        self.grasp_position_rotation_scale = rotation_scale
        self.grasp_position_hold_active = True
        self.grasp_position_force = hold.sum(axis=0)
        self.grasp_position_status = ("LIMITED_GRASP_BUDGET" if hold_scale < 1.-1e-9
                                      else f"LIMITED_{self.grasp_yz_limit_reason}" if ik_scale < 1.-1e-9
                                      else "LIMITED_POSITION_ERROR" if self.grasp_yz_offset_limited
                                      else "ACTIVE")
        if self.relative_rotation_phase == "rotating" and any(np.linalg.norm(f) > 1e-9 for f in rotation.values()):
            reason = ""
            if rotation_scale < 1.-1e-9:
                j_array = np.asarray(jacobians)
                tau = np.einsum("nij,ni->nj",j_array,base+hold+spin)
                raw_spin_tau = np.einsum("nij,ni->nj",j_array,np.array([rotation[i] for i in ids]))
                hits = np.argwhere((np.abs(tau) >= limits-1e-8) & (tau*raw_spin_tau > 1e-12))
                if len(hits):
                    finger_index,joint_column = hits[0]
                    reason = f"joint_{ids[finger_index]}_{joint_column+1}"
                else:
                    reason = "GRASP_BUDGET" if hold_scale < 1.-1e-9 else "FORCE"
                self.grasp_position_status += f" · ROT_LIMIT {reason}"
            if self.rotation_min_drive_budget is None or rotation_scale <= self.rotation_min_drive_budget:
                self.rotation_min_drive_budget = rotation_scale
                self.rotation_last_limit_reason = reason
        elif self.rotation_last_limit_reason:
            self.grasp_position_status += f" · ROT_LAST_LIMIT {self.rotation_last_limit_reason}"
        if self.rotation_redistributed_finger is not None:
            self.grasp_position_status += f" · ROT_REDISTRIBUTED F{self.rotation_redistributed_finger}"
        self.rotation_center_hold_forces = {i:hold[j] for j,i in enumerate(ids)}
        self.relative_rotation_command_moment = float(np.sum(
            np.cross(points-self.grasp_position_reference, spin) @ self.relative_rotation_axis))
        return {i:spin[j] for j,i in enumerate(ids)}

    def _calc_relative_rotation_forces_base(
        self,
        tip_positions: Dict[int, np.ndarray],
        now: float,
        qdot: np.ndarray | None = None,
    ) -> Dict[int, np.ndarray]:
        """Track non-thumb fingertip targets about the thumb pivot."""

        rotation_forces = self._zero_translation_forces(tip_positions)
        self.rotation_center_hold_forces = self._zero_translation_forces(tip_positions)
        self.relative_rotation_command_moment = 0.0
        if self.rotation_ellipse is not None:
            if self.relative_rotation_phase in {"rotating", "rotation_braking"}:
                return self._calc_ellipse_rotation_forces(tip_positions, now, qdot)
            window = float(self.cfg.ellipse_rotation_observation_sec)
            elapsed = float(now) - self.relative_rotation_started_at
            if (self.relative_rotation_phase in {"rotation_reached", "rotation_stopped", "rotation_timeout", "rotation_error", "rotation_fit_stopped", "rotation_brake_timeout"}
                    and np.isfinite(window) and 0 <= elapsed < window):
                self._update_ellipse_rotation_observation(tip_positions, now, qdot)
            elif self.ellipse_fit_future is not None:
                self.ellipse_fit_future.cancel()
                self.ellipse_fit_future = None
            return rotation_forces
        active_phases = {"rotating", "rotation_reached"}
        if self.relative_rotation_phase not in active_phases:
            return rotation_forces

        tip_positions = {
            int(finger): np.asarray(position, dtype=np.float64)
            for finger, position in tip_positions.items()
        }
        qdot = (
            np.zeros(JOINT_COUNT, dtype=np.float64)
            if qdot is None
            else np.asarray(qdot, dtype=np.float64)
        )
        now = float(now)
        expected_fingers = set(self.relative_rotation_start_fingertips)
        if (
            qdot.shape != (JOINT_COUNT,)
            or not np.all(np.isfinite(qdot))
            or not np.isfinite(now)
            or set(tip_positions) != expected_fingers
            or any(
                position.shape != (3,) or not np.all(np.isfinite(position))
                for position in tip_positions.values()
            )
        ):
            self.relative_rotation_phase = "rotation_error"
            self._log("[RELATIVE_ROTATION] stopped: invalid contact geometry/time")
            return rotation_forces

        try:
            wrapped_angle = self._estimate_relative_rotation_angle(tip_positions)
        except ValueError as exc:
            self.relative_rotation_phase = "rotation_error"
            self._log(f"[RELATIVE_ROTATION] stopped: {exc}")
            return rotation_forces

        if self.relative_rotation_last_wrapped_angle is not None:
            previous_wrapped = float(self.relative_rotation_last_wrapped_angle)
            angle_step = self._wrap_angle(wrapped_angle - previous_wrapped)
            self.relative_rotation_current_rad += angle_step
        else:
            self.relative_rotation_current_rad = wrapped_angle

        self.relative_rotation_last_wrapped_angle = wrapped_angle
        self.relative_rotation_error_rad = (
            self.relative_rotation_target_rad
            - self.relative_rotation_current_rad
        )

        elapsed = (
            0.0
            if self.relative_rotation_started_at is None
            else max(0.0, now - float(self.relative_rotation_started_at))
        )
        timeout = float(self.cfg.relative_rotation_timeout_sec)
        if (
            np.isfinite(timeout)
            and timeout > 0.0
            and elapsed >= timeout
        ):
            self.relative_rotation_phase = "rotation_timeout"
            self._log(
                "[RELATIVE_ROTATION] timeout; Cartesian rotation force removed "
                f"error_deg={np.degrees(self.relative_rotation_error_rad):.3f}"
            )
            return rotation_forces

        ramp_sec = max(
            0.0,
            float(self.cfg.relative_rotation_reference_ramp_sec),
        )
        if not np.isfinite(ramp_sec):
            self.relative_rotation_phase = "rotation_error"
            self._log("[RELATIVE_ROTATION] stopped: invalid reference ramp")
            return rotation_forces
        ramp_linear = 1.0 if ramp_sec <= 0.0 else np.clip(
            elapsed / ramp_sec,
            0.0,
            1.0,
        )
        reference_progress = float(
            ramp_linear * ramp_linear * (3.0 - 2.0 * ramp_linear)
        )
        self.relative_rotation_reference_progress = reference_progress
        reference_angle = reference_progress * self.relative_rotation_target_rad
        if ramp_sec > 0.0 and 0.0 < elapsed < ramp_sec:
            ramp_u = elapsed / ramp_sec
            reference_angular_velocity = (
                self.relative_rotation_target_rad
                * (6.0 * ramp_u * (1.0 - ramp_u) / ramp_sec)
            )
        else:
            reference_angular_velocity = 0.0

        alpha1 = float(self.cfg.alpha1)
        alpha1_reference = float(
            self.cfg.relative_rotation_alpha1_reference
        )
        alpha1_double_gain_scale = float(
            self.cfg.relative_rotation_alpha1_double_gain_scale
        )
        negative_direction_gain_scale = float(
            self.cfg.relative_rotation_negative_direction_gain_scale
        )
        positive_direction_damping_scale = float(
            self.cfg.relative_rotation_positive_direction_damping_scale
        )
        if (
            not np.isfinite(alpha1)
            or not np.isfinite(alpha1_reference)
            or not np.isfinite(alpha1_double_gain_scale)
            or not np.isfinite(negative_direction_gain_scale)
            or not np.isfinite(positive_direction_damping_scale)
            or alpha1 < 0.0
            or alpha1_reference <= 0.0
            or alpha1_double_gain_scale <= 1.0
            or negative_direction_gain_scale <= 0.0
            or positive_direction_damping_scale <= 0.0
        ):
            self.relative_rotation_phase = "rotation_error"
            self._log("[RELATIVE_ROTATION] stopped: invalid alpha1 gain scaling")
            return rotation_forces
        gain_exponent = float(np.log2(alpha1_double_gain_scale))
        gain_scale = float(
            np.power(alpha1 / alpha1_reference, gain_exponent)
        )
        if self.relative_rotation_target_rad < 0.0:
            gain_scale *= negative_direction_gain_scale
        position_kp = float(self.cfg.relative_rotation_position_kp) * gain_scale
        position_kd = float(self.cfg.relative_rotation_position_kd) * gain_scale
        if self.relative_rotation_target_rad > 0.0:
            position_kd *= positive_direction_damping_scale
        position_error_limit = float(
            self.cfg.relative_rotation_position_error_limit_m
        )
        position_tolerance = float(
            self.cfg.relative_rotation_position_tolerance_m
        )
        force_limit = float(self.cfg.relative_rotation_force_limit)
        radius_min = float(self.cfg.relative_rotation_radius_min)
        values = (
            position_kp,
            position_kd,
            position_error_limit,
            position_tolerance,
            force_limit,
            radius_min,
        )
        if (
            not all(np.isfinite(value) for value in values)
            or position_kp < 0.0
            or position_kd < 0.0
            or position_error_limit <= 0.0
            or position_tolerance < 0.0
            or force_limit < 0.0
            or radius_min <= 0.0
        ):
            self.relative_rotation_phase = "rotation_error"
            self._log("[RELATIVE_ROTATION] stopped: invalid rotation gains")
            return rotation_forces

        axis = np.asarray(self.relative_rotation_axis, dtype=np.float64)
        start_pivot = self.relative_rotation_pivot
        current_pivot = tip_positions[1]
        fingertip_velocities = {}
        for finger in expected_fingers:
            indices = np.asarray(FINGER_JOINT_INDEX[finger], dtype=int)
            fingertip_velocities[finger] = (
                tip_jacobian(
                    self.hand_q,
                    finger,
                    eps=self.cfg.jacobian_eps,
                )
                @ qdot[indices]
            )
        thumb_velocity = fingertip_velocities[1]
        driven_fingers = [
            finger
            for finger in self.relative_rotation_start_fingertips
            if finger != 1
        ]
        if not driven_fingers:
            self.relative_rotation_phase = "rotation_error"
            self._log("[RELATIVE_ROTATION] stopped: no non-thumb driven finger")
            return rotation_forces
        angular_numerator = 0.0
        angular_denominator = 0.0
        for finger in driven_fingers:
            radius = tip_positions[finger] - current_pivot
            planar_radius = radius - np.dot(radius, axis) * axis
            relative_velocity = fingertip_velocities[finger] - thumb_velocity
            angular_numerator += float(
                np.dot(axis, np.cross(planar_radius, relative_velocity))
            )
            angular_denominator += float(np.dot(planar_radius, planar_radius))
        measured_angular_velocity = (
            angular_numerator / angular_denominator
            if angular_denominator > 1e-12
            else 0.0
        )
        velocity_alpha = float(
            np.clip(self.cfg.relative_rotation_velocity_alpha, 0.0, 1.0)
        )
        self.relative_rotation_angular_velocity = (
            (1.0 - velocity_alpha) * self.relative_rotation_angular_velocity
            + velocity_alpha * measured_angular_velocity
        )
        axis_cross = np.array(
            [
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ],
            dtype=np.float64,
        )
        reference_rotation = (
            np.eye(3, dtype=np.float64)
            + np.sin(reference_angle) * axis_cross
            + (1.0 - np.cos(reference_angle)) * (axis_cross @ axis_cross)
        )
        target_angle = self.relative_rotation_target_rad
        target_rotation = (
            np.eye(3, dtype=np.float64)
            + np.sin(target_angle) * axis_cross
            + (1.0 - np.cos(target_angle)) * (axis_cross @ axis_cross)
        )

        final_errors = {}
        for finger in driven_fingers:
            start_position = self.relative_rotation_start_fingertips[finger]
            start_radius = start_position - start_pivot
            final_target = current_pivot + target_rotation @ start_radius
            final_errors[finger] = final_target - tip_positions[finger]
        maximum_final_error = max(
            (float(np.linalg.norm(error)) for error in final_errors.values()),
            default=float("inf"),
        )

        if (
            self.relative_rotation_phase != "rotation_reached"
            and reference_progress >= 1.0 - 1e-12
            and maximum_final_error <= position_tolerance
        ):
            self.relative_rotation_phase = "rotation_reached"
            self._log(
                "[RELATIVE_ROTATION] target reached; thumb-pivot hold active "
                f"max_tip_error_mm={1000.0 * maximum_final_error:.3f}, "
                f"current_deg="
                f"{np.degrees(self.relative_rotation_current_rad):.3f}"
            )

        # Thumb receives only the ordinary grasp force. Every other active
        # finger tracks a target rotated about the command-time thumb contact.
        rotation_forces[1][:] = 0.0
        for finger in driven_fingers:
            start_position = self.relative_rotation_start_fingertips[finger]
            start_radius = start_position - start_pivot
            rho = float(np.linalg.norm(start_radius))
            target_position = current_pivot + reference_rotation @ start_radius
            target_velocity = (
                thumb_velocity
                + reference_angular_velocity
                * np.cross(axis, reference_rotation @ start_radius)
            )
            position_error = target_position - tip_positions[finger]
            error_norm = float(np.linalg.norm(position_error))
            if error_norm > position_error_limit:
                position_error *= position_error_limit / error_norm

            fingertip_velocity = fingertip_velocities[finger]
            velocity_error = target_velocity - fingertip_velocity
            force = (
                position_kp * position_error
                + position_kd * velocity_error
            ) / max(rho, radius_min)
            force_norm = float(np.linalg.norm(force))
            if force_limit > 0.0 and force_norm > force_limit:
                force *= force_limit / force_norm
            rotation_forces[finger] = force

        self.relative_rotation_command_moment = sum(
            (
                float(
                    np.dot(
                        np.cross(
                            position - current_pivot,
                            rotation_forces[finger],
                        ),
                        axis,
                    )
                )
                for finger, position in tip_positions.items()
            ),
            0.0,
        )

        return rotation_forces

    def _calc_relative_translation_forces(
        self,
        cg: np.ndarray,
        tip_positions: Dict[int, np.ndarray],
        now: float,
        qdot: np.ndarray | None = None,
    ) -> Dict[int, np.ndarray]:
        """Calculate per-fingertip Cartesian PD forces for translation."""

        zero = self._zero_translation_forces(tip_positions)
        self.relative_translation_command_force[:] = 0.0
        self.relative_translation_shape_forces = _copy_finger_vectors(zero)
        self.relative_translation_control_axis_drive_force = 0.0
        active_phases = {"translating", "translation_reached"}
        if self.relative_translation_phase not in active_phases:
            return zero

        cg = np.asarray(cg, dtype=np.float64)
        tip_positions = {
            int(finger): np.asarray(position, dtype=np.float64)
            for finger, position in tip_positions.items()
        }
        qdot = (
            np.zeros(JOINT_COUNT, dtype=np.float64)
            if qdot is None
            else np.asarray(qdot, dtype=np.float64)
        )
        now = float(now)
        expected_fingers = set(self.relative_translation_target_fingertips)
        if (
            cg.shape != (3,)
            or not np.all(np.isfinite(cg))
            or qdot.shape != (JOINT_COUNT,)
            or not np.all(np.isfinite(qdot))
            or not np.isfinite(now)
            or set(tip_positions) != expected_fingers
            or set(self.relative_translation_contact_weights) != expected_fingers
            or any(
                position.shape != (3,) or not np.all(np.isfinite(position))
                for position in tip_positions.values()
            )
        ):
            self.relative_translation_phase = "translation_error"
            self._log(
                "[RELATIVE_TRANSLATION] stopped: invalid centroid/contact geometry/time"
            )
            return zero

        velocity_alpha = float(
            np.clip(self.cfg.relative_translation_velocity_alpha, 0.0, 1.0)
        )
        measured_fingertip_velocities = {}
        for finger in tip_positions:
            indices = np.asarray(FINGER_JOINT_INDEX[finger], dtype=int)
            measured_velocity = (
                tip_jacobian(
                    self.hand_q,
                    finger,
                    eps=self.cfg.jacobian_eps,
                )
                @ qdot[indices]
            )
            measured_fingertip_velocities[finger] = measured_velocity
            previous_velocity = self.relative_translation_fingertip_velocities.get(
                finger,
                np.zeros(3, dtype=np.float64),
            )
            self.relative_translation_fingertip_velocities[finger] = (
                (1.0 - velocity_alpha) * previous_velocity
                + velocity_alpha * measured_velocity
            )
        measured_centroid_velocity = sum(
            (
                float(self.relative_translation_contact_weights[finger])
                * velocity
                for finger, velocity in measured_fingertip_velocities.items()
            ),
            np.zeros(3, dtype=np.float64),
        )
        self.relative_translation_centroid_velocity = (
            (1.0 - velocity_alpha) * self.relative_translation_centroid_velocity
            + velocity_alpha * measured_centroid_velocity
        )
        elapsed = (
            0.0
            if self.relative_translation_started_at is None
            else max(0.0, now - float(self.relative_translation_started_at))
        )
        ramp_sec = max(
            0.0,
            float(self.cfg.relative_translation_reference_ramp_sec),
        )
        if not np.isfinite(ramp_sec):
            self.relative_translation_phase = "translation_error"
            self._log("[RELATIVE_TRANSLATION] stopped: invalid reference ramp")
            return zero
        ramp_linear = 1.0 if ramp_sec <= 0.0 else np.clip(elapsed / ramp_sec, 0.0, 1.0)
        reference_progress = float(
            ramp_linear * ramp_linear * (3.0 - 2.0 * ramp_linear)
        )
        self.relative_translation_reference_progress = reference_progress

        reference_centroid = (
            self.relative_translation_start_centroid
            + reference_progress * self.relative_translation_delta
        )
        control_centroid_error = reference_centroid - cg
        self.relative_translation_error = (
            self.relative_translation_target_centroid - cg
        )
        fingertip_errors = {
            finger: self.relative_translation_target_fingertips[finger] - position
            for finger, position in tip_positions.items()
        }
        control_fingertip_errors = {
            finger: (
                self.relative_translation_start_fingertips[finger]
                + reference_progress * self.relative_translation_delta
                - position
            )
            for finger, position in tip_positions.items()
        }
        translation_distance = float(np.linalg.norm(self.relative_translation_delta))
        if translation_distance <= 1e-12:
            self.relative_translation_phase = "translation_error"
            self._log("[RELATIVE_TRANSLATION] stopped: zero translation direction")
            return zero
        translation_axis = self.relative_translation_delta / translation_distance
        self.relative_translation_max_axis_fingertip_error = max(
            float(np.linalg.norm(error))
            for error in fingertip_errors.values()
        )
        self.relative_translation_control_axis_error = float(
            np.dot(translation_axis, control_centroid_error)
        )

        timeout = float(self.cfg.relative_translation_timeout_sec)
        if (
            self.relative_translation_phase != "translation_reached"
            and np.isfinite(timeout)
            and timeout > 0.0
            and elapsed >= timeout
        ):
            self.relative_translation_phase = "translation_timeout"
            self.relative_translation_reached_since = None
            self._log(
                "[RELATIVE_TRANSLATION] timeout; position control removed "
                f"centroid_error_mm="
                f"{np.round(1000.0 * self.relative_translation_error, 3).tolist()}, "
                f"max_tip_error_mm="
                f"{1000.0 * self.relative_translation_max_axis_fingertip_error:.3f}"
            )
            return zero

        position_tolerance = max(
            0.0,
            float(self.cfg.relative_translation_position_tolerance_m),
        )
        velocity_tolerance = max(
            0.0,
            float(self.cfg.relative_translation_velocity_tolerance_mps),
        )
        axis_position_error = abs(
            float(np.dot(translation_axis, self.relative_translation_error))
        )
        maximum_fingertip_velocity = max(
            (float(np.linalg.norm(velocity))
             for velocity in self.relative_translation_fingertip_velocities.values()),
            default=0.0,
        )
        translation_velocity = max(
            float(np.linalg.norm(self.relative_translation_centroid_velocity)),
            maximum_fingertip_velocity,
        )
        inside_tolerance = (
            reference_progress >= 1.0 - 1e-12
            and axis_position_error <= position_tolerance
            and self.relative_translation_max_axis_fingertip_error
            <= position_tolerance
            and translation_velocity <= velocity_tolerance
        )
        if inside_tolerance:
            if self.relative_translation_reached_since is None:
                self.relative_translation_reached_since = now
            settle_sec = max(
                0.0,
                float(self.cfg.relative_translation_settle_sec),
            )
            if (
                self.relative_translation_phase != "translation_reached"
                and now - self.relative_translation_reached_since >= settle_sec
            ):
                self.relative_translation_phase = "translation_reached"
                self._log(
                    "[RELATIVE_TRANSLATION] target reached "
                    f"centroid_error_mm="
                    f"{np.round(1000.0 * self.relative_translation_error, 3).tolist()}, "
                    f"max_tip_error_mm="
                    f"{1000.0 * self.relative_translation_max_axis_fingertip_error:.3f}"
                )
        else:
            self.relative_translation_reached_since = None
            if (
                self.relative_translation_phase == "translation_reached"
                and max(
                    axis_position_error,
                    self.relative_translation_max_axis_fingertip_error,
                )
                > 1.5 * max(position_tolerance, 1e-9)
            ):
                self.relative_translation_phase = "translating"

        kp = float(self.cfg.relative_translation_kp)
        kd = float(self.cfg.relative_translation_kd)
        gains = (kp, kd)
        if not all(np.isfinite(gain) and gain >= 0.0 for gain in gains):
            self.relative_translation_phase = "translation_error"
            self._log("[RELATIVE_TRANSLATION] stopped: invalid Cartesian gains")
            return zero

        reference_velocity = np.zeros(3, dtype=np.float64)
        if 0.0 < ramp_linear < 1.0 and ramp_sec > 0.0:
            reference_velocity = (
                6.0 * ramp_linear * (1.0 - ramp_linear) / ramp_sec
            ) * self.relative_translation_delta

        contact_scale = 1.0 / len(control_fingertip_errors)
        forces = {
            finger: contact_scale * (kp * error + kd * (
                reference_velocity
                - self.relative_translation_fingertip_velocities[finger]
            ))
            for finger, error in control_fingertip_errors.items()
        }
        self.relative_translation_control_axis_drive_force = float(
            np.dot(translation_axis, sum(forces.values(), np.zeros(3)))
        )
        for force in forces.values():
            if force.shape != (3,) or not np.all(np.isfinite(force)):
                self.relative_translation_phase = "translation_error"
                self._log("[RELATIVE_TRANSLATION] stopped: non-finite task force")
                return zero

        resultant = sum(forces.values(), np.zeros(3, dtype=np.float64))
        force_limit = max(
            0.0,
            float(self.cfg.relative_translation_force_limit),
        )
        scale = 1.0
        resultant_norm = float(np.linalg.norm(resultant))
        if force_limit > 0.0 and resultant_norm > force_limit:
            scale = min(scale, force_limit / resultant_norm)

        per_finger_limit = max(
            0.0,
            float(self.cfg.relative_translation_per_finger_force_limit),
        )
        if per_finger_limit > 0.0:
            maximum_contact_force = max(
                float(np.linalg.norm(force))
                for force in forces.values()
            )
            if maximum_contact_force > per_finger_limit:
                scale = min(scale, per_finger_limit / maximum_contact_force)

        if scale < 1.0:
            for finger in forces:
                forces[finger] *= scale
        self.relative_translation_command_force = sum(
            forces.values(),
            np.zeros(3, dtype=np.float64),
        )
        return forces

    def _clip_regular_grasp_tau(self, tau: np.ndarray) -> np.ndarray:
        """Apply the same joint limits used by the Cartesian grasp policy."""

        clipped = np.clip(
            np.asarray(tau, dtype=np.float64),
            -float(self.cfg.groped_tau_limit),
            float(self.cfg.groped_tau_limit),
        )
        for joint_index, limit in BASE_JOINT_TAU_LIMIT.items():
            clipped[joint_index] = np.clip(
                clipped[joint_index], -float(limit), float(limit)
            )
        return clipped

    def _set_card_phase(
        self,
        phase: str,
        now: float,
        tip_positions: Dict[int, np.ndarray] | None = None,
    ) -> None:
        self.card_phase = str(phase)
        self.card_phase_started_at = float(now)
        self.card_stall_reference_positions = {
            int(finger): np.asarray(position, dtype=np.float64).copy()
            for finger, position in (tip_positions or {}).items()
        }
        self.card_stall_since = float(now)
        self.card_stall_max_motion_m = 0.0
        self.card_stable_elapsed_sec = 0.0
        self.card_floor_stall_since = {
            finger: float(now)
            for finger in self.card_stall_reference_positions
        }
        self.card_floor_stable_elapsed_sec = {
            finger: 0.0
            for finger in self.card_stall_reference_positions
        }
        self.card_floor_motion_m = {
            finger: 0.0
            for finger in self.card_stall_reference_positions
        }
        self.card_floor_contact_detected = {
            finger: False
            for finger in self.card_stall_reference_positions
        }
        self.card_index_tip_reached_since = None
        self.card_thumb_j1_hold_error_rad = 0.0
        self.card_thumb_j1_hold_tau = 0.0

    def _card_floor_contacts_ready(
        self,
        tip_positions: Dict[int, np.ndarray],
        now: float,
    ) -> bool:
        threshold = float(self.cfg.card_tip_stall_threshold_m)
        duration = float(self.cfg.card_floor_stall_sec)
        for finger, position in tip_positions.items():
            if self.card_floor_contact_detected.get(finger, False):
                start = self.card_floor_stall_since[finger]
                self.card_floor_stable_elapsed_sec[finger] = max(
                    0.0,
                    float(now) - float(start),
                )
                continue

            reference = self.card_stall_reference_positions.get(finger)
            if reference is None:
                self.card_stall_reference_positions[finger] = np.asarray(
                    position,
                    dtype=np.float64,
                ).copy()
                self.card_floor_stall_since[finger] = float(now)
                self.card_floor_stable_elapsed_sec[finger] = 0.0
                self.card_floor_motion_m[finger] = 0.0
                self.card_floor_contact_detected[finger] = False
                continue

            motion = float(
                np.linalg.norm(
                    np.asarray(position, dtype=np.float64) - reference
                )
            )
            self.card_floor_motion_m[finger] = motion
            if motion > threshold:
                self.card_stall_reference_positions[finger] = np.asarray(
                    position,
                    dtype=np.float64,
                ).copy()
                self.card_floor_stall_since[finger] = float(now)
                self.card_floor_stable_elapsed_sec[finger] = 0.0
                continue

            stable_elapsed = max(
                0.0,
                float(now) - float(self.card_floor_stall_since[finger]),
            )
            self.card_floor_stable_elapsed_sec[finger] = stable_elapsed
            if stable_elapsed >= duration:
                self.card_floor_contact_detected[finger] = True
                self.card_floor_contact_positions[finger] = np.asarray(
                    position,
                    dtype=np.float64,
                ).copy()
                name = "thumb" if finger == CARD_THUMB_ID else "index"
                if finger == CARD_THUMB_ID:
                    thumb_j1 = FINGER_JOINT_INDEX[CARD_THUMB_ID][0]
                    self.card_thumb_j1_hold_target = float(
                        self.hand_q[thumb_j1]
                    )
                self._log(
                    f"[CARD] {name} floor contact detected; "
                    f"stable_for_sec={stable_elapsed:.3f}, "
                    f"stall_motion_mm={1000.0 * motion:.3f}"
                    + (
                        ", thumb_j1_hold_target_rad="
                        f"{self.card_thumb_j1_hold_target:.4f}"
                        if finger == CARD_THUMB_ID
                        else ""
                    )
                )

        self.card_stall_max_motion_m = max(
            self.card_floor_motion_m.values(),
            default=0.0,
        )
        self.card_stable_elapsed_sec = min(
            self.card_floor_stable_elapsed_sec.values(),
            default=0.0,
        )
        return bool(self.card_floor_contact_detected) and all(
            self.card_floor_contact_detected.get(finger, False)
            for finger in tip_positions
        )

    def _card_tips_stalled(
        self,
        tip_positions: Dict[int, np.ndarray],
        now: float,
        duration: float,
    ) -> bool:
        threshold = float(self.cfg.card_tip_stall_threshold_m)
        if set(self.card_stall_reference_positions) != set(tip_positions):
            self._set_card_phase(self.card_phase, now, tip_positions)
            return False

        motions = [
            float(
                np.linalg.norm(
                    np.asarray(position, dtype=np.float64)
                    - self.card_stall_reference_positions[finger]
                )
            )
            for finger, position in tip_positions.items()
        ]
        self.card_stall_max_motion_m = max(motions, default=0.0)
        moved = self.card_stall_max_motion_m > threshold
        if moved:
            self.card_stall_reference_positions = _copy_finger_vectors(
                tip_positions
            )
            self.card_stall_since = float(now)
            self.card_stable_elapsed_sec = 0.0
            return False
        self.card_stable_elapsed_sec = (
            0.0
            if self.card_stall_since is None
            else max(0.0, float(now) - float(self.card_stall_since))
        )
        return self.card_stable_elapsed_sec >= float(duration)

    def _card_force_result(
        self,
        tip_positions: Dict[int, np.ndarray],
        forces: Dict[int, np.ndarray],
    ) -> GraspPolicyResult:
        forces = _copy_finger_vectors(forces)
        tip_positions = _copy_finger_vectors(tip_positions)
        zero_forces = {
            finger: np.zeros(3, dtype=np.float64)
            for finger in forces
        }
        points = np.stack(list(tip_positions.values()))
        cg = np.mean(points, axis=0)
        return GraspPolicyResult(
            tau=self.policy.calc_tau_from_total_forces(self.hand_q, forces),
            alpha={
                finger: float(np.linalg.norm(force))
                for finger, force in forces.items()
            },
            cg=cg.copy(),
            cv=cg.copy(),
            fingertip_positions=tip_positions,
            grasp_forces=_copy_finger_vectors(forces),
            rotation_forces=_copy_finger_vectors(zero_forces),
            center_hold_forces=_copy_finger_vectors(zero_forces),
            collision_forces=_copy_finger_vectors(zero_forces),
            total_forces=_copy_finger_vectors(forces),
        )

    def _abort_card_grasp(self, now: float, reason: str) -> None:
        self._log(f"[CARD] stopped: {reason}")
        self.cancel_card_grasp()
        self.active_finger_count = 0
        self.state = "PRE_GRASP_POSE"
        self.state_start = float(now)
        self._reset_inactive_collision_avoidance()

    def _start_card_grasp(self, now: float) -> bool:
        if self.state != "PRE_GRASP_POSE" or self.pose_type != 4:
            self._log(
                "[CARD] ignored: grasp_type=7 requires CARD_PRE_GRASP_POSE "
                f"(state={self.state}, pose_type={self.pose_type})"
            )
            return False

        values = (
            self.cfg.card_floor_force_n,
            self.cfg.card_floor_hold_force_n,
            self.cfg.card_pinch_force_n,
            self.cfg.card_index_tip_target_deg,
            self.cfg.card_index_tip_kp,
            self.cfg.card_index_tip_kd,
            self.cfg.card_index_tip_tau_limit,
            self.cfg.card_index_tip_tolerance_deg,
            self.cfg.card_index_tip_stable_sec,
            self.cfg.card_tip_stall_threshold_m,
            self.cfg.card_floor_stall_sec,
            self.cfg.card_pinch_stall_sec,
            self.cfg.card_post_pinch_delay_sec,
            self.cfg.card_thumb_j1_hold_kp,
            self.cfg.card_thumb_j1_hold_kd,
            self.cfg.card_thumb_j1_hold_tau_limit,
            self.cfg.card_floor_timeout_sec,
            self.cfg.card_pinch_timeout_sec,
            self.cfg.card_joint_state_timeout_sec,
        )
        if not all(np.isfinite(value) and value > 0.0 for value in values):
            self._log("[CARD] ignored: every CARD gain/limit must be finite and > 0")
            return False
        if (
            self.cfg.card_index_tip_target_deg >= 180.0
            or not np.isfinite(self.cfg.card_index_tip_return_deg)
            or abs(self.cfg.card_index_tip_return_deg) >= 180.0
        ):
            self._log("[CARD] ignored: index tip targets must be within 180 deg")
            return False
        self.cancel_relative_rotation()
        self.cancel_relative_translation()
        self.cancel_card_grasp()
        self._reset_regular_force_balance_state()
        self._reset_envelop_grasp()
        self._reset_inactive_collision_avoidance()
        self._clear_transition_state()

        self.use_fingers = [CARD_THUMB_ID, CARD_INDEX_ID]
        self.policy = GraspPolicy(self.use_fingers, self.cfg)
        self.active_finger_count = 7
        self.state = "CARD_GRASP"
        self.state_start = float(now)
        tips = {
            finger: tip_position(self.hand_q, finger)
            for finger in self.use_fingers
        }
        self.card_floor_contact_positions = _copy_finger_vectors(tips)
        thumb_j1 = FINGER_JOINT_INDEX[CARD_THUMB_ID][0]
        self.card_thumb_j1_hold_target = float(self.hand_q[thumb_j1])
        self._set_card_phase(
            "card_pinch",
            now,
            {CARD_INDEX_ID: tips[CARD_INDEX_ID]},
        )
        self._log(
            "[COMMAND] grasp_type=7 -> CARD_GRASP, phase=card_pinch"
        )
        return True

    def _card_thumb_j1_hold_pd(self, qdot: np.ndarray) -> tuple[float, float]:
        if self.card_thumb_j1_hold_target is None:
            return 0.0, 0.0
        thumb_j1 = FINGER_JOINT_INDEX[CARD_THUMB_ID][0]
        tau, error = pose_pd(
            [self.card_thumb_j1_hold_target],
            [self.hand_q[thumb_j1]],
            [qdot[thumb_j1]],
            kp=self.cfg.card_thumb_j1_hold_kp,
            kd=self.cfg.card_thumb_j1_hold_kd,
            limit=self.cfg.card_thumb_j1_hold_tau_limit,
        )
        self.card_thumb_j1_hold_error_rad = float(error[0])
        self.card_thumb_j1_hold_tau = float(tau[0])
        return float(tau[0]), float(error[0])

    def _calc_card_grasp(
        self,
        qdot: np.ndarray,
        now: float,
    ):
        qdot = np.asarray(qdot, dtype=np.float64)
        tip_fingers = [CARD_THUMB_ID, CARD_INDEX_ID]
        tip_positions = {
            finger: tip_position(self.hand_q, finger)
            for finger in tip_fingers
        }
        phase_started_at = self.card_phase_started_at
        if phase_started_at is None:
            self._abort_card_grasp(now, "missing phase start time")
            zero = {finger: np.zeros(3) for finger in self.use_fingers}
            return self._card_force_result(tip_positions, zero), np.zeros(
                JOINT_COUNT
            ), np.zeros(JOINT_COUNT)

        if self.card_phase not in {
            "card_floor_contact",
            "card_pinch",
            "card_post_pinch_wait",
            "card_index_tip_flex",
            "card_index_tip_return",
        }:
            self._abort_card_grasp(now, f"unknown phase {self.card_phase}")
            zero = {finger: np.zeros(3) for finger in self.use_fingers}
            return self._card_force_result(tip_positions, zero), np.zeros(
                JOINT_COUNT
            ), np.zeros(JOINT_COUNT)

        timeout = {
            "card_floor_contact": float(self.cfg.card_floor_timeout_sec),
            "card_pinch": float(self.cfg.card_pinch_timeout_sec),
        }.get(self.card_phase)
        if (
            timeout is not None
            and float(now) - float(phase_started_at) >= timeout
        ):
            phase = self.card_phase
            if phase == "card_floor_contact":
                motion_mm = {
                    finger: round(1000.0 * value, 3)
                    for finger, value in self.card_floor_motion_m.items()
                }
                detail = (
                    "contact="
                    f"{self.card_floor_contact_detected}, "
                    "stable_for_sec="
                    f"{self.card_floor_stable_elapsed_sec}, "
                    "stall_motion_mm="
                    f"{motion_mm}, "
                    "threshold_mm="
                    f"{1000.0 * float(self.cfg.card_tip_stall_threshold_m):.3f}"
                )
            else:
                detail = (
                    f"stable_for_sec={self.card_stable_elapsed_sec:.3f}, "
                    f"stall_motion_mm={1000.0 * self.card_stall_max_motion_m:.3f}, "
                    "threshold_mm="
                    f"{1000.0 * float(self.cfg.card_tip_stall_threshold_m):.3f}"
                )
            self._abort_card_grasp(now, f"{phase} timeout; {detail}")
            zero = {finger: np.zeros(3) for finger in self.use_fingers}
            return self._card_force_result(tip_positions, zero), np.zeros(
                JOINT_COUNT
            ), np.zeros(JOINT_COUNT)

        world_down_in_hand = self.rotation_hand_to_world.T @ np.array(
            [0.0, 0.0, -1.0],
            dtype=np.float64,
        )
        if self.card_phase == "card_floor_contact":
            forces = {
                finger: float(self.cfg.card_floor_force_n) * world_down_in_hand
                for finger in (CARD_THUMB_ID, CARD_INDEX_ID)
            }
            if self._card_floor_contacts_ready(tip_positions, now):
                stable_for = dict(self.card_floor_stable_elapsed_sec)
                motion_mm = {
                    finger: round(1000.0 * motion, 3)
                    for finger, motion in self.card_floor_motion_m.items()
                }
                self._set_card_phase(
                    "card_pinch",
                    now,
                    {CARD_INDEX_ID: tip_positions[CARD_INDEX_ID]},
                )
                self._log(
                    "[CARD] both floor contacts ready; "
                    f"stable_for_sec={stable_for}, "
                    f"stall_motion_mm={motion_mm}; phase=card_pinch"
                )

        else:  # card pinch, post-pinch wait, index flex, or index return
            if set(self.card_floor_contact_positions) != {
                CARD_THUMB_ID,
                CARD_INDEX_ID,
            }:
                self._abort_card_grasp(now, "missing floor contact positions")
                zero = {finger: np.zeros(3) for finger in self.use_fingers}
                return self._card_force_result(tip_positions, zero), np.zeros(
                    JOINT_COUNT
                ), np.zeros(JOINT_COUNT)
            down_force = (
                float(self.cfg.card_floor_hold_force_n) * world_down_in_hand
            )
            toward_thumb = (
                tip_positions[CARD_THUMB_ID]
                - tip_positions[CARD_INDEX_ID]
            )
            distance = float(np.linalg.norm(toward_thumb))
            if distance <= 1e-9:
                self._abort_card_grasp(now, "thumb/index direction is degenerate")
                zero = {finger: np.zeros(3) for finger in self.use_fingers}
                return self._card_force_result(tip_positions, zero), np.zeros(
                    JOINT_COUNT
                ), np.zeros(JOINT_COUNT)
            toward_thumb /= distance
            toward_thumb_world = self.rotation_hand_to_world @ toward_thumb
            toward_thumb_world[2] = 0.0
            horizontal_distance = float(np.linalg.norm(toward_thumb_world))
            if horizontal_distance <= 1e-9:
                self._abort_card_grasp(
                    now,
                    "thumb/index horizontal direction is degenerate",
                )
                zero = {finger: np.zeros(3) for finger in self.use_fingers}
                return self._card_force_result(tip_positions, zero), np.zeros(
                    JOINT_COUNT
                ), np.zeros(JOINT_COUNT)
            toward_thumb = (
                self.rotation_hand_to_world.T
                @ (toward_thumb_world / horizontal_distance)
            )
            forces = {
                CARD_THUMB_ID: (
                    down_force
                    if self.card_phase in {
                        "card_index_tip_flex",
                        "card_index_tip_return",
                    }
                    else np.zeros(3, dtype=np.float64)
                ),
                CARD_INDEX_ID: down_force
                + float(self.cfg.card_pinch_force_n) * toward_thumb,
            }
            if (
                self.card_phase == "card_pinch"
                and self._card_tips_stalled(
                    {CARD_INDEX_ID: tip_positions[CARD_INDEX_ID]},
                    now,
                    self.cfg.card_pinch_stall_sec,
                )
            ):
                self._log(
                    "[CARD] pinch contact detected; "
                    f"stable_for_sec={self.card_stable_elapsed_sec:.3f}, "
                    "stall_motion_mm="
                    f"{1000.0 * self.card_stall_max_motion_m:.3f}; "
                    "phase=card_post_pinch_wait"
                )
                index_hold_joints = np.asarray(
                    FINGER_JOINT_INDEX[CARD_INDEX_ID][:-1],
                    dtype=int,
                )
                self.card_index_flex_hold_target = self.hand_q[
                    index_hold_joints
                ].copy()
                self.card_floor_contact_positions = _copy_finger_vectors(
                    tip_positions
                )
                self._set_card_phase("card_post_pinch_wait", now)
            if (
                self.card_phase == "card_post_pinch_wait"
                and float(now) - float(self.card_phase_started_at)
                >= float(self.cfg.card_post_pinch_delay_sec)
            ):
                self._log(
                    "[CARD] post-pinch wait complete; "
                    f"delay_sec={self.cfg.card_post_pinch_delay_sec:.3f}; "
                    "phase=card_index_tip_flex"
                )
                self._set_card_phase("card_index_tip_flex", now)
            if self.card_phase in {
                "card_index_tip_flex",
                "card_index_tip_return",
            }:
                index_tip_joint = FINGER_JOINT_INDEX[CARD_INDEX_ID][-1]
                index_target_deg = (
                    float(self.cfg.card_index_tip_target_deg)
                    if self.card_phase == "card_index_tip_flex"
                    else float(self.cfg.card_index_tip_return_deg)
                )
                index_tip_error = float(
                    np.deg2rad(index_target_deg)
                    - self.hand_q[index_tip_joint]
                )
                tolerance = np.deg2rad(
                    float(self.cfg.card_index_tip_tolerance_deg)
                )
                if (
                    self.card_phase == "card_index_tip_return"
                    and abs(index_tip_error) <= tolerance
                ):
                    self._log(
                        "[CARD] index J4 return target reached; "
                        f"target_deg={index_target_deg:.3f}; "
                        f"error_deg={np.degrees(index_tip_error):.3f}; "
                        "switching to grasp_type=1"
                    )
                    self.apply_grasp_type(1, now, internal=True)
                elif abs(index_tip_error) <= tolerance:
                    if self.card_index_tip_reached_since is None:
                        self.card_index_tip_reached_since = float(now)
                    elif (
                        float(now) - float(self.card_index_tip_reached_since)
                        >= float(self.cfg.card_index_tip_stable_sec)
                    ):
                        self._log(
                            "[CARD] index J4 lift target reached; "
                            f"error_deg={np.degrees(index_tip_error):.3f}; "
                            "return_target_deg="
                            f"{self.cfg.card_index_tip_return_deg:.3f}; "
                            "phase=card_index_tip_return"
                        )
                        self._set_card_phase("card_index_tip_return", now)
                else:
                    self.card_index_tip_reached_since = None

        result = self._card_force_result(tip_positions, forces)
        inactive_pd = self._inactive_pre_grasp_pd(
            [CARD_THUMB_ID, CARD_INDEX_ID],
            qdot,
            collision_avoidance_enabled=False,
        )
        err = np.zeros(JOINT_COUNT, dtype=np.float64)
        if self.card_phase in {"card_index_tip_flex", "card_index_tip_return"}:
            index_joints = np.asarray(
                FINGER_JOINT_INDEX[CARD_INDEX_ID],
                dtype=int,
            )
            index_hold_joints = index_joints[:-1]
            if self.card_index_flex_hold_target is None:
                self._abort_card_grasp(now, "missing index flex hold target")
                return result, np.zeros(JOINT_COUNT), err
            hold_tau, hold_error = pose_pd(
                self.card_index_flex_hold_target,
                self.hand_q[index_hold_joints],
                qdot[index_hold_joints],
                kp=self.cfg.pose_kp,
                kd=self.cfg.pose_kd,
                limit=self.cfg.pose_pd_limit,
            )
            result.tau[index_hold_joints] += hold_tau
            err[index_hold_joints] = hold_error
            index_tip_joint = index_joints[-1]
            target_deg = (
                float(self.cfg.card_index_tip_target_deg)
                if self.card_phase == "card_index_tip_flex"
                else float(self.cfg.card_index_tip_return_deg)
            )
            tip_tau, tip_error = pose_pd(
                [np.deg2rad(target_deg)],
                [self.hand_q[index_tip_joint]],
                [qdot[index_tip_joint]],
                kp=self.cfg.card_index_tip_kp,
                kd=self.cfg.card_index_tip_kd,
                limit=self.cfg.card_index_tip_tau_limit,
            )
            result.tau[index_tip_joint] += tip_tau[0]
            result.tau = self._clip_regular_grasp_tau(result.tau)
            err[index_tip_joint] = tip_error[0]
        thumb_j1 = FINGER_JOINT_INDEX[CARD_THUMB_ID][0]
        hold_tau, hold_error = self._card_thumb_j1_hold_pd(qdot)
        inactive_pd[thumb_j1] += hold_tau
        err[thumb_j1] = hold_error
        return result, inactive_pd, err

    def sync_joint_state(self, q: np.ndarray) -> None:
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (JOINT_COUNT,):
            raise ValueError(f"q must have shape ({JOINT_COUNT},)")
        self.hand_q = q.copy()

    def _current_pre_grasp_pose(self):
        return self.pose_type_targets.get(
            self.pre_grasp_pose_type,
            self.pose_type_targets[2],
        )

    def _pose_target_for_type(self, pose_type):
        return self.pose_type_targets.get(pose_type, self.pose_type_targets[1])

    def _apply_pose_type_command(self, pose_type, now):
        self.cancel_relative_rotation()
        self.cancel_relative_translation()
        self.cancel_card_grasp()
        self._reset_regular_force_balance_state()
        self.active_finger_count = 0
        self._clear_transition_state()
        self._reset_envelop_grasp()

        self.pose_type = pose_type
        if pose_type == 1:
            self.pre_grasp_pose_type = 2
            state = "NORMAL_POSE"
            label = "normal pose"
        else:
            self.pre_grasp_pose_type = pose_type
            state = "PRE_GRASP_POSE"
            label = {
                2: "default pre-grasp",
                3: "compact pre-grasp",
                4: "card pre-grasp",
                5: "rotation pre-grasp",
                6: "rotation pre-grasp (blind grasping)",
            }[pose_type]

        self._log(f"[POSE_TYPE] pose_type={pose_type} -> {label}")
        return state, now, 0.0

    def _reset_inactive_collision_avoidance(self):
        self.inactive_collision_avoidance_offsets_rad[:] = 0.0
        self.inactive_collision_avoidance_active = [False] * 5
        self.inactive_collision_follow_source[:] = 0
        self.inactive_collision_follow_offset_rad[:] = 0.0
        self.inactive_collision_approach_direction[:] = 0.0
        self.inactive_collision_previous_joint_positions = None
        self.inactive_collision_min_clearance_m = -1.0

    def _update_inactive_collision_avoidance(self, active_fingers, qdot):
        """Make an inactive finger follow a colliding adjacent joint."""

        # ponytail: joint-only heuristic; restore geometry checks if
        # unmonitored links or grasped-object collisions become relevant.
        if not bool(self.cfg.inactive_collision_avoidance_enable):
            self._reset_inactive_collision_avoidance()
            return self.inactive_collision_avoidance_offsets_rad.copy()

        active_set = {int(finger) for finger in active_fingers}
        qdot = np.asarray(qdot, dtype=np.float64)
        tolerance = max(
            0.0,
            float(self.cfg.inactive_collision_joint_match_tolerance_rad),
        )
        release_margin = max(
            0.0,
            float(self.cfg.inactive_collision_joint_release_margin_rad),
        )
        pre_grasp_pose = self._current_pre_grasp_pose()
        joint_indices = {
            finger: int(
                FINGER_JOINT_INDEX[finger][
                    FINGER_AVOIDANCE_JOINT_LOCAL_INDEX[finger]
                ]
            )
            for finger in INACTIVE_COLLISION_CHAIN
        }
        current = {
            finger: float(self.hand_q[joint_indices[finger]])
            for finger in INACTIVE_COLLISION_CHAIN
        }
        previous = self.inactive_collision_previous_joint_positions

        for finger in INACTIVE_COLLISION_CHAIN:
            state_index = finger - 1
            if finger in active_set:
                self.inactive_collision_follow_source[state_index] = 0
                self.inactive_collision_follow_offset_rad[state_index] = 0.0
                self.inactive_collision_approach_direction[state_index] = 0.0

        # Release as soon as the source is safely away. The ordinary inactive-
        # finger PD completes any remaining return to the waiting pose.
        for finger in INACTIVE_COLLISION_CHAIN:
            state_index = finger - 1
            source = int(self.inactive_collision_follow_source[state_index])
            if source == 0:
                continue
            waiting = float(pre_grasp_pose[joint_indices[finger]])
            direction = float(
                self.inactive_collision_approach_direction[state_index]
            )
            source_target = (
                current[source]
                + self.inactive_collision_follow_offset_rad[state_index]
            )
            source_idle = (
                source not in active_set
                and self.inactive_collision_follow_source[source - 1] == 0
            )
            if (
                direction * (source_target - waiting) <= -release_margin
                or source_idle
            ):
                self.inactive_collision_follow_source[state_index] = 0
                self.inactive_collision_follow_offset_rad[state_index] = 0.0
                self.inactive_collision_approach_direction[state_index] = 0.0

        if previous is not None:
            for left, right in zip(
                INACTIVE_COLLISION_CHAIN[:-1],
                INACTIVE_COLLISION_CHAIN[1:],
            ):
                propagated = False
                left_source = int(
                    self.inactive_collision_follow_source[left - 1]
                )
                right_source = int(
                    self.inactive_collision_follow_source[right - 1]
                )
                if (
                    left in active_set
                    and right not in active_set
                    and right_source == 0
                ):
                    follower, source = right, left
                elif (
                    right in active_set
                    and left not in active_set
                    and left_source == 0
                ):
                    follower, source = left, right
                elif left not in active_set and right not in active_set:
                    if left_source != 0 and right_source == 0:
                        if left_source == right:
                            continue
                        follower, source = right, left
                        propagated = True
                    elif right_source != 0 and left_source == 0:
                        if right_source == left:
                            continue
                        follower, source = left, right
                        propagated = True
                    else:
                        continue
                else:
                    continue

                gap = current[follower] - current[source]
                if propagated:
                    direction = float(
                        self.inactive_collision_approach_direction[source - 1]
                    )
                else:
                    previous_gap = previous[follower] - previous[source]
                    crossed = gap * previous_gap <= 0.0 and abs(
                        gap - previous_gap
                    ) > 1e-9
                    approaching = abs(gap) < abs(previous_gap) - 1e-9
                    if not (
                        abs(gap) <= tolerance
                        and (approaching or crossed)
                    ):
                        continue

                    source_motion = current[source] - previous[source]
                    if abs(source_motion) <= 1e-9:
                        source_motion = float(qdot[joint_indices[source]])
                    direction = float(np.sign(source_motion))
                if direction == 0.0:
                    continue
                self.inactive_collision_follow_source[follower - 1] = source
                self.inactive_collision_follow_offset_rad[follower - 1] = gap
                self.inactive_collision_approach_direction[follower - 1] = direction

        self.inactive_collision_avoidance_offsets_rad[:] = 0.0
        self.inactive_collision_avoidance_active = [False] * 5
        margin = max(
            0.0,
            float(self.cfg.inactive_collision_joint_limit_margin_rad),
        )
        command_targets = {}

        def command_target(finger):
            if finger in command_targets:
                return command_targets[finger]
            state_index = finger - 1
            source = int(self.inactive_collision_follow_source[state_index])
            if source == 0:
                command_targets[finger] = current[finger]
                return current[finger]
            lower, upper = self.finger_avoidance_joint_limits[finger]
            usable_margin = min(margin, 0.49 * (upper - lower))
            waiting = float(pre_grasp_pose[joint_indices[finger]])
            source_target = (
                command_target(source)
                + self.inactive_collision_follow_offset_rad[state_index]
            )
            direction = float(
                self.inactive_collision_approach_direction[state_index]
            )
            if direction * (source_target - waiting) < 0.0:
                source_target = waiting
            command_targets[finger] = float(
                np.clip(
                    source_target,
                    lower + usable_margin,
                    upper - usable_margin,
                )
            )
            return command_targets[finger]

        for finger in INACTIVE_COLLISION_CHAIN:
            state_index = finger - 1
            if self.inactive_collision_follow_source[state_index] == 0:
                continue
            target = command_target(finger)
            waiting = float(pre_grasp_pose[joint_indices[finger]])
            self.inactive_collision_avoidance_offsets_rad[state_index] = (
                target - waiting
            )
            self.inactive_collision_avoidance_active[state_index] = True

        self.inactive_collision_previous_joint_positions = current
        self.inactive_collision_min_clearance_m = -1.0
        return self.inactive_collision_avoidance_offsets_rad.copy()

    def _inactive_pre_grasp_pd(
        self,
        active_fingers,
        qdot,
        *,
        collision_avoidance_enabled=False,
    ):
        inactive_pd = np.zeros(JOINT_COUNT, dtype=np.float64)
        self.inactive_pd_target[:] = np.nan
        active_set = set(active_fingers)
        pre_grasp_pose = self._current_pre_grasp_pose()
        if collision_avoidance_enabled:
            avoidance_offsets = self._update_inactive_collision_avoidance(
                active_fingers,
                qdot,
            )
        else:
            self._reset_inactive_collision_avoidance()
            avoidance_offsets = self.inactive_collision_avoidance_offsets_rad

        for finger, idxs in FINGER_JOINT_INDEX.items():
            if finger in active_set:
                continue

            idxs = np.asarray(idxs, dtype=int)
            # Every unused finger waits at the complete selected pre-grasp
            # pose and can join the grasp without a preparation stage.
            target = pre_grasp_pose[idxs].copy()
            avoidance_joint = int(
                FINGER_AVOIDANCE_JOINT_LOCAL_INDEX[finger]
            )
            target[avoidance_joint] += avoidance_offsets[int(finger) - 1]

            kp = np.full(len(idxs), self.cfg.pose_kp, dtype=np.float64)
            kd = np.full(len(idxs), self.cfg.pose_kd, dtype=np.float64)
            limit = np.full(
                len(idxs),
                self.cfg.pose_pd_limit,
                dtype=np.float64,
            )
            avoidance_state_index = int(finger) - 1
            avoidance_moving = (
                collision_avoidance_enabled
                and (
                    self.inactive_collision_avoidance_active[
                        avoidance_state_index
                    ]
                    or abs(avoidance_offsets[avoidance_state_index]) > 1e-12
                )
            )
            if avoidance_moving:
                kp[avoidance_joint] = max(
                    0.0,
                    float(self.cfg.inactive_collision_pd_kp),
                )
                kd[avoidance_joint] = max(
                    0.0,
                    float(self.cfg.inactive_collision_pd_kd),
                )
                limit[avoidance_joint] = max(
                    0.0,
                    float(self.cfg.inactive_collision_pd_limit),
                )

            # Save the exact target that is actually sent to the inactive-finger
            # PD controller. This is used only by the periodic debug log.
            self.inactive_pd_target[idxs] = target

            pd, _ = pose_pd(
                target,
                self.hand_q[idxs],
                qdot[idxs],
                kp=kp,
                kd=kd,
                limit=limit,
            )
            if avoidance_moving:
                root_source = int(
                    self.inactive_collision_follow_source[
                        avoidance_state_index
                    ]
                )
                while self.inactive_collision_follow_source[root_source - 1]:
                    root_source = int(
                        self.inactive_collision_follow_source[root_source - 1]
                    )
                root_joint = int(
                    FINGER_JOINT_INDEX[root_source][
                        FINGER_AVOIDANCE_JOINT_LOCAL_INDEX[root_source]
                    ]
                )
                follower_velocity = qdot[idxs[avoidance_joint]]
                direction = float(
                    self.inactive_collision_approach_direction[
                        avoidance_state_index
                    ]
                )
                lower, upper = self.finger_avoidance_joint_limits[finger]
                margin = max(
                    0.0,
                    float(self.cfg.inactive_collision_joint_limit_margin_rad),
                )
                usable_margin = min(margin, 0.49 * (upper - lower))
                at_limit = (
                    target[avoidance_joint] <= lower + usable_margin + 1e-9
                    or target[avoidance_joint] >= upper - usable_margin - 1e-9
                )
                if direction * qdot[root_joint] > 0.0 and not at_limit:
                    relative_velocity = qdot[root_joint] - follower_velocity
                else:
                    relative_velocity = -follower_velocity
                pd[avoidance_joint] = np.clip(
                    kp[avoidance_joint]
                    * (
                        target[avoidance_joint]
                        - self.hand_q[idxs[avoidance_joint]]
                    )
                    + kd[avoidance_joint] * relative_velocity,
                    -limit[avoidance_joint],
                    limit[avoidance_joint],
                )
            inactive_pd[idxs] = pd

        return inactive_pd

    def _clear_transition_state(self):
        self.deferred_finger_count = None
        self.deferred_finger_count_at = None
        self._reset_inactive_collision_avoidance()

    def _reset_envelop_grasp(self):
        self.envelop_hold_pose = None
        self.envelop_started_at = None
        self.envelop_thumb_enabled = False
        self.envelop_thumb_start_at = None
        self.envelop_last_joint_stall_since = None
        self.envelop_last_info = {}

    def _start_envelop_grasp(self, now):
        self._clear_transition_state()
        self.envelop_hold_pose = self.hand_q.copy()
        self.envelop_started_at = now
        self.envelop_thumb_enabled = False
        self.envelop_thumb_start_at = None
        self.envelop_last_joint_stall_since = None
        self.envelop_last_info = {
            "active_non_thumb": [],
            "active_thumb": [],
            "thumb_enabled": False,
            "tau_level": float(self.cfg.alpha1 * self.cfg.envelop_tau_scale),
        }

    def _envelop_non_thumb_joint_start_time(self, finger, local_joint):
        local_joints = (
            ENVELOP_PINKY_TORQUE_LOCAL_JOINTS
            if finger == PINKY_FINGER_ID
            else ENVELOP_FINGER_TORQUE_LOCAL_JOINTS
        )
        joint_order_idx = local_joints.index(local_joint)
        return self.envelop_started_at + joint_order_idx * self.cfg.envelop_joint_delay

    def _calc_envelop_grasp(self, qdot, now):
        if self.envelop_hold_pose is None or self.envelop_started_at is None:
            self._start_envelop_grasp(now)

        _ = qdot  # The envelop timing is intentionally time-based, not velocity/stall-based.

        tau = np.zeros(JOINT_COUNT, dtype=np.float64)
        pd = np.zeros(JOINT_COUNT, dtype=np.float64)
        hold_mask = np.ones(JOINT_COUNT, dtype=bool)
        active_non_thumb = []
        active_thumb = []

        # Constant torque level for each active envelop-grasp joint.
        # Default is deliberately lower than alpha1/4 because the previous value was too strong on hardware.
        tau_level = float(self.cfg.alpha1 * self.cfg.envelop_tau_scale)
        tau_level = min(tau_level, float(self.cfg.groped_tau_limit))

        # Time-only joint-stage sequencing:
        #   t0 + 0*delay: index/middle/ring 2nd joints + pinky 3rd joint
        #   t0 + 1*delay: index/middle/ring J3 + pinky J4 + thumb J3
        #   t0 + 2*delay: index/middle/ring J4 + thumb J4
        # No qdot/stall condition is used for thumb triggering.
        for finger in ENVELOP_FINGER_ORDER:
            idxs = FINGER_JOINT_INDEX[finger]
            local_joints = (
                ENVELOP_PINKY_TORQUE_LOCAL_JOINTS
                if finger == PINKY_FINGER_ID
                else ENVELOP_FINGER_TORQUE_LOCAL_JOINTS
            )
            for local_joint in local_joints:
                joint_idx = idxs[local_joint]
                start_t = self._envelop_non_thumb_joint_start_time(finger, local_joint)
                if now >= start_t:
                    hold_mask[joint_idx] = False
                    tau[joint_idx] = float(self.cfg.envelop_non_thumb_tau_sign) * tau_level
                    active_non_thumb.append(joint_idx)

        thumb_idxs = FINGER_JOINT_INDEX[1]
        for order_idx, local_joint in enumerate(ENVELOP_THUMB_TORQUE_LOCAL_JOINTS):
            # Thumb J3 starts one stage before J4.
            joint_idx = thumb_idxs[local_joint]
            start_t = (
                self.envelop_started_at
                + (order_idx + 1) * self.cfg.envelop_joint_delay
            )
            if now >= start_t:
                hold_mask[joint_idx] = False
                tau[joint_idx] = float(self.cfg.envelop_thumb_tau_sign) * tau_level
                active_thumb.append(joint_idx)

        self.envelop_thumb_enabled = len(active_thumb) > 0

        hold_idxs = np.flatnonzero(hold_mask)
        pd[hold_idxs], err = pose_pd(
            self.envelop_hold_pose[hold_idxs],
            self.hand_q[hold_idxs],
            qdot[hold_idxs],
            kp=self.cfg.pose_kp,
            kd=self.cfg.pose_kd,
            limit=self.cfg.pose_pd_limit,
        )

        self.envelop_last_info = {
            "active_non_thumb": active_non_thumb,
            "active_thumb": active_thumb,
            "thumb_enabled": self.envelop_thumb_enabled,
            "tau_level": tau_level,
        }
        return tau, pd, err

    def apply_pose_type(self, pose_type: int, now: float) -> None:
        if pose_type not in self.pose_type_targets:
            valid = ", ".join(map(str, self.pose_type_targets))
            raise ValueError(f"pose_type must be one of: {valid}")
        self.cancel_continuous_rotation()
        self.reset_grasp_position_reference()
        self.blind_initial_grasp_q = None
        self.blind_reverse_base_q = None
        self.joint_rotation_test_active = False
        state, state_start, _ = self._apply_pose_type_command(pose_type, now)
        self.state = state
        self.state_start = state_start

    def _cancel_deferred_for_external_command(self) -> None:
        if self.deferred_finger_count is not None:
            self.deferred_finger_count = None
            self.deferred_finger_count_at = None

    def apply_grasp_type(self, requested_count: int, now: float, *, internal: bool = False) -> None:
        if requested_count < -1 or requested_count > 7:
            raise ValueError(
                "grasp_type must be one of -1, 0, 1, 2, 3, 4, 5, 6, 7"
            )

        self.joint_rotation_test_active = False
        if requested_count in (-1, 0, 6, 7):
            self.reset_grasp_position_reference()
        if not internal:
            self.cancel_continuous_rotation()
            self.blind_initial_grasp_q = None
            self.blind_reverse_base_q = None

        if requested_count == 7:
            self._start_card_grasp(now)
            return

        self.cancel_relative_rotation()
        self.cancel_relative_translation()
        self.cancel_card_grasp()
        self._reset_regular_force_balance_state()

        if not internal:
            self._cancel_deferred_for_external_command()

        command_count = requested_count

        if requested_count == -1:
            self.active_finger_count = 0
            self._clear_transition_state()
            self._reset_envelop_grasp()
            self.state = "NORMAL_POSE"
            self.state_start = now
            self._log("[COMMAND] grasp_type=-1 -> NORMAL_POSE")
            return

        if requested_count == 0:
            self.active_finger_count = 0
            self._clear_transition_state()
            self._reset_envelop_grasp()
            self.state = "PRE_GRASP_POSE"
            self.state_start = now
            self._log("[COMMAND] grasp_type=0 -> PRE_GRASP_POSE")
            return

        if requested_count == 6:
            self.active_finger_count = 6
            self._clear_transition_state()
            self._start_envelop_grasp(now)
            self.state = "ENVELOP_GRASP"
            self.state_start = now
            self._log(
                "[COMMAND] grasp_type=6 -> ENVELOP_GRASP "
                f"tau_per_joint={self.cfg.alpha1 * self.cfg.envelop_tau_scale:.4f}, "
                "joint_stage_order=(index/middle/ring J2+pinky J3) -> "
                "(index/middle/ring J3+pinky J4+thumb J3) -> "
                "(index/middle/ring J4+thumb J4)"
            )
            return

        self._reset_envelop_grasp()
        self._reset_inactive_collision_avoidance()

        if (
            self.active_finger_count in (1, 2)
            and requested_count in (1, 2)
            and requested_count != self.active_finger_count
        ):
            command_count = 3
            self.deferred_finger_count = requested_count
            self.deferred_finger_count_at = None
            self._log(f"[COMMAND] grasp_type={requested_count} requested, switch via 3")

        prev_fingers = (
            set(self.use_fingers)
            if 0 < self.active_finger_count <= 5
            else set()
        )
        target_fingers = selected_fingers(command_count)
        new_fingers = set(target_fingers)
        added = sorted(new_fingers - prev_fingers)
        self.use_fingers = target_fingers
        self.policy = GraspPolicy(self.use_fingers, self.cfg)
        self.active_finger_count = command_count
        self.state = "GROPED_GRASP"
        self.state_start = now

        removed = sorted(prev_fingers - new_fingers)
        if (
            self.deferred_finger_count is not None
            and self.deferred_finger_count_at is None
            and command_count == 3
        ):
            self.deferred_finger_count_at = now + FINGER_SWITCH_VIA_THREE_DELAY
            self._log(
                f"[COMMAND] hold grasp_type=3 for {FINGER_SWITCH_VIA_THREE_DELAY:.2f}s "
                f"before grasp_type={self.deferred_finger_count}"
            )

        self._log(
            f"[COMMAND] grasp_type={command_count} -> GROPED_GRASP, "
            f"use_fingers={self.use_fingers}, added={added}, removed={removed}"
        )

    def _process_timers(self, now: float) -> None:
        if (
            self.deferred_finger_count is not None
            and self.deferred_finger_count_at is not None
            and now >= self.deferred_finger_count_at
        ):
            command = self.deferred_finger_count
            self.deferred_finger_count = None
            self.deferred_finger_count_at = None
            self.apply_grasp_type(command, now, internal=True)

    def step(self, q: np.ndarray, qdot: np.ndarray, now: float) -> ControlOutput:
        q = np.asarray(q, dtype=np.float64)
        qdot = np.asarray(qdot, dtype=np.float64)
        if q.shape != (JOINT_COUNT,) or qdot.shape != (JOINT_COUNT,):
            raise ValueError(f"q and qdot must have shape ({JOINT_COUNT},)")

        self.sync_joint_state(q)
        self.hand_qdot = qdot.copy()
        if self.state_start == 0.0:
            self.state_start = now
        self._process_timers(now)
        if (not self.surface_feedback_final_valid
                and self.state == "GROPED_GRASP" and set(self.use_fingers) == {1, 2, 3, 4, 5}
                and self.continuous_rotation_phase == "idle"
                and self.relative_rotation_phase == "idle" and self.relative_translation_phase == "idle"):
            if np.max(np.abs(qdot)) <= self.cfg.blind_joint_velocity_threshold_rad_s:
                self._surface_slope_stable(now)
            else:
                self.surface_feedback_samples.clear()
        self._process_continuous_rotation(now)
        if now - self.tactile_geometry_last_update_at >= TACTILE_GEOMETRY_UPDATE_SEC:
            self.tactile_geometry_last_update_at = float(now)
            self._update_tactile_contact_points()

        err = np.zeros(JOINT_COUNT, dtype=np.float64)
        grasp_tau = np.zeros(JOINT_COUNT, dtype=np.float64)
        translation_torques = np.zeros(JOINT_COUNT, dtype=np.float64)
        inactive_pd = np.zeros(JOINT_COUNT, dtype=np.float64)
        alpha = {}
        cg = np.zeros(3, dtype=np.float64)
        cv = np.zeros(3, dtype=np.float64)
        fingertip_positions = {}
        grasp_forces = {}
        translation_forces = {}
        rotation_forces = {}
        center_hold_forces = {}
        collision_forces = {}
        total_forces = {}
        effective_thumb_centroid_bias = 0.0
        relative_rotation_force_balance_blend = 0.0
        relative_rotation_control_mode = "idle"
        relative_translation_torque_target = 0.0
        relative_translation_force_scale = 0.0
        relative_translation_control_mode = "idle"
        relative_translation_dls_sigma_min = 0.0
        relative_translation_dls_condition = 0.0
        relative_translation_joint_error = np.zeros(
            JOINT_COUNT, dtype=np.float64
        )
        relative_translation_position_torques = np.zeros(
            JOINT_COUNT, dtype=np.float64
        )
        relative_translation_nullspace_grasp_torques = np.zeros(
            JOINT_COUNT, dtype=np.float64
        )
        self.inactive_pd_target[:] = np.nan

        if self.state == "NORMAL_POSE":
            tau, err = pose_pd(
                self.pose_type_targets[1],
                self.hand_q,
                qdot,
                kp=self.cfg.pose_kp,
                kd=self.cfg.pose_kd,
                limit=self.cfg.pose_pd_limit,
            )

        elif self.state == "PRE_GRASP_POSE":
            pre_rotation = (
                self.cfg.hand_side == "right" and self.pose_type in (5, 6)
            )
            pose_target = (
                self.continuous_rotation_pose_target
                if self.continuous_rotation_active
                else self._current_pre_grasp_pose()
            )
            tau, err = pose_pd(
                pose_target,
                self.hand_q,
                qdot,
                kp=(
                    self.cfg.pre_rotation_pose_kp
                    if pre_rotation
                    else self.cfg.pose_kp
                ),
                kd=(
                    self.cfg.pre_rotation_pose_kd
                    if pre_rotation
                    else self.cfg.pose_kd
                ),
                limit=(
                    self.cfg.pre_rotation_pose_pd_limit
                    if pre_rotation
                    else self.cfg.pose_pd_limit
                ),
            )
            if pre_rotation:
                pinky_j1 = int(FINGER_JOINT_INDEX[5][0])
                pinky_tau, _ = pose_pd(
                    [pose_target[pinky_j1]],
                    [self.hand_q[pinky_j1]],
                    [qdot[pinky_j1]],
                    kp=self.cfg.pre_rotation_pinky_j1_kp,
                    kd=self.cfg.pre_rotation_pinky_j1_kd,
                    limit=self.cfg.pre_rotation_pinky_j1_tau_limit,
                )
                tau[pinky_j1] = pinky_tau[0]
        elif self.state == "CARD_GRASP":
            policy_result, inactive_pd, err = self._calc_card_grasp(qdot, now)
            grasp_tau = policy_result.tau.copy()
            alpha = dict(policy_result.alpha)
            cg = policy_result.cg.copy()
            cv = policy_result.cv.copy()
            fingertip_positions.update(
                _copy_finger_vectors(policy_result.fingertip_positions)
            )
            grasp_forces.update(
                _copy_finger_vectors(policy_result.grasp_forces)
            )
            rotation_forces.update(
                _copy_finger_vectors(policy_result.rotation_forces)
            )
            center_hold_forces.update(
                _copy_finger_vectors(policy_result.center_hold_forces)
            )
            collision_forces.update(
                _copy_finger_vectors(policy_result.collision_forces)
            )
            total_forces.update(
                _copy_finger_vectors(policy_result.total_forces)
            )
            tau = grasp_tau + inactive_pd

        elif self.state == "GROPED_GRASP":
            regular_grasp = 1 <= self.active_finger_count <= 5
            if regular_grasp:
                effective_thumb_centroid_bias = 0.0
                relative_rotation_force_balance_blend = 1.0
            else:
                effective_thumb_centroid_bias = float(
                    self.cfg.thumb_centroid_bias
                )

            using_force_balance_fallback = False
            if (
                regular_grasp
                and self.regular_force_balance_error_started_at is not None
            ):
                using_force_balance_fallback = True
                relative_rotation_force_balance_blend = 0.0
                policy_result = self._regular_force_balance_fail_closed_result(
                    now
                )
            else:
                try:
                    policy_result = self.policy.calc_grasp_tau(
                        self.hand_q,
                        alpha_distribution_mode=(
                            ALPHA_DISTRIBUTION_THUMB_DISTANCE_PROPORTIONAL
                            if 1 in self.use_fingers
                            else ALPHA_DISTRIBUTION_LEGACY
                        ),
                    )
                except ValueError as exc:
                    if not regular_grasp:
                        raise
                    self._log(
                        "[FORCE_DISTRIBUTION] proportional balance failed; "
                        "ramping the last valid command to zero and latching "
                        f"force_balance_error: {exc}"
                    )
                    self.regular_force_balance_error_started_at = float(now)
                    self.cancel_relative_translation()
                    self.cancel_relative_rotation()
                    self.relative_rotation_phase = "force_balance_error"
                    relative_rotation_force_balance_blend = 0.0
                    using_force_balance_fallback = True
                    policy_result = (
                        self._regular_force_balance_fail_closed_result(now)
                    )
            grasp_tau = policy_result.tau.copy()
            alpha = dict(policy_result.alpha)
            cg = policy_result.cg.copy()
            cv = policy_result.cv.copy()
            fingertip_positions.update(
                _copy_finger_vectors(policy_result.fingertip_positions)
            )
            grasp_forces.update(_copy_finger_vectors(policy_result.grasp_forces))
            rotation_forces.update(_copy_finger_vectors(policy_result.rotation_forces))
            center_hold_forces.update(_copy_finger_vectors(policy_result.center_hold_forces))
            collision_forces.update(_copy_finger_vectors(policy_result.collision_forces))
            total_forces.update(_copy_finger_vectors(policy_result.total_forces))

            if regular_grasp:
                base_total_forces = _copy_finger_vectors(total_forces)
                generic_rotation_forces = (
                    self._calc_relative_rotation_forces(
                        fingertip_positions,
                        now,
                        qdot,
                        base_forces=base_total_forces,
                    )
                )
                rotation_forces.update(generic_rotation_forces)
                center_hold_forces.update(self.rotation_center_hold_forces)
                if self.grasp_position_hold_active or self.relative_rotation_phase in {
                    "rotating",
                    "rotation_braking",
                    "rotation_reached",
                }:
                    total_forces = _copy_finger_vectors(base_total_forces)
                    for finger in self.use_fingers:
                        total_forces[finger] += rotation_forces[finger] + center_hold_forces[finger]
                    grasp_tau = self.policy.calc_tau_from_total_forces(
                        self.hand_q,
                        total_forces,
                    )
                    if self.grasp_position_hold_active and self.relative_rotation_phase not in {"rotating", "rotation_braking"}:
                        relative_rotation_control_mode = "grasp_centroid_hold"
                    elif self.rotation_ellipse is not None:
                        relative_rotation_control_mode = ("pointcloud_balanced_wrench_center_hold"
                                                          if self.pose_type == 6 and self.rotation_pointcloud_valid
                                                          else "ellipse_balanced_wrench_center_hold")
                    elif self.relative_rotation_phase == "rotating":
                        relative_rotation_control_mode = (
                            "cartesian_thumb_pivot_jacobian_transpose"
                        )
                    else:
                        relative_rotation_control_mode = (
                            "cartesian_thumb_pivot_hold"
                        )
                translation_forces.update(
                    self._calc_relative_translation_forces(
                        cg,
                        fingertip_positions,
                        now,
                        qdot,
                    )
                )
                if self.relative_translation_phase in {
                    "translating",
                    "translation_reached",
                }:
                    grasp_tau_without_translation = grasp_tau.copy()
                    for finger in self.use_fingers:
                        total_forces[finger] += translation_forces[finger]
                    grasp_tau = self.policy.calc_tau_from_total_forces(
                        self.hand_q,
                        total_forces,
                    )
                    translation_torques = (
                        grasp_tau - grasp_tau_without_translation
                    )
                    relative_translation_position_torques = (
                        translation_torques.copy()
                    )
                    if self.relative_translation_phase in {
                        "translating",
                        "translation_reached",
                    }:
                        relative_translation_control_mode = (
                            "cartesian_fingertip_jacobian_transpose"
                        )

            if (
                regular_grasp
                and not using_force_balance_fallback
            ):
                # Keep the fail-closed cache free of translation and rotation
                # manipulation. Only the stable regular grasp command may be
                # replayed and faded after a later balance failure.
                cached_total_forces = _copy_finger_vectors(base_total_forces)
                self.last_regular_policy_result = replace(
                    policy_result,
                    tau=self.policy.calc_tau_from_total_forces(
                        self.hand_q,
                        cached_total_forces,
                    ),
                    alpha={
                        int(finger): float(np.linalg.norm(force))
                        for finger, force in grasp_forces.items()
                    },
                    grasp_forces=_copy_finger_vectors(
                        policy_result.grasp_forces
                    ),
                    rotation_forces=_copy_finger_vectors(
                        policy_result.rotation_forces
                    ),
                    center_hold_forces=_copy_finger_vectors(
                        policy_result.center_hold_forces
                    ),
                    collision_forces=_copy_finger_vectors(
                        policy_result.collision_forces
                    ),
                    total_forces=cached_total_forces,
                )
                self.last_regular_policy_fingers = tuple(self.use_fingers)

            inactive_control_fingers = list(self.use_fingers)
            inactive_pd = self._inactive_pre_grasp_pd(
                inactive_control_fingers,
                qdot,
                collision_avoidance_enabled=regular_grasp,
            )
            released_fingers = BLIND_RELEASE_PHASE_FINGERS.get(
                self.continuous_rotation_phase,
                (),
            )
            for released_finger in released_fingers:
                indices = np.asarray(
                    FINGER_JOINT_INDEX[released_finger],
                    dtype=int,
                )
                target = self.continuous_rotation_pose_target[indices]
                kp = self.cfg.blind_grasp_pre_rotation_pose_kp
                if (
                    self.continuous_rotation_phase == "blind_pose_rotation"
                    and released_finger == 3
                ):
                    kp *= BLIND_POSE_ROTATION_MIDDLE_KP_SCALE
                inactive_pd[indices], _ = pose_pd(
                    target,
                    self.hand_q[indices],
                    qdot[indices],
                    kp=kp,
                    kd=self.cfg.blind_grasp_pre_rotation_pose_kd,
                    limit=self.cfg.pre_rotation_pose_pd_limit,
                )
                self.inactive_pd_target[indices] = target
            if self.continuous_rotation_phase in (
                "blind_pose_rotation",
                "blind_pose_alignment",
            ):
                pd_indices = (
                    BLIND_SEQUENCE_ROTATION_PD_INDICES
                    if self.continuous_rotation_phase == "blind_pose_rotation"
                    else BLIND_SEQUENCE_ALIGNMENT_PD_INDICES
                )
                pose_tau, _ = pose_pd(
                    self.continuous_rotation_pose_target[pd_indices],
                    self.hand_q[pd_indices],
                    qdot[pd_indices],
                    kp=self.cfg.blind_grasp_pre_rotation_pose_kp,
                    kd=self.cfg.blind_grasp_pre_rotation_pose_kd,
                    limit=self.cfg.pre_rotation_pose_pd_limit,
                )
                inactive_pd[pd_indices] += pose_tau
                self.inactive_pd_target[pd_indices] = (
                    self.continuous_rotation_pose_target[pd_indices]
                )
            if self.joint_rotation_test_active:
                target = RIGHT_HAND_BLIND_GRASP_INITIAL_POSE[
                    BLIND_ROTATION_PD_INDICES
                ]
                pose_tau, _ = pose_pd(
                    target,
                    self.hand_q[BLIND_ROTATION_PD_INDICES],
                    qdot[BLIND_ROTATION_PD_INDICES],
                    kp=self.cfg.blind_grasp_pre_rotation_pose_kp,
                    kd=self.cfg.blind_grasp_pre_rotation_pose_kd,
                    limit=self.cfg.pre_rotation_pose_pd_limit,
                )
                inactive_pd[BLIND_ROTATION_PD_INDICES] += pose_tau
                self.inactive_pd_target[BLIND_ROTATION_PD_INDICES] = target
            tau = grasp_tau + inactive_pd

        elif self.state == "ENVELOP_GRASP":
            grasp_tau, envelop_pd, err = self._calc_envelop_grasp(qdot, now)
            tau = grasp_tau + envelop_pd

        else:
            tau = np.zeros(JOINT_COUNT, dtype=np.float64)

        return ControlOutput(
            tau=np.asarray(tau, dtype=np.float64),
            state=self.state,
            state_elapsed=max(0.0, now - self.state_start),
            err=err.copy(),
            grasp_tau=grasp_tau.copy(),
            translation_torques=translation_torques.copy(),
            inactive_pd=inactive_pd.copy(),
            alpha={int(k): float(v) for k, v in alpha.items()},
            cg=cg.copy(),
            cv=cv.copy(),
            fingertip_positions=_copy_finger_vectors(fingertip_positions),
            grasp_forces=_copy_finger_vectors(grasp_forces),
            translation_forces=_copy_finger_vectors(translation_forces),
            rotation_forces=_copy_finger_vectors(rotation_forces),
            center_hold_forces=_copy_finger_vectors(center_hold_forces),
            collision_forces=_copy_finger_vectors(collision_forces),
            total_forces=_copy_finger_vectors(total_forces),
            use_fingers=list(self.use_fingers),
            active_finger_count=int(self.active_finger_count),
            inactive_pd_target=self.inactive_pd_target.copy(),
            inactive_collision_min_clearance_m=float(
                self.inactive_collision_min_clearance_m
            ),
            inactive_collision_avoidance_offsets_rad=(
                self.inactive_collision_avoidance_offsets_rad.copy()
            ),
            inactive_collision_avoidance_active=list(
                self.inactive_collision_avoidance_active
            ),
            envelop_info=dict(self.envelop_last_info),
            relative_rotation_phase=str(self.relative_rotation_phase),
            relative_rotation_target_rad=float(self.relative_rotation_target_rad),
            relative_rotation_current_rad=float(
                self.relative_rotation_current_rad
            ),
            relative_rotation_error_rad=float(
                self.relative_rotation_error_rad
            ),
            relative_rotation_angular_velocity=float(
                self.relative_rotation_angular_velocity
            ),
            relative_rotation_command_moment=float(
                self.relative_rotation_command_moment
            ),
            relative_rotation_axis=self.relative_rotation_axis.copy(),
            relative_rotation_pivot=self.relative_rotation_pivot.copy(),
            relative_rotation_control_mode=str(
                relative_rotation_control_mode
            ),
            relative_translation_phase=str(self.relative_translation_phase),
            relative_translation_start_centroid=(
                self.relative_translation_start_centroid.copy()
            ),
            relative_translation_target_centroid=(
                self.relative_translation_target_centroid.copy()
            ),
            relative_translation_delta=self.relative_translation_delta.copy(),
            relative_translation_error=self.relative_translation_error.copy(),
            relative_translation_centroid_velocity=(
                self.relative_translation_centroid_velocity.copy()
            ),
            relative_translation_command_force=(
                self.relative_translation_command_force.copy()
            ),
            relative_translation_torque_target=float(
                relative_translation_torque_target
            ),
            relative_translation_force_scale=float(
                relative_translation_force_scale
            ),
            relative_translation_control_mode=str(
                relative_translation_control_mode
            ),
            relative_translation_dls_sigma_min=float(
                relative_translation_dls_sigma_min
            ),
            relative_translation_dls_condition=float(
                relative_translation_dls_condition
            ),
            relative_translation_joint_error=(
                relative_translation_joint_error.copy()
            ),
            relative_translation_position_torques=(
                relative_translation_position_torques.copy()
            ),
            relative_translation_nullspace_grasp_torques=(
                relative_translation_nullspace_grasp_torques.copy()
            ),
            effective_thumb_centroid_bias=float(effective_thumb_centroid_bias),
            relative_rotation_force_balance_blend=float(
                relative_rotation_force_balance_blend
            ),
        )
