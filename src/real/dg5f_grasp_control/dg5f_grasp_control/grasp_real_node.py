#!/usr/bin/env python3

import os
from pathlib import Path
from time import perf_counter, sleep, time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from dg5f_grasp_interfaces.msg import GraspDebug
from geometry_msgs.msg import Vector3Stamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, Float64MultiArray, Int32

from dg5f_grasp_control.config import RuntimeConfig
from dg5f_grasp_control.control_utils import pose_pd, publish_effort, zero_effort
from dg5f_grasp_control.friction import calc_friction, set_hand_side as set_friction_hand_side
from dg5f_grasp_control.grasp_controller import GraspController
from dg5f_grasp_control.hand_model import (
    FINGER_JOINT_INDEX,
    HAND_JOINT_NAMES,
    JOINT_COUNT,
)
from dg5f_grasp_control.kinematics import set_hand_side
from dg5f_grasp_control.mujoco_gravity import MujocoGravityCompensator
from dg5f_grasp_control.ros_debug import build_grasp_debug_message, build_yz_hold_diagnostics_data, format_yz_hold_log
from dg5f_grasp_control.rotation_timing import RotationPhaseTimer, phase_metrics


COMPENSATION_MODE_NAMES = ("FRICTION_ONLY", "GRAVITY_ONLY", "GRAVITY_FRICTION")


def compensation_effort(mode, gravity, friction):
    if mode == 0:
        return friction.copy()
    if mode == 1:
        return gravity.copy()
    if mode == 2:
        return gravity + friction
    raise ValueError(f"invalid compensation mode: {mode}")


def _default_model_path(hand_side):
    if hand_side == "right":
        share_dir = get_package_share_directory("dg5f_s_description")
        return os.path.join(share_dir, "urdf", "dg5fs_right_w_mount.urdf")

    share_dir = get_package_share_directory("dg5f_grasp_control")
    return os.path.join(share_dir, "models", "dg5fs_left_w_mount.xml")


def _declare_and_load_config(node):
    defaults = RuntimeConfig()
    node.declare_parameter("model_xml_path", "")
    for name, value in defaults.__dict__.items():
        node.declare_parameter(name, value)

    cfg = RuntimeConfig(**{
        name: node.get_parameter(name).value
        for name in defaults.__dict__.keys()
    })
    set_hand_side(cfg.hand_side)
    set_friction_hand_side(cfg.hand_side)
    model_path = node.get_parameter("model_xml_path").value
    return cfg, model_path or _default_model_path(cfg.hand_side)


class GraspRealRunner:
    """ROS/hardware adapter for the shared GraspController."""

    def __init__(self, node, cfg, model_xml_path):
        self.node = node
        self.cfg = cfg
        self.model_xml_path = model_xml_path

        self.hand_q = np.zeros(JOINT_COUNT, dtype=np.float64)
        self.hand_qdot = np.zeros(JOINT_COUNT, dtype=np.float64)
        self.got_state = False
        self.joint_velocity_valid = False
        self.last_joint_state_time = None
        self.pending_finger_count = None
        self.pending_pose_type = None
        self.pending_teaching_mode = None
        self.pending_teaching_compensation_mode = None
        self.pending_relative_rotation_rad = None
        self.pending_relative_translation_hand = None
        self.pending_continuous_rotation = None
        self.pending_joint_rotation_test = False
        self.rotation_hand_to_world = np.eye(3, dtype=np.float64)
        self.gravity_in_hand_frame = None
        self.last_debug_publish_time = 0.0

        self.teaching_mode = cfg.start_teaching_mode
        self.teaching_compensation_mode = 2
        self.teaching_hold_active = False
        self.teaching_hold_pose = np.zeros(JOINT_COUNT, dtype=np.float64)

        self.controller = GraspController(cfg, log=self._log_controller_event)
        timing_path = Path.home() / ".ros" / f"dg5f_{cfg.hand_side}_rotation_phase_metrics.csv"
        self.rotation_phase_timer = RotationPhaseTimer(timing_path)
        node.get_logger().debug(f"Rotation phase timing CSV: {timing_path}")
        self.gravity_comp = MujocoGravityCompensator(model_xml_path)
        self.controller.set_tactile_link_pose_provider(
            self.gravity_comp.tactile_link_pose
        )
        self.controller.set_tactile_contact_geometry_provider(
            self.gravity_comp.tactile_contact_geometry
        )

        self.pub = node.create_publisher(Float64MultiArray, cfg.effort_topic, 10)
        self.debug_pub = node.create_publisher(GraspDebug, cfg.debug_topic, 10)
        self.yz_diagnostics_pub = node.create_publisher(
            Float64MultiArray, f"{cfg.debug_topic}/yz_hold_diagnostics", 1)
        self.tactile_contact_pub = node.create_publisher(
            Float64MultiArray,
            f"/dg5f_grasp_control/{cfg.hand_side}/tactile_contact_points",
            10,
        )
        node.create_subscription(JointState, cfg.joint_state_topic, self.joint_cb, 10)
        tactile_topic = cfg.tactile_topic or f"/dg5f_s_{cfg.hand_side}/tactile_contacts"
        node.create_subscription(
            Float64MultiArray,
            tactile_topic,
            self.tactile_cb,
            10,
        )
        node.create_subscription(Int32, cfg.command_topic, self.command_cb, 10)
        prefix = "/dg5f_grasp_control/right" if cfg.hand_side == "right" else "/dg5f_grasp_control"
        node.create_subscription(Int32, cfg.pose_topic, self.pose_type_cb, 10)
        node.create_subscription(Float64, cfg.alpha1_topic, self.alpha1_cb, 10)
        node.create_subscription(
            Float64,
            cfg.relative_rotation_deg_topic,
            self.relative_rotation_deg_cb,
            10,
        )
        node.create_subscription(
            Vector3Stamped,
            cfg.relative_translation_topic,
            self.relative_translation_cb,
            10,
        )
        node.create_subscription(
            Bool,
            cfg.teaching_mode_topic,
            self.teaching_mode_cb,
            10,
        )
        node.create_subscription(
            Int32,
            cfg.compensation_mode_topic,
            self.compensation_mode_cb,
            10,
        )
        node.create_subscription(
            Bool,
            cfg.continuous_rotation_topic,
            self.continuous_rotation_cb,
            10,
        )
        node.create_subscription(
            Bool,
            f"/dg5f_grasp_control/{cfg.hand_side}/joint_rotation_test_cmd",
            self.joint_rotation_test_cb,
            10,
        )
        node.create_subscription(
            Int32,
            f"/dg5f_grasp_control/{cfg.hand_side}/blind_direction_toggle",
            self.blind_direction_toggle_cb,
            10,
        )
        node.create_subscription(
            Bool,
            f"/dg5f_grasp_control/{cfg.hand_side}/blind_tactile_mode",
            self.blind_tactile_mode_cb,
            10,
        )
        node.create_subscription(
            Float64MultiArray,
            cfg.rotation_matrix_topic,
            self.rotation_matrix_cb,
            10,
        )

    def joint_cb(self, msg):
        now = time()
        positions = dict(zip(msg.name, msg.position))
        new_q = self.hand_q.copy()
        for index, name in enumerate(HAND_JOINT_NAMES):
            if name in positions:
                new_q[index] = positions[name]

        velocities = dict(zip(msg.name, msg.velocity))
        qdot_raw = None
        if all(name in velocities for name in HAND_JOINT_NAMES):
            qdot_raw = np.array(
                [velocities[name] for name in HAND_JOINT_NAMES],
                dtype=np.float64,
            )

        if qdot_raw is not None:
            qdot_raw = np.array(
                qdot_raw,
                dtype=np.float64,
            )
            if not np.all(np.isfinite(qdot_raw)):
                qdot_raw = None

        self.joint_velocity_valid = qdot_raw is not None
        if qdot_raw is not None:
            alpha = float(np.clip(self.cfg.qdot_alpha, 0.0, 1.0))
            self.hand_qdot = (
                (1.0 - alpha) * self.hand_qdot + alpha * qdot_raw
            )
        else:
            self.hand_qdot.fill(0.0)

        self.hand_q = new_q
        self.got_state = True
        self.last_joint_state_time = now

    def tactile_cb(self, msg):
        data = np.asarray(msg.data, dtype=np.float64)
        if data.size < 25 or not np.all(np.isfinite(data[:25])):
            return
        self.controller.set_tactile_contacts(data[:25].reshape(5, 5))

    def command_cb(self, msg):
        if self.teaching_mode or self.pending_teaching_mode is True:
            self.node.get_logger().warn(
                "Ignore grasp_type command while Teaching Mode is active."
            )
            return

        command = int(msg.data)
        if command < -1 or command > 7:
            self.node.get_logger().warn(
                f"Ignore invalid grasp_type command: {command}. "
                "Use -1, 0, 1, 2, 3, 4, 5, 6, or 7."
            )
            return
        self.pending_finger_count = command

    def pose_type_cb(self, msg):
        if self.teaching_mode or self.pending_teaching_mode is True:
            self.node.get_logger().warn(
                "Ignore pose_type command while Teaching Mode is active."
            )
            return

        pose_type = int(msg.data)
        if pose_type not in self.controller.pose_type_targets:
            valid = ", ".join(map(str, self.controller.pose_type_targets))
            self.node.get_logger().warn(
                f"Ignore invalid pose_type command: {pose_type}. Use {valid}."
            )
            return
        self.pending_pose_type = pose_type

    def teaching_mode_cb(self, msg):
        enable = bool(msg.data)
        self.pending_teaching_mode = enable
        if enable:
            self.pending_teaching_compensation_mode = 2
            self.pending_relative_rotation_rad = None

    def compensation_mode_cb(self, msg):
        mode = int(msg.data)
        if mode not in range(len(COMPENSATION_MODE_NAMES)):
            self.node.get_logger().warn(
                f"Ignore invalid compensation mode: {mode}. Use 0, 1, or 2."
            )
            return
        self.pending_teaching_compensation_mode = mode
        self.pending_teaching_mode = True
        self.pending_relative_rotation_rad = None

    def continuous_rotation_cb(self, msg):
        enable = bool(msg.data)
        if enable and (
            self.teaching_mode or self.pending_teaching_mode is True
        ):
            self.node.get_logger().warn(
                "Ignore continuous rotation while Teaching Mode is active."
            )
            return
        self.pending_continuous_rotation = enable

    def joint_rotation_test_cb(self, msg):
        if not bool(msg.data):
            return
        if self.teaching_mode or self.pending_teaching_mode is True:
            self.node.get_logger().warn(
                "Ignore joint rotation test while Teaching Mode is active."
            )
            return
        self.pending_joint_rotation_test = True

    def blind_direction_toggle_cb(self, msg):
        if int(msg.data):
            self.controller.request_blind_direction_change()

    def blind_tactile_mode_cb(self, msg):
        self.controller.set_blind_use_tactile_feedback(bool(msg.data))

    def alpha1_cb(self, msg):
        if self.controller.continuous_rotation_active:
            self.node.get_logger().warn(
                "Ignore alpha1 command while continuous rotation is active."
            )
            return
        alpha1 = float(msg.data)
        try:
            self.controller.set_alpha1(alpha1)
        except ValueError as exc:
            self.node.get_logger().warn(f"Ignore invalid alpha1 command: {exc}")
            return
        self.cfg = self.controller.cfg
        self.node.get_logger().debug(f"Updated alpha1: {alpha1:.4f}")

    def relative_rotation_deg_cb(self, msg):
        if self.teaching_mode or self.pending_teaching_mode is True:
            self.node.get_logger().warn(
                "Ignore relative rotation command while Teaching Mode is active."
            )
            return
        if self.teaching_hold_active:
            self.node.get_logger().warn(
                "Ignore relative rotation command during Teaching Hold. "
                "Send a grasp_type command first."
            )
            return

        angle_deg = float(msg.data)
        if not np.isfinite(angle_deg) or angle_deg == 0.0:
            self.node.get_logger().warn(
                f"Ignore invalid relative rotation angle: {angle_deg}. "
                "Use a finite, non-zero value in degrees."
            )
            return

        self.pending_relative_rotation_rad = float(np.deg2rad(angle_deg))
        self.pending_relative_translation_hand = None
        self.node.get_logger().debug(
            f"Queued relative rotation: {angle_deg:.4f} deg "
            f"({self.pending_relative_rotation_rad:.6f} rad)"
        )

    def relative_translation_cb(self, msg):
        if self.teaching_mode or self.pending_teaching_mode is True:
            self.node.get_logger().warn(
                "Ignore relative translation command while Teaching Mode is active."
            )
            return
        if self.teaching_hold_active:
            self.node.get_logger().warn(
                "Ignore relative translation command during Teaching Hold. "
                "Send a grasp_type command first."
            )
            return

        delta = np.array(
            [msg.vector.x, msg.vector.y, msg.vector.z],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(delta)):
            self.node.get_logger().warn(
                "Ignore relative translation command: vector must be finite."
            )
            return

        frame_id = str(msg.header.frame_id).strip()
        if frame_id == "world":
            delta_hand = self.rotation_hand_to_world.T @ delta
        elif frame_id == self.cfg.debug_frame_id:
            delta_hand = delta
        else:
            self.node.get_logger().warn(
                "Ignore relative translation command: frame_id must be 'world' "
                f"or '{self.cfg.debug_frame_id}', got '{frame_id or '<empty>'}'."
            )
            return

        distance = float(np.linalg.norm(delta_hand))
        maximum = float(self.cfg.relative_translation_max_m)
        if distance <= 0.0 or distance > maximum + 1e-12:
            self.node.get_logger().warn(
                "Ignore relative translation command: norm must be within "
                f"(0, {maximum:.6f}] m, got {distance:.6f} m."
            )
            return

        self.pending_relative_rotation_rad = None
        self.pending_relative_translation_hand = delta_hand.copy()
        self.node.get_logger().debug(
            "Queued relative Cartesian translation: "
            f"frame={frame_id}, input_mm={np.round(1000.0 * delta, 3).tolist()}, "
            f"link_base_mm={np.round(1000.0 * delta_hand, 3).tolist()}"
        )

    def rotation_matrix_cb(self, msg):
        values = np.asarray(msg.data, dtype=np.float64)
        if values.size != 9 or not np.all(np.isfinite(values)):
            self.node.get_logger().warn(
                f"Ignore invalid rotation matrix command with {values.size} values. "
                "Send 9 finite values."
            )
            return

        rotation_hand_to_world = values.reshape(3, 3)
        self.rotation_hand_to_world = rotation_hand_to_world.copy()
        self.controller.set_rotation_hand_to_world(rotation_hand_to_world)
        gravity_world = np.array([0.0, 0.0, -9.81], dtype=np.float64)
        self.gravity_in_hand_frame = rotation_hand_to_world.T @ gravity_world
        self.node.get_logger().debug(
            "Updated hand gravity vector: "
            f"{np.round(self.gravity_in_hand_frame, 4).tolist()}"
        )

    def _apply_pending_teaching_mode(self):
        if self.pending_teaching_mode is None:
            return

        enable = self.pending_teaching_mode
        self.pending_teaching_mode = None

        if enable:
            mode = self.pending_teaching_compensation_mode
            self.pending_teaching_compensation_mode = None
            mode = 2 if mode is None else mode
            if self.teaching_mode and self.teaching_compensation_mode == mode:
                return

            entering_teaching = not self.teaching_mode
            self.teaching_mode = True
            self.teaching_compensation_mode = mode
            self.teaching_hold_active = False
            if entering_teaching:
                self.pending_finger_count = None
                self.pending_pose_type = None
                self.pending_relative_rotation_rad = None
                self.pending_relative_translation_hand = None
                self.pending_continuous_rotation = None
                self.controller.cancel_continuous_rotation()
                self.controller.cancel_relative_rotation()
                self.controller.cancel_relative_translation()
                self.controller.reset_grasp_position_reference()
                self.controller.cancel_card_grasp()
            self.node.get_logger().debug(
                f"[TEACHING_MODE] ON -> {COMPENSATION_MODE_NAMES[mode]}; "
                "grasp/pose commands are ignored"
            )
            return

        self.pending_teaching_compensation_mode = None
        if not self.teaching_mode:
            return

        self.teaching_mode = False
        self.teaching_hold_pose = self.hand_q.copy()
        self.teaching_hold_active = True
        self.node.get_logger().debug(
            "[TEACHING_MODE] OFF -> capture current pose and hold by PD; "
            "waiting for /grasp_type or /pose_type"
        )

    def _apply_pending_commands(self, now):
        pose_or_grasp_command_received = (
            self.pending_pose_type is not None
            or self.pending_finger_count is not None
        )
        if pose_or_grasp_command_received and self.teaching_hold_active:
            self.teaching_hold_active = False
            self.node.get_logger().debug("[TEACHING_HOLD] released by new grasp/pose command")

        if self.pending_pose_type is not None:
            pose_type = self.pending_pose_type
            self.pending_pose_type = None
            self.controller.apply_pose_type(pose_type, now)

        if self.pending_finger_count is not None:
            command = self.pending_finger_count
            self.pending_finger_count = None
            self.controller.apply_grasp_type(command, now)

        if self.pending_continuous_rotation is not None:
            enable = self.pending_continuous_rotation
            self.pending_continuous_rotation = None
            if enable:
                if self.controller.start_continuous_rotation(now):
                    self.node.get_logger().debug(
                        "Continuous rotation sequence started."
                    )
                else:
                    self.node.get_logger().warn(
                        "Continuous rotation requires right-hand "
                        "Pre-rotation, Pre-rotation 2, or its active 5F grasp."
                    )
            else:
                self.controller.stop_continuous_rotation(now)

        if self.pending_joint_rotation_test:
            self.pending_joint_rotation_test = False
            if not self.controller.start_joint_rotation_test(now):
                self.node.get_logger().warn(
                    "Joint rotation test requires a right-hand active grasp."
                )

        if self.pending_relative_rotation_rad is not None:
            angle_rad = self.pending_relative_rotation_rad
            self.pending_relative_rotation_rad = None
            angle_deg = float(np.rad2deg(angle_rad))
            try:
                accepted = self.controller.prepare_relative_rotation(angle_rad, now, ellipse=True)
            except ValueError as exc:
                self.node.get_logger().warn(
                    f"Relative rotation target rejected: {exc}"
                )
                return
            if accepted:
                self.node.get_logger().debug(
                    f"Stored relative rotation target: {angle_deg:.4f} deg"
                )
            else:
                self.node.get_logger().warn(
                    f"Relative rotation target rejected: {angle_deg:.4f} deg"
                )

        if self.pending_relative_translation_hand is not None:
            delta_hand = self.pending_relative_translation_hand.copy()
            self.pending_relative_translation_hand = None
            try:
                accepted = self.controller.prepare_relative_translation(
                    delta_hand,
                    now,
                )
            except ValueError as exc:
                self.node.get_logger().warn(
                    f"Relative translation target rejected: {exc}"
                )
                return
            delta_mm = np.round(1000.0 * delta_hand, 3).tolist()
            if accepted:
                self.node.get_logger().debug(
                    "Started relative Cartesian translation: "
                    f"link_base_mm={delta_mm}"
                )
            else:
                self.node.get_logger().warn(
                    "Relative translation target rejected: "
                    f"link_base_mm={delta_mm}"
                )

    def _maybe_publish_debug(
        self,
        now,
        output,
        controller_torques,
        commanded_efforts,
        *,
        unclipped_efforts,
        controller_state=None,
        controller_phase=None,
    ):
        publish_hz = float(self.cfg.debug_publish_hz)
        if publish_hz <= 0.0:
            return
        if now - self.last_debug_publish_time < 1.0 / publish_hz:
            return

        self.last_debug_publish_time = now
        message = build_grasp_debug_message(
            controller=self.controller,
            q=self.hand_q,
            output=output,
            controller_torques=controller_torques,
            commanded_efforts=commanded_efforts,
            stamp=self.node.get_clock().now().to_msg(),
            frame_id=self.cfg.debug_frame_id,
            teaching_mode=self.teaching_mode,
            controller_state=controller_state,
            controller_phase=controller_phase,
        )
        self.debug_pub.publish(message)
        diagnostics = Float64MultiArray()
        diagnostics.data = build_yz_hold_diagnostics_data(
            controller=self.controller, output=output, q=self.hand_q, qdot=self.hand_qdot,
            now=now, unclipped_efforts=unclipped_efforts, commanded_efforts=commanded_efforts,
            velocity_valid=self.joint_velocity_valid,
            joint_state_age=(now-self.last_joint_state_time if self.last_joint_state_time is not None else -1.))
        self.yz_diagnostics_pub.publish(diagnostics)
        points = Float64MultiArray()
        points.data = [
            float(v)
            for finger in range(1, 6)
            for v in self.controller.tactile_contact_points.get(
                finger, np.zeros(3, dtype=np.float64)
            )
        ]
        self.tactile_contact_pub.publish(points)

    def _log_controller_event(self, message):
        if any(word in message.lower() for word in
               ("invalid", "failed", "error", "rejected", "ignored", "timeout", "non-finite")):
            self.node.get_logger().warn(message)
        else:
            self.node.get_logger().debug(message)

    def _print_yz_diagnostics(self, now, output, unclipped_efforts, commanded_efforts):
        if (output is None or self.controller.pose_type != 6
                or self.controller.grasp_position_reference is None
                or len(self.controller.use_fingers) != 5):
            return
        data = build_yz_hold_diagnostics_data(
            controller=self.controller, output=output, q=self.hand_q, qdot=self.hand_qdot,
            now=now, unclipped_efforts=unclipped_efforts, commanded_efforts=commanded_efforts,
            velocity_valid=self.joint_velocity_valid,
            joint_state_age=(now-self.last_joint_state_time if self.last_joint_state_time is not None else -1.))
        print(format_yz_hold_log(data, status=self.controller.grasp_position_status,
                                phase=self.controller.relative_rotation_phase,
                                error=self.controller.grasp_position_error,
                                controller=self.controller), flush=True)

    def run(self):
        qdot = np.zeros(JOINT_COUNT, dtype=np.float64)
        last_log = 0.0

        print(f"[START] YZ torque diagnostics every {self.cfg.log_dt:.2f}s; torque commands in Nm, encoder speed in deg/s", flush=True)

        try:
            while rclpy.ok():
                loop_start = time()
                rclpy.spin_once(self.node, timeout_sec=0.0)

                if not self.got_state:
                    publish_effort(self.pub, np.zeros(JOINT_COUNT, dtype=np.float64))
                    sleep(0.05)
                    continue

                now = time()
                qdot = self.hand_qdot.copy()
                previous_pd_target = self.controller.inactive_pd_target.copy()

                self.controller.sync_joint_state(self.hand_q)
                if (
                    self.controller.state == "CARD_GRASP"
                    and (
                        self.last_joint_state_time is None
                        or now - float(self.last_joint_state_time)
                        > float(self.cfg.card_joint_state_timeout_sec)
                    )
                ):
                    self.node.get_logger().error(
                        "CARD grasp stopped: JointState is stale."
                    )
                    self.controller.apply_grasp_type(0, now)
                self._apply_pending_teaching_mode()
                if not self.teaching_mode:
                    self._apply_pending_commands(now)

                gravity = self.gravity_comp.compute(
                    self.hand_q,
                    gravity=self.gravity_in_hand_frame,
                )
                friction = calc_friction(
                    qdot,
                    scale=self.cfg.fric_scale,
                    tanh_k=self.cfg.fric_tanh_k,
                    limit=self.cfg.fric_limit,
                )

                output = None
                hold_pd = np.zeros(JOINT_COUNT, dtype=np.float64)
                hold_err = np.zeros(JOINT_COUNT, dtype=np.float64)

                if self.teaching_mode:
                    effort = compensation_effort(
                        self.teaching_compensation_mode,
                        gravity,
                        friction,
                    )
                    controller_torques = np.zeros(JOINT_COUNT, dtype=np.float64)
                elif self.teaching_hold_active:
                    # After Teaching Mode is turned off, capture and hold the
                    # taught pose until a new grasp_type or pose_type arrives.
                    hold_pd, hold_err = pose_pd(
                        self.teaching_hold_pose,
                        self.hand_q,
                        qdot,
                        kp=self.cfg.pose_kp,
                        kd=self.cfg.pose_kd,
                        limit=self.cfg.pose_pd_limit,
                    )
                    effort = gravity + friction + hold_pd
                    controller_torques = hold_pd
                else:
                    output = self.controller.step(self.hand_q, qdot, now)
                    effort = gravity + friction + output.tau
                    controller_torques = output.tau

                unclipped_effort = effort.copy()
                effort = np.clip(
                    effort,
                    -self.cfg.hand_limit,
                    self.cfg.hand_limit,
                )
                publish_effort(self.pub, effort)
                self._record_rotation_phase(previous_pd_target, qdot)

                if self.teaching_mode:
                    debug_state = COMPENSATION_MODE_NAMES[
                        self.teaching_compensation_mode
                    ]
                    debug_phase = "active"
                elif self.teaching_hold_active:
                    debug_state = "TEACHING_HOLD"
                    debug_phase = "holding"
                else:
                    debug_state = None
                    debug_phase = None
                self._maybe_publish_debug(
                    now,
                    output,
                    controller_torques,
                    effort,
                    unclipped_efforts=unclipped_effort,
                    controller_state=debug_state,
                    controller_phase=debug_phase,
                )

                if now - last_log >= self.cfg.log_dt:
                    last_log = now
                    self._print_yz_diagnostics(now, output, unclipped_effort, effort)

                sleep_time = self.cfg.dt - (time() - loop_start)
                if sleep_time > 0.0:
                    sleep(sleep_time)
        finally:
            print("[STOP] zero effort")
            zero_effort(self.pub)
            self.controller.close()
            self._record_rotation_phase(stop=True)

    def _record_rotation_phase(self, previous_pd_target=None, qdot=None, stop=False):
        if self.rotation_phase_timer is None:
            return
        phase = (
            self.controller.continuous_rotation_phase
            if self.controller.continuous_rotation_active
            and not (stop or self.teaching_mode or self.teaching_hold_active)
            else None
        )
        target_error_deg = None
        joint_velocity_rad_s = None
        previous_phase = self.rotation_phase_timer.phase
        if previous_phase is not None and previous_phase != phase:
            target = (
                self.controller.inactive_pd_target
                if previous_pd_target is None
                else previous_pd_target
            )
            target_error_deg, joint_velocity_rad_s = phase_metrics(
                previous_phase,
                self.hand_q,
                self.hand_qdot if qdot is None else qdot,
                target,
            )
        try:
            self.rotation_phase_timer.record(
                phase, perf_counter(), target_error_deg, joint_velocity_rad_s
            )
        except OSError as exc:
            self.node.get_logger().warn(f"Rotation phase timing disabled: {exc}")
            self.rotation_phase_timer = None


def main(args=None):
    rclpy.init(args=args)
    node = rclpy.create_node("grasp_real")
    try:
        cfg, model_xml_path = _declare_and_load_config(node)
        GraspRealRunner(node, cfg, model_xml_path).run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
