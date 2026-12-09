import unittest

import numpy as np
from builtin_interfaces.msg import Time

from dg5f_grasp_control.config import RuntimeConfig
from dg5f_grasp_control.grasp_controller import GraspController
from dg5f_grasp_control.grasp_policy import BASE_JOINT_TAU_LIMIT, GraspPolicy
from dg5f_grasp_control.hand_model import FINGER_JOINT_INDEX, GRASP_TAU_SIGN
from dg5f_grasp_control.kinematics import tip_jacobian
from dg5f_grasp_control.ros_debug import build_grasp_debug_message


FINGER_IDS = [1, 2, 3, 4, 5]


class GraspDebugTest(unittest.TestCase):
    def test_surface_feedback_reports_cached_slope_and_applied_mm(self):
        controller = GraspController(RuntimeConfig(), log=None)
        self.addCleanup(controller.close)
        controller.surface_feedback_snapshot_id = 7
        controller.surface_feedback_contact_points = np.arange(15, dtype=float).reshape(5, 3)/1000
        controller.grasp_position_reference = np.array([.1,.02,.09])
        controller.grasp_position_hold_active = True
        controller.grasp_position_error = np.array([.002,-.001,0.])
        controller.grasp_position_force = np.array([-.16,.08,0.])
        controller.grasp_position_rotation_scale = .4
        controller.grasp_position_status = "ACTIVE"
        controller.rotation_pointcloud_valid = True
        controller.rotation_pair_angle_valid = True
        controller.rotation_pair_angle_rad = .12
        controller.rotation_fit_rms_m = .003
        controller.rotation_fit_drive_scale = 2/3
        controller.surface_feedback_slope = .03
        controller.surface_feedback_final_valid = True
        controller.surface_feedback_offset_m = -.0017
        controller.surface_feedback_applied_m[1] = -.0016
        controller.surface_feedback_applied_valid[1] = True
        controller.surface_feedback_ik_status = "finger_2: PARTIAL"
        message = build_grasp_debug_message(controller=controller, q=np.zeros(20), output=None,
                                            controller_torques=np.zeros(20), commanded_efforts=np.zeros(20),
                                            stamp=Time(), frame_id="link_base")
        self.assertTrue(message.grasp_position_reference_valid)
        self.assertTrue(message.grasp_position_hold_active)
        self.assertAlmostEqual(message.grasp_position_reference.x,.1)
        self.assertAlmostEqual(message.grasp_position_error.y,-.001)
        self.assertAlmostEqual(message.grasp_position_force.x,-.16)
        self.assertAlmostEqual(message.grasp_position_rotation_scale,.4)
        self.assertEqual(message.grasp_position_status,"ACTIVE")
        self.assertTrue(message.rotation_pointcloud_valid)
        self.assertTrue(message.rotation_pair_angle_valid)
        self.assertAlmostEqual(message.rotation_pair_angle_rad, .12)
        self.assertAlmostEqual(message.rotation_fit_rms_m, .003)
        self.assertAlmostEqual(message.rotation_fit_drive_scale, 2/3)
        self.assertEqual(message.surface_feedback_snapshot_id, 7)
        np.testing.assert_allclose([[p.x, p.y, p.z] for p in message.surface_feedback_contact_points], controller.surface_feedback_contact_points)
        self.assertTrue(message.surface_feedback_valid)
        self.assertTrue(message.surface_feedback_final_valid)
        self.assertAlmostEqual(message.surface_feedback_slope, .03)
        self.assertAlmostEqual(message.surface_feedback_offset_m, -.0017)
        self.assertAlmostEqual(message.surface_feedback_applied_m[1], -.0016)
        self.assertTrue(message.surface_feedback_applied_valid[1])
        self.assertEqual(message.surface_feedback_ik_status, "finger_2: PARTIAL")

    def test_policy_force_decomposition_preserves_reference_torque(self):
        q = np.linspace(-0.15, 0.2, 20)
        policy = GraspPolicy([1, 2, 3, 4], RuntimeConfig())

        result = policy.calc_grasp_tau(q)
        expected_tau = np.zeros(20)
        for finger, force in result.total_forces.items():
            indices = FINGER_JOINT_INDEX[finger]
            expected_tau[indices] = tip_jacobian(q, finger).T @ force * GRASP_TAU_SIGN[indices]
        expected_tau = np.clip(expected_tau, -policy.cfg.groped_tau_limit, policy.cfg.groped_tau_limit)
        for index, limit in BASE_JOINT_TAU_LIMIT.items():
            expected_tau[index] = np.clip(expected_tau[index], -limit, limit)
        np.testing.assert_allclose(
            result.tau,
            expected_tau,
            rtol=0.0,
            atol=1e-11,
        )

        for finger in [1, 2, 3, 4]:
            component_sum = (
                result.grasp_forces[finger]
                + result.rotation_forces[finger]
                + result.center_hold_forces[finger]
                + result.collision_forces[finger]
            )
            np.testing.assert_allclose(
                result.total_forces[finger],
                component_sum,
                rtol=0.0,
                atol=1e-12,
            )

    def test_debug_message_uses_fixed_five_finger_layout(self):
        q = np.linspace(-0.05, 0.1, 20)
        controller = GraspController(RuntimeConfig(), log=None)
        controller.apply_grasp_type(4, now=1.0)
        output = controller.step(q, np.zeros(20), now=1.1)
        commanded_efforts = np.clip(output.tau, -7.5, 7.5)

        message = build_grasp_debug_message(
            controller=controller,
            q=q,
            output=output,
            controller_torques=output.tau,
            commanded_efforts=commanded_efforts,
            stamp=Time(sec=12, nanosec=34),
            frame_id="link_base",
        )

        self.assertEqual(list(message.finger_ids), FINGER_IDS)
        self.assertEqual(list(message.active_finger_ids), [1, 2, 3, 4])
        self.assertEqual(message.header.frame_id, "link_base")
        self.assertEqual(message.header.stamp.sec, 12)
        self.assertEqual(len(message.fingertip_positions), 5)
        self.assertEqual(len(message.alpha), 5)
        self.assertEqual(len(message.grasp_forces), 5)
        self.assertEqual(len(message.translation_forces), 5)
        self.assertEqual(len(message.rotation_forces), 5)
        self.assertEqual(len(message.collision_forces), 5)
        self.assertEqual(len(message.total_forces), 5)
        self.assertEqual(len(message.translation_torques), 20)
        self.assertEqual(len(message.inactive_collision_avoidance_offsets_rad), 5)
        self.assertEqual(len(message.inactive_collision_avoidance_active), 5)
        self.assertEqual(len(message.controller_torques), 20)
        self.assertEqual(len(message.commanded_efforts), 20)
        self.assertEqual(message.grasp_type, 4)
        self.assertEqual(message.pose_type, 1)
        self.assertFalse(message.teaching_mode)
        self.assertEqual(message.controller_state, "GROPED_GRASP")
        self.assertFalse(hasattr(message, "sphere_center"))
        self.assertFalse(hasattr(message, "sphere_radius_m"))

    def test_debug_message_reports_active_relative_rotation(self):
        q = np.linspace(-0.05, 0.1, 20)
        controller = GraspController(RuntimeConfig(), log=None)
        controller.apply_grasp_type(3, now=1.0)
        controller.step(q, np.zeros(20), now=1.0)
        self.assertTrue(
            controller.prepare_relative_rotation(np.deg2rad(10.0), now=1.0)
        )
        output = controller.step(q, np.zeros(20), now=1.1)

        message = build_grasp_debug_message(
            controller=controller,
            q=q,
            output=output,
            controller_torques=output.tau,
            commanded_efforts=output.tau,
            stamp=Time(),
            frame_id="link_base",
        )

        self.assertEqual(message.controller_phase, "rotating")
        self.assertEqual(message.relative_rotation_phase, "rotating")
        self.assertAlmostEqual(
            message.relative_rotation_target_rad,
            np.deg2rad(10.0),
        )
        self.assertAlmostEqual(message.relative_rotation_current_rad, 0.0)
        self.assertAlmostEqual(
            message.relative_rotation_error_rad,
            np.deg2rad(10.0),
        )
        self.assertGreater(message.relative_rotation_command_moment, 0.0)
        self.assertEqual(
            message.relative_rotation_control_mode,
            "cartesian_thumb_pivot_jacobian_transpose",
        )
        np.testing.assert_allclose(
            [
                message.relative_rotation_pivot.x,
                message.relative_rotation_pivot.y,
                message.relative_rotation_pivot.z,
            ],
            output.fingertip_positions[1],
            rtol=0.0,
            atol=0.0,
        )
        np.testing.assert_allclose(
            [
                message.relative_rotation_axis.x,
                message.relative_rotation_axis.y,
                message.relative_rotation_axis.z,
            ],
            [-1.0, 0.0, 0.0],
            rtol=0.0,
            atol=1e-12,
        )

    def test_debug_message_reports_active_translation_target_and_force(self):
        q = np.linspace(-0.05, 0.1, 20)
        controller = GraspController(RuntimeConfig(), log=None)
        controller.apply_grasp_type(3, now=1.0)
        initial = controller.step(q, np.zeros(20), now=1.0)
        delta = np.array([0.0, -0.004, 0.0], dtype=np.float64)
        self.assertTrue(
            controller.prepare_relative_translation(delta, now=1.1)
        )
        output = controller.step(q, np.zeros(20), now=1.2)

        message = build_grasp_debug_message(
            controller=controller,
            q=q,
            output=output,
            controller_torques=output.tau,
            commanded_efforts=output.tau,
            stamp=Time(),
            frame_id="link_base",
        )

        self.assertEqual(
            message.relative_translation_phase,
            "translating",
        )
        self.assertEqual(message.controller_phase, "translating")
        np.testing.assert_allclose(
            [
                message.relative_translation_target_centroid.x,
                message.relative_translation_target_centroid.y,
                message.relative_translation_target_centroid.z,
            ],
            initial.cg + delta,
            rtol=0.0,
            atol=1e-12,
        )
        self.assertGreater(
            np.linalg.norm(
                [
                    message.relative_translation_command_force.x,
                    message.relative_translation_command_force.y,
                    message.relative_translation_command_force.z,
                ]
            ),
            0.0,
        )
        self.assertEqual(len(message.translation_torques), 20)
        self.assertGreater(
            np.linalg.norm(message.translation_torques),
            0.0,
        )
        self.assertEqual(
            message.relative_translation_control_mode,
            "cartesian_fingertip_jacobian_transpose",
        )
        self.assertEqual(len(message.relative_translation_position_torques), 20)
        self.assertGreater(
            np.linalg.norm(message.relative_translation_position_torques),
            0.0,
        )
        np.testing.assert_allclose(
            message.relative_translation_position_torques,
            message.translation_torques,
            rtol=0.0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            [
                message.relative_translation_error.x,
                message.relative_translation_error.y,
                message.relative_translation_error.z,
            ],
            delta,
            rtol=0.0,
            atol=1e-12,
        )
