import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from dg5f_grasp_control.config import RuntimeConfig
from dg5f_grasp_control.grasp_controller import (
    BLIND_POSE_ROTATION_MIDDLE_KP_SCALE,
    BLIND_SEQUENCE_ROTATION_PD_INDICES,
    GraspController,
)
from dg5f_grasp_control.hand_model import FINGER_JOINT_INDEX
from dg5f_grasp_control.kinematics import set_hand_side, tip_position
from dg5f_grasp_control.ellipse_estimation import fit_ellipse_section
from dg5f_grasp_control.mujoco_gravity import MujocoGravityCompensator
from dg5f_grasp_control.poses import (
    RIGHT_HAND_BLIND_GRASP_INITIAL_POSE,
    RIGHT_HAND_BLIND_GRASP_REVERSE_ROTATION_POSE,
    RIGHT_HAND_CONTINUOUS_ROTATION_POSE,
)


class ContinuousRotationPoseSequenceTest(unittest.TestCase):
    def setUp(self):
        set_hand_side("right")

    def seed_pinky_center(self, controller):
        if controller.blind_pinky_reference_center is None:
            controller.sync_joint_state(RIGHT_HAND_BLIND_GRASP_INITIAL_POSE)
            points = np.array([tip_position(controller.hand_q, i) for i in range(1, 6)])
            section = fit_ellipse_section(points)
            self.assertIsNotNone(section)
            controller.blind_pinky_reference_center = section.center.copy()

    def finish_blind_motion(self, controller, fingers, now):
        starting_phase = controller.continuous_rotation_phase
        indices = np.concatenate([
            np.asarray(FINGER_JOINT_INDEX[finger], dtype=int)
            for finger in fingers
        ])
        controller.hand_qdot[indices] = 0.1
        controller._process_continuous_rotation(now)
        controller.hand_qdot[indices] = 0.0
        controller._process_continuous_rotation(now + 0.001)
        controller._process_continuous_rotation(now + 0.082)
        phase = controller.continuous_rotation_phase
        if phase == starting_phase and phase in ("blind_pinky_regrasp", "blind_reverse_pinky_regrasp"):
            for sample_time in np.arange(now+.132, now+.433, .05):
                controller._process_continuous_rotation(float(sample_time))
                if controller.continuous_rotation_phase != phase:
                    break

    def test_both_pre_rotation_poses_run_the_same_continuous_phases(self):
        observed = []
        for pose in (5, 6):
            controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
            self.addCleanup(controller.close)
            controller.apply_pose_type(pose, 1.)
            controller.sync_joint_state(controller.pose_type_targets[pose])
            self.assertTrue(controller.start_continuous_rotation(2.))
            phases = []
            for now in np.arange(2.01, 7., .05):
                controller._process_continuous_rotation(float(now))
                phases.append(controller.continuous_rotation_phase)
            self.assertTrue(all(phase.startswith("continuous_") for phase in phases))
            for name in ("middle", "ring_index", "thumb", "pinky"):
                self.assertIn("continuous_release_"+name, phases)
            self.assertTrue(controller.continuous_rotation_active)
            observed.append(phases)
        self.assertEqual(observed[0], observed[1])

    def test_direction_toggle_reverses_shared_sequence_after_current_group(self):
        for pose in (5, 6):
            controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
            self.addCleanup(controller.close)
            controller.apply_pose_type(pose, 1.)
            controller.start_continuous_rotation(2.)
            controller.request_blind_direction_change()
            controller.request_blind_direction_change()
            # Finish releasing/moving the current middle group before reversing.
            controller._process_continuous_rotation(2.+controller.cfg.continuous_rotation_release_sec+.001)
            self.assertEqual(controller.continuous_rotation_phase, "continuous_move_middle")
            self.assertEqual(controller.blind_rotation_direction, 1)
            now = controller.continuous_rotation_phase_started_at+controller.cfg.continuous_rotation_move_sec+.001
            controller._process_continuous_rotation(now)
            self.assertEqual(controller.continuous_rotation_phase, "continuous_release_pinky")
            self.assertEqual(controller.blind_rotation_direction, -1)
            controller._process_continuous_rotation(now+controller.cfg.continuous_rotation_release_sec+.001)
            self.assertEqual(controller.continuous_rotation_phase, "continuous_release_thumb")
            controller.request_blind_direction_change()
            now = controller.continuous_rotation_phase_started_at+controller.cfg.continuous_rotation_release_sec+.001
            controller._process_continuous_rotation(now)
            controller._process_continuous_rotation(now+controller.cfg.continuous_rotation_move_sec+.001)
            self.assertEqual(controller.blind_rotation_direction, 1)
            self.assertEqual(controller.continuous_rotation_phase, "continuous_release_pinky")

    def test_grasped_start_never_forces_a_pre_grasp_pose(self):
        for pose in (5, 6):
            controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
            self.addCleanup(controller.close)
            controller.apply_pose_type(pose, 1.)
            controller.apply_grasp_type(5, 1.5)
            with patch.object(controller, "apply_pose_type") as pose_command:
                self.assertTrue(controller.start_continuous_rotation(2.))
                pose_command.assert_not_called()
            self.assertEqual(controller.state, "GROPED_GRASP")
            self.assertEqual(controller.pose_type, pose)

    def test_joint_angles_no_longer_trigger_ball_drop(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.apply_pose_type(6, now=1.0)
        self.assertTrue(controller.start_continuous_rotation(now=2.0))
        q = np.zeros(20)
        for finger in (2, 3, 4):
            q[int(FINGER_JOINT_INDEX[finger][1])] = np.deg2rad(90.0)

        controller.step(q, np.zeros(20), now=2.01)

        self.assertTrue(controller.continuous_rotation_active)

    def test_joint_rotation_test_leaves_non_thumb_j4_grasp_only(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.apply_grasp_type(5, now=1.0)
        q = RIGHT_HAND_BLIND_GRASP_INITIAL_POSE - 0.05
        controller.sync_joint_state(q)

        self.assertTrue(controller.start_joint_rotation_test(now=2.0))
        output = controller.step(q, np.zeros(20), now=2.001)

        self.assertEqual(controller.use_fingers, [1, 2, 3, 4])
        controlled = np.array([
            *FINGER_JOINT_INDEX[1],
            *FINGER_JOINT_INDEX[2][:3],
            *FINGER_JOINT_INDEX[3][:3],
            *FINGER_JOINT_INDEX[4][:3],
        ])
        np.testing.assert_allclose(
            output.inactive_pd_target[controlled],
            RIGHT_HAND_BLIND_GRASP_INITIAL_POSE[controlled],
        )
        j4 = np.array([FINGER_JOINT_INDEX[finger][3] for finger in (2, 3, 4)])
        self.assertTrue(np.all(np.isnan(output.inactive_pd_target[j4])))
        np.testing.assert_allclose(output.tau[j4], output.grasp_tau[j4])

    def test_right_urdf_fused_tactile_tips_produce_contact_points(self):
        model_path = (
            Path(__file__).parents[3]
            / "vendor/dg5f_s_description/urdf/dg5fs_right_w_mount.urdf"
        )
        gravity = MujocoGravityCompensator(model_path)

        contacts = [
            gravity.tactile_contact_geometry(
                RIGHT_HAND_BLIND_GRASP_INITIAL_POSE, finger, 1.0, 1.0
            )
            for finger in range(1, 6)
        ]

        self.assertTrue(all(contact is not None for contact in contacts))

    def test_tactile_filter_warms_up_and_resets_for_released_finger(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        contacts = np.zeros((5, 5))

        for x in (10.0, 100.0, 12.0, 14.0):
            contacts[4] = [x, 2.0, 3.0, 4.0, 5.0]
            controller.set_tactile_contacts(contacts)
        np.testing.assert_allclose(controller.tactile_contacts[4], 0.0)

        contacts[4] = [13.0, 2.0, 3.0, 4.0, 5.0]
        controller.set_tactile_contacts(contacts)
        np.testing.assert_allclose(
            controller.tactile_contacts[4],
            [13.0, 2.0, 3.0, 4.0, 5.0],
        )
        contacts[4] = [15.0, 2.0, 3.0, 4.0, 5.0]
        controller.set_tactile_contacts(contacts)
        self.assertAlmostEqual(controller.tactile_contacts[4, 0], 13.4)

        controller._set_continuous_rotation_phase("blind_pinky_release", 1.0)
        controller.set_tactile_contacts(contacts)
        np.testing.assert_allclose(controller.tactile_contacts[4], 0.0)
        self.assertEqual(len(controller.tactile_sample_queues[4]), 0)

        controller._set_continuous_rotation_phase("blind_pinky_regrasp", 2.0)
        for x in (20.0, 22.0, 21.0, 24.0, 23.0):
            contacts[4] = [x, 2.0, 3.0, 4.0, 5.0]
            controller.set_tactile_contacts(contacts)
        np.testing.assert_allclose(
            controller.tactile_contacts[4],
            [22.0, 2.0, 3.0, 4.0, 5.0],
        )

        contacts[4] = [0.0, 0.0, 3.0, 4.0, 5.0]
        controller.set_tactile_contacts(contacts)
        np.testing.assert_allclose(controller.tactile_contacts[4], 0.0)
        self.assertEqual(len(controller.tactile_sample_queues[4]), 0)

    def make_controller(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.apply_pose_type(5, now=1.0)
        controller.sync_joint_state(controller.pose_type_targets[5])
        return controller

    def test_starts_only_from_right_pre_rotation(self):
        controller = self.make_controller()

        self.assertTrue(controller.start_continuous_rotation(now=2.0))
        self.assertEqual(
            controller.continuous_rotation_phase,
            "continuous_release_middle",
        )

        left = GraspController(RuntimeConfig(hand_side="left"), log=None)
        self.assertFalse(left.start_continuous_rotation(now=2.0))

    def test_pre_rotation_2_starts_shared_continuous_pose_control(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        self.addCleanup(controller.close)
        controller.apply_pose_type(6, 1.)
        self.assertTrue(controller.start_continuous_rotation(2.))
        self.assertEqual(controller.state, "PRE_GRASP_POSE")
        self.assertEqual(controller.pose_type, 6)
        self.assertEqual(controller.continuous_rotation_phase, "continuous_release_middle")
        self.assertFalse(controller.blind_direction_change_pending)

    def test_pre_rotation_2_active_grasp_uses_shared_continuous_path(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        self.addCleanup(controller.close)
        controller.apply_pose_type(6, 1.)
        controller.apply_grasp_type(5, 1.5)
        self.assertTrue(controller.start_continuous_rotation(2.))
        self.assertEqual(controller.state, "GROPED_GRASP")
        self.assertEqual(controller.pose_type, 6)
        self.assertEqual(controller.continuous_rotation_phase, "blind_grasp_settle")
        self.assertEqual(controller.use_fingers, [1, 2, 3, 4, 5])
        output = controller.step(controller.pose_type_targets[controller.pose_type]-.02, np.zeros(20), 2.01)
        self.assertTrue(np.all(np.isnan(output.inactive_pd_target)))
        np.testing.assert_array_equal(output.inactive_pd, np.zeros(20))
        self.assertGreater(np.linalg.norm(output.grasp_tau), 0.)

    def test_pre_rotation_active_grasp_uses_shared_continuous_path(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        self.addCleanup(controller.close)
        controller.apply_pose_type(5, 1.)
        controller.apply_grasp_type(5, 1.5)
        self.assertTrue(controller.start_continuous_rotation(2.))
        self.assertEqual(controller.state, "GROPED_GRASP")
        self.assertEqual(controller.continuous_rotation_phase, "blind_grasp_settle")
        self.assertEqual(controller.use_fingers, [1, 2, 3, 4, 5])
        output = controller.step(controller.pose_type_targets[controller.pose_type]-.02, np.zeros(20), 2.01)
        self.assertTrue(np.all(np.isnan(output.inactive_pd_target)))
        np.testing.assert_array_equal(output.inactive_pd, np.zeros(20))
        self.assertGreater(np.linalg.norm(output.grasp_tau), 0.)

    def test_pre_rotation_direction_change_request_is_not_cancelled_by_double_click(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.apply_pose_type(5, now=1.0)
        controller.apply_grasp_type(5, now=1.5)
        controller.start_continuous_rotation(now=2.0)

        controller.request_blind_direction_change()
        controller.request_blind_direction_change()

        self.assertTrue(controller.blind_direction_change_pending)

    def test_blind_sequence_rotates_without_middle_or_pinky(self):
        logs = []
        controller = GraspController(RuntimeConfig(hand_side="right"), log=logs.append)
        controller.apply_pose_type(6, now=1.0)
        initial = RIGHT_HAND_BLIND_GRASP_INITIAL_POSE.copy()
        controller.sync_joint_state(initial)
        controller.apply_grasp_type(5, 2., internal=True)
        controller.continuous_rotation_active = True
        controller._set_continuous_rotation_phase("blind_grasp_settle", 2.)

        controller._process_continuous_rotation(2.501)
        self.assertEqual(controller.continuous_rotation_phase, "blind_surface_estimate")
        self.assertEqual(controller.use_fingers, [1, 2, 3, 4, 5])
        with patch.object(controller, "_surface_slope_stable", return_value=True):
            controller._process_continuous_rotation(2.502)
            controller._process_continuous_rotation(2.7)
        self.assertEqual(controller.continuous_rotation_phase, "blind_middle_release")

        middle = np.asarray(FINGER_JOINT_INDEX[3], dtype=int)
        target = controller.continuous_rotation_pose_target
        self.assertEqual(controller.use_fingers, [1, 2, 4, 5])
        self.assertEqual(controller.continuous_rotation_phase, "blind_middle_release")
        self.assertTrue(np.all(np.isfinite(target[middle])))

        self.finish_blind_motion(controller, (3,), 2.701)
        self.assertEqual(controller.use_fingers, [1, 2, 3, 4, 5])
        self.assertEqual(controller.continuous_rotation_phase, "blind_middle_regrasp")

        self.finish_blind_motion(controller, (3,), 2.784)
        self.assertEqual(controller.use_fingers, [1, 3, 5])
        self.assertEqual(controller.continuous_rotation_phase, "blind_index_ring_release")

        pinky = np.asarray(FINGER_JOINT_INDEX[5], dtype=int)
        measured = initial.copy()
        measured[pinky[1:]] = [1.21, 0.91, 0.37]
        controller.sync_joint_state(measured)
        self.seed_pinky_center(controller)
        controller._start_blind_pinky_release(4.0)
        target = controller.continuous_rotation_pose_target
        self.assertEqual(controller.use_fingers, [1, 2, 3, 4])
        self.assertEqual(controller.continuous_rotation_phase, "blind_pinky_release")
        self.assertAlmostEqual(target[pinky[0]], measured[pinky[0]]-np.deg2rad(7.))
        np.testing.assert_allclose(target[pinky[1:]], controller.pose_type_targets[5][pinky[1:]])

        self.finish_blind_motion(controller, (5,), 4.001)
        self.assertEqual(controller.use_fingers, [1, 2, 4])
        self.assertEqual(controller.continuous_rotation_phase, "blind_pose_rotation")

        moving_qdot = np.zeros(20)
        moving_qdot[:16] = 0.1
        output = controller.step(
            controller.pose_type_targets[6], moving_qdot, 4.182
        )
        controlled = np.array([
            *FINGER_JOINT_INDEX[1],
            *FINGER_JOINT_INDEX[2][:3],
            *FINGER_JOINT_INDEX[4][:3],
        ])
        np.testing.assert_allclose(
            output.inactive_pd_target[controlled],
            RIGHT_HAND_BLIND_GRASP_INITIAL_POSE[controlled],
        )
        middle_target = RIGHT_HAND_BLIND_GRASP_INITIAL_POSE[middle].copy()
        middle_target[1:3] -= np.deg2rad(2.0)
        np.testing.assert_allclose(
            output.inactive_pd_target[middle],
            middle_target,
        )
        j4 = np.array([FINGER_JOINT_INDEX[finger][3] for finger in (2, 4)])
        self.assertTrue(np.all(np.isnan(output.inactive_pd_target[j4])))
        np.testing.assert_allclose(output.tau[j4], output.grasp_tau[j4])
        np.testing.assert_allclose(output.inactive_pd_target[pinky], target[pinky])

        controller._start_blind_regrasp(3, now=4.3)
        self.assertEqual(controller.use_fingers, [1, 2, 3, 4, 5])

    def test_blind_direction_change_during_release_switches_same_release(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.apply_pose_type(6, now=1.0)
        controller.sync_joint_state(RIGHT_HAND_BLIND_GRASP_INITIAL_POSE)
        controller.start_continuous_rotation(now=2.0)

        self.seed_pinky_center(controller)
        controller._start_blind_pinky_release(now=2.5)
        controller.request_blind_direction_change()
        controller._process_continuous_rotation(2.55)

        self.assertEqual(controller.blind_rotation_direction, -1)
        self.assertEqual(controller.continuous_rotation_phase, "blind_pinky_release")
        self.assertEqual(controller.use_fingers, [1, 2, 3, 4])

        controller.blind_rotation_direction = 1
        controller._start_blind_index_ring_release(now=3.0)
        controller.request_blind_direction_change()
        controller._process_continuous_rotation(3.01)

        self.assertEqual(controller.blind_rotation_direction, -1)
        self.assertEqual(
            controller.continuous_rotation_phase,
            "blind_index_ring_release",
        )

    def test_direction_change_does_not_insert_estimation_phases(self):
        for initial_direction in (1, -1):
            controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
            controller.apply_pose_type(6, now=1.0)
            controller.start_continuous_rotation(now=2.0)
            controller.blind_rotation_direction = initial_direction
            controller._start_blind_thumb_release(now=3.0)

            controller.request_blind_direction_change()
            controller._process_continuous_rotation(3.01)

            self.assertEqual(controller.blind_rotation_direction, -initial_direction)
            self.assertEqual(controller.continuous_rotation_phase, "blind_thumb_release")

    def test_direction_change_during_pose_rotation_reverses_in_place(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.apply_pose_type(6, now=1.0)
        controller.apply_grasp_type(5, 2., internal=True)
        controller.continuous_rotation_active = True
        controller.continuous_rotation_pose_target = controller.hand_q.copy()
        self.seed_pinky_center(controller)
        controller._start_blind_pinky_release(now=2.1)
        controller._start_blind_pose_rotation(2.2)

        controller.request_blind_direction_change()
        controller._process_continuous_rotation(2.25)

        self.assertEqual(controller.blind_rotation_direction, -1)
        self.assertEqual(controller.continuous_rotation_phase, "blind_pose_rotation")
        self.assertEqual(controller.continuous_rotation_phase_started_at, 2.25)
        self.assertEqual(controller.use_fingers, [1, 2, 4])
        output = controller.step(np.zeros(20), np.zeros(20), now=2.251)
        controlled = np.array([
            *FINGER_JOINT_INDEX[1],
            *FINGER_JOINT_INDEX[2][:3],
            *FINGER_JOINT_INDEX[4][:3],
        ])
        np.testing.assert_allclose(
            output.inactive_pd_target[controlled],
            RIGHT_HAND_BLIND_GRASP_REVERSE_ROTATION_POSE[controlled],
        )
        middle = np.asarray(FINGER_JOINT_INDEX[3], dtype=int)
        middle_target = RIGHT_HAND_BLIND_GRASP_REVERSE_ROTATION_POSE[middle].copy()
        middle_target[1:3] -= np.deg2rad(2.0)
        np.testing.assert_allclose(output.inactive_pd_target[middle], middle_target)
        j4 = np.array([FINGER_JOINT_INDEX[finger][3] for finger in (2, 4)])
        self.assertTrue(np.all(np.isnan(output.inactive_pd_target[j4])))

    def test_blind_direction_change_after_regrasp_repeats_same_group(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.sync_joint_state(RIGHT_HAND_BLIND_GRASP_INITIAL_POSE)
        controller.apply_pose_type(6, now=1.0)
        controller.start_continuous_rotation(now=2.0)
        controller.continuous_rotation_pose_target = (
            RIGHT_HAND_BLIND_GRASP_INITIAL_POSE.copy()
        )

        controller._start_blind_regrasp(3, now=2.5)
        controller.request_blind_direction_change()
        self.finish_blind_motion(controller, (5,), 2.501)

        self.assertEqual(controller.continuous_rotation_phase, "blind_pinky_release")
        self.assertEqual(controller.blind_rotation_direction, -1)

    def test_reverse_pinky_regrasp_advances_directly_to_thumb_release(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.sync_joint_state(RIGHT_HAND_BLIND_GRASP_INITIAL_POSE)
        controller.continuous_rotation_active = True
        controller.blind_rotation_direction = -1
        controller.continuous_rotation_pose_target = np.zeros(20)
        controller._start_blind_regrasp(3, now=2.)
        self.finish_blind_motion(controller, (5,), 2.001)
        self.assertEqual(controller.continuous_rotation_phase, "blind_thumb_release")
        controller._start_blind_regrasp(0, now=3.)
        self.finish_blind_motion(controller, (3,), 3.001)
        self.assertEqual(controller.continuous_rotation_phase, "blind_pinky_release")

    def test_release_is_relative_to_current_joint_state(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        measured = np.linspace(-0.4, 0.4, 20)
        controller.sync_joint_state(measured)

        for direction in (1, -1):
            controller.blind_rotation_direction = direction
            for finger, delta_deg in (
                (2, [-2.0, 2.0, 2.0] if direction > 0 else [-15.0, 2.0, 2.0]),
                (3, [0.0, -5.0, 0.0]),
                (4, [-15.0, 2.0, 2.0] if direction > 0 else [-2.0, 2.0, 2.0]),
            ):
                indices = np.asarray(FINGER_JOINT_INDEX[finger], dtype=int)
                target = controller._blind_release_target(finger)
                self.assertAlmostEqual(
                    target[0],
                    (
                        measured[indices[0]] - np.deg2rad(
                            11.4 if finger == 4 else 19.0
                        )
                        if direction > 0
                        else measured[indices[0]] + np.deg2rad(
                            13.3 if finger == 2 else 19.0
                        )
                    ),
                )
                np.testing.assert_allclose(
                    target[1:4],
                    measured[indices[1:4]] + np.deg2rad(delta_deg),
                )

    def test_j1_release_uses_configured_angle_without_shape_estimation(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        q = np.linspace(-.4, .4, 20)
        controller.sync_joint_state(q)
        for direction in (-1, 1):
            controller.blind_rotation_direction = direction
            for finger in (2, 3, 4):
                idx = FINGER_JOINT_INDEX[finger][0]
                degrees = (-11.4 if finger == 4 else -19.) if direction > 0 else (13.3 if finger == 2 else 19.)
                self.assertAlmostEqual(controller._blind_release_target(finger)[0] - q[idx], np.deg2rad(degrees))

    def test_tactile_points_remain_available_without_object_shape_model(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.set_blind_use_tactile_feedback(True)
        controller.apply_grasp_type(4, 1.)
        points = {i: np.array([.1, i * .01, .02]) for i in (1, 2, 3, 4)}
        controller.set_tactile_contact_geometry_provider(lambda q, i, x, y: (points[i], np.array([1., 0., 0.])))
        for _ in range(5):
            controller.set_tactile_contacts(np.ones((5, 5)))
        controller._update_tactile_contact_points()
        self.assertEqual(set(controller.tactile_contact_points), set(points))
        for i in points:
            np.testing.assert_allclose(controller.tactile_contact_points[i], points[i])

    def test_reverse_thumb_release_uses_supplied_target(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.blind_rotation_direction = -1
        thumb = np.asarray(FINGER_JOINT_INDEX[1], dtype=int)

        controller._start_blind_thumb_release(now=2.0)
        target = controller.continuous_rotation_pose_target[thumb]

        np.testing.assert_allclose(
            target,
            [0.3238, -1.3102, -np.deg2rad(4.0), -np.deg2rad(4.0)],
        )

    def test_forward_thumb_release_uses_supplied_target(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        thumb = np.asarray(FINGER_JOINT_INDEX[1], dtype=int)
        middle = np.asarray(FINGER_JOINT_INDEX[3], dtype=int)
        ring = np.asarray(FINGER_JOINT_INDEX[4], dtype=int)
        measured = np.linspace(-0.2, 0.2, 20)
        controller.sync_joint_state(measured)

        controller._start_blind_thumb_release(now=2.0)

        self.assertEqual(controller.use_fingers, [2, 5])
        np.testing.assert_allclose(
            controller.continuous_rotation_pose_target[thumb],
            [
                0.1168,
                -1.6596,
                measured[thumb[2]] - np.deg2rad(4.0),
                measured[thumb[3]] - np.deg2rad(4.0),
            ],
        )
        np.testing.assert_allclose(
            controller.continuous_rotation_pose_target[middle],
            measured[middle],
        )
        np.testing.assert_allclose(
            controller.continuous_rotation_pose_target[ring],
            measured[ring],
        )
        controller._start_blind_regrasp(2, now=2.2)
        self.assertEqual(controller.use_fingers, [1, 2, 3, 4, 5])

    def test_pinky_regrasp_uses_blind_grasp_without_pose_pd(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.continuous_rotation_active = True
        controller.continuous_rotation_pose_target = np.zeros(20)
        controller._start_blind_regrasp(3, now=2.0)
        pinky = np.asarray(FINGER_JOINT_INDEX[5], dtype=int)

        output = controller.step(np.zeros(20), np.zeros(20), now=2.001)

        self.assertEqual(controller.use_fingers, [1, 2, 3, 4, 5])
        self.assertEqual(controller.policy.cfg.alpha1, controller.cfg.alpha1)
        self.assertTrue(np.all(np.isnan(output.inactive_pd_target[pinky])))
        np.testing.assert_allclose(output.inactive_pd[pinky], 0.0)
        self.assertTrue(np.any(np.abs(output.grasp_tau[pinky]) > 0.0))
        middle = np.asarray(FINGER_JOINT_INDEX[3], dtype=int)
        self.assertTrue(np.all(np.isnan(output.inactive_pd_target[middle])))
        self.assertTrue(np.any(np.abs(output.grasp_tau[middle]) > 0.0))
        controller.sync_joint_state(RIGHT_HAND_BLIND_GRASP_INITIAL_POSE)
        self.finish_blind_motion(controller, (5,), 2.201)
        self.assertEqual(
            controller.continuous_rotation_phase,
            "blind_middle_release",
        )

    def test_reverse_pose_rotation_uses_supplied_non_pinky_target(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        np.testing.assert_allclose(
            RIGHT_HAND_BLIND_GRASP_REVERSE_ROTATION_POSE,
            [
                0.1600, -1.5956, -0.0031, 0.9427,
                -0.6014, 0.8062, 0.6217, 0.4442,
                -0.2934, 0.3152, 1.4038, -0.4492,
                -0.0522, 0.6980, 0.3691, 0.5243,
                0.8022, 1.2627, 0.7718, 0.5074,
            ],
        )
        controller.apply_pose_type(6, now=1.0)
        controller.apply_grasp_type(5, 2., internal=True)
        controller.continuous_rotation_active = True
        controller.continuous_rotation_pose_target = controller.hand_q.copy()
        controller.blind_rotation_direction = -1
        self.seed_pinky_center(controller)
        controller._start_blind_pinky_release(now=3.0)
        controller._process_continuous_rotation(3.501)

        output = controller.step(
            controller.pose_type_targets[6],
            np.zeros(20),
            now=3.502,
        )

        controlled = np.array([
            *FINGER_JOINT_INDEX[1],
            *FINGER_JOINT_INDEX[2][:3],
            *FINGER_JOINT_INDEX[4][:3],
        ])
        np.testing.assert_allclose(
            output.inactive_pd_target[controlled],
            RIGHT_HAND_BLIND_GRASP_REVERSE_ROTATION_POSE[controlled],
        )

    def test_thumb_release_clamps_invalid_j1_target_to_urdf_limit(self):
        controller = GraspController(RuntimeConfig(hand_side="right", blind_thumb_j1_target_rad=1.), log=None)
        controller._start_blind_thumb_release(1.)
        idx = FINGER_JOINT_INDEX[1][0]
        self.assertEqual(controller.continuous_rotation_pose_target[idx], .9250245036)

    def test_blind_release_advances_after_joint_velocity_stays_low(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.continuous_rotation_active = True
        self.seed_pinky_center(controller)
        controller._start_blind_pinky_release(now=1.0)
        pinky = np.asarray(FINGER_JOINT_INDEX[5], dtype=int)

        controller._process_continuous_rotation(1.001)
        controller.hand_qdot[pinky] = 0.1
        controller._process_continuous_rotation(1.002)
        self.assertEqual(controller.continuous_rotation_phase, "blind_pinky_release")

        controller.hand_qdot[pinky] = 0.0
        controller._process_continuous_rotation(1.003)
        controller._process_continuous_rotation(1.084)

        self.assertEqual(controller.continuous_rotation_phase, "blind_pose_rotation")

    def test_regrasp_advances_after_eighty_percent_speed_drop_without_shape_model(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        thumb = np.asarray(FINGER_JOINT_INDEX[1], dtype=int)
        controller._set_continuous_rotation_phase("blind_thumb_regrasp", 1.)
        controller.hand_qdot[thumb] = .2
        self.assertFalse(controller._blind_motion_ready(1.01, (1,), 1.))
        controller.hand_qdot[thumb] = .039
        self.assertTrue(controller._blind_motion_ready(1.09, (1,), 1.))

    def test_pinky_regrasp_waits_for_ninety_five_percent_speed_drop(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.sync_joint_state(RIGHT_HAND_BLIND_GRASP_INITIAL_POSE)
        controller.apply_grasp_type(5, 1.9)
        controller.continuous_rotation_active = True
        controller.continuous_rotation_pose_target = np.zeros(20)
        controller._set_continuous_rotation_phase("blind_pinky_regrasp", 2.0)
        fingers = np.concatenate([
            FINGER_JOINT_INDEX[3],
            FINGER_JOINT_INDEX[5],
        ])

        controller.hand_qdot[fingers] = 0.2
        controller._process_continuous_rotation(2.01)
        controller.hand_qdot[fingers] = 0.011
        controller._process_continuous_rotation(2.09)
        self.assertEqual(controller.continuous_rotation_phase, "blind_pinky_regrasp")

        controller.hand_qdot[fingers] = 0.009
        controller._process_continuous_rotation(2.091)
        self.assertEqual(controller.continuous_rotation_phase, "blind_pinky_regrasp")
        for sample_time in np.arange(2.141, 2.342, .05):
            controller._process_continuous_rotation(float(sample_time))
            if controller.continuous_rotation_phase != "blind_pinky_regrasp":
                break
        self.assertEqual(
            controller.continuous_rotation_phase,
            "blind_middle_release",
        )

    def test_pose_rotation_aligns_all_four_fingers_before_pinky_regrasp(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.apply_grasp_type(5, now=0.5, internal=True)
        controller.continuous_rotation_active = True
        controller.continuous_rotation_pose_target = np.zeros(20)
        controller._start_blind_pose_rotation(now=1.0)

        self.finish_blind_motion(controller, (1, 2, 3, 4), 1.001)
        self.assertEqual(controller.continuous_rotation_phase, "blind_pose_alignment")

        output = controller.step(np.zeros(20), np.zeros(20), now=1.085)
        np.testing.assert_allclose(
            output.inactive_pd_target[:16],
            RIGHT_HAND_BLIND_GRASP_INITIAL_POSE[:16],
        )

        self.finish_blind_motion(controller, (1, 2, 3, 4), 1.086)
        self.assertEqual(controller.continuous_rotation_phase, "blind_pinky_regrasp")

    def test_pose_rotation_uses_weaker_middle_kp_only(self):
        controller = GraspController(
            RuntimeConfig(
                hand_side="right",
                blind_grasp_pre_rotation_pose_kp=1.0,
                blind_grasp_pre_rotation_pose_kd=0.0,
                pre_rotation_pose_pd_limit=10.0,
            ),
            log=None,
        )
        controller.apply_grasp_type(5, now=0.5, internal=True)
        controller.continuous_rotation_active = True
        controller.continuous_rotation_pose_target = np.zeros(20)
        controller._start_blind_pose_rotation(now=1.0)
        middle = np.asarray(FINGER_JOINT_INDEX[3], dtype=int)

        output = controller.step(np.zeros(20), np.zeros(20), now=1.001)

        np.testing.assert_allclose(
            output.inactive_pd[middle],
            BLIND_POSE_ROTATION_MIDDLE_KP_SCALE
            * controller.continuous_rotation_pose_target[middle],
        )

    def test_pre_rotation_2_initial_targets_do_not_alias_pre_rotation(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        self.addCleanup(controller.close)
        controller.apply_pose_type(6, 1.)
        controller.start_continuous_rotation(2.)
        target = controller.continuous_rotation_pose_target
        np.testing.assert_array_equal(target[:8], controller.pose_type_targets[6][:8])
        np.testing.assert_array_equal(target[12:], controller.pose_type_targets[6][12:])
        controller.continuous_rotation_group_index = 3
        controller._start_continuous_release(3.)
        np.testing.assert_array_equal(controller.continuous_rotation_pose_target[:16], controller.pose_type_targets[6][:16])
        self.assertFalse(np.shares_memory(controller.continuous_rotation_pose_target, controller.pose_type_targets[6]))

    def test_first_forward_thumb_regrasp_captures_reverse_base_pose(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.apply_pose_type(6, now=1.0)
        controller.continuous_rotation_active = True
        controller.continuous_rotation_pose_target = np.zeros(20)
        controller._start_blind_regrasp(2, now=1.1)
        captured = RIGHT_HAND_BLIND_GRASP_INITIAL_POSE + np.linspace(-0.01, 0.01, 20)
        controller.sync_joint_state(captured)

        controller._process_continuous_rotation(1.381)

        np.testing.assert_allclose(controller.blind_reverse_base_q, captured)
        self.assertEqual(controller.continuous_rotation_phase, "blind_pinky_release")
        controller.blind_rotation_direction = -1
        np.testing.assert_allclose(controller._blind_rotation_pose_target(), captured)

    def test_one_thumb_missed_rotation_uses_thumb_down_pose(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.set_blind_use_tactile_feedback(True)
        controller.apply_pose_type(6, now=1.0)
        controller.start_continuous_rotation(now=2.0)
        no_contacts = np.zeros((5, 5))

        controller._set_continuous_rotation_phase("blind_pose_rotation", 3.0)
        controller.set_tactile_contacts(no_contacts)
        controller._set_continuous_rotation_phase("blind_pinky_regrasp", 3.3)

        controller._start_blind_thumb_release(now=5.0)
        thumb = np.asarray(FINGER_JOINT_INDEX[1], dtype=int)
        np.testing.assert_allclose(
            controller.continuous_rotation_pose_target[thumb],
            [0.0799, -1.6336, -np.deg2rad(4.0), -np.deg2rad(4.0)],
        )
        controller.blind_rotation_direction = -1
        controller._start_blind_thumb_release(now=6.0)
        np.testing.assert_allclose(
            controller.continuous_rotation_pose_target[thumb],
            [0.3368, -1.3441, -np.deg2rad(4.0), -np.deg2rad(4.0)],
        )

    def test_default_mode_ignores_missing_thumb_tactile(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        self.assertFalse(controller.blind_use_tactile_feedback)
        controller.apply_pose_type(6, now=1.0)
        controller.start_continuous_rotation(now=2.0)

        controller._set_continuous_rotation_phase("blind_pose_rotation", 3.0)
        controller._set_continuous_rotation_phase("blind_pinky_regrasp", 3.3)
        self.assertEqual(controller.blind_thumb_missed_rotation_count, 0)

        expected = controller._blind_thumb_release_target()
        controller.blind_thumb_missed_rotation_count = 1
        controller._start_blind_thumb_release(now=5.0)
        thumb = np.asarray(FINGER_JOINT_INDEX[1], dtype=int)
        target = controller.continuous_rotation_pose_target[thumb]
        np.testing.assert_allclose(target[:2], expected[:2])
        np.testing.assert_allclose(target[2:], -np.deg2rad([4.0, 4.0]))

    def test_any_thumb_contact_during_rotation_resets_missed_count(self):
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        controller.set_blind_use_tactile_feedback(True)
        controller.blind_thumb_missed_rotation_count = 1
        controller._set_continuous_rotation_phase("blind_pose_rotation", 1.0)
        controller.set_tactile_contacts(np.zeros((5, 5)))
        contacts = np.zeros((5, 5))
        contacts[0, 0] = 1.0
        controller.set_tactile_contacts(contacts)
        controller._set_continuous_rotation_phase("blind_pinky_regrasp", 1.3)

        self.assertEqual(controller.blind_thumb_missed_rotation_count, 0)

    def test_supplied_pose_values(self):
        np.testing.assert_allclose(
            RIGHT_HAND_CONTINUOUS_ROTATION_POSE,
            [
                0.7660, -1.3130, 0.5590, 0.4587,
                -0.2552, 0.9154, 0.5842, 0.2882,
                -0.1162, 0.6428, 0.5979, 0.2505,
                0.0005, 0.6575, 0.5683, 0.2827,
                0.8777, 0.7625, 0.5538, 0.2868,
            ],
        )

    def test_release_joint_targets_move_open(self):
        controller = self.make_controller()
        pre_rotation = controller.pose_type_targets[5].copy()
        controller.start_continuous_rotation(now=2.0)

        middle_j1 = FINGER_JOINT_INDEX[3][0]
        middle_j2 = FINGER_JOINT_INDEX[3][1]
        middle_j3 = FINGER_JOINT_INDEX[3][2]
        self.assertAlmostEqual(
            controller.continuous_rotation_pose_target[middle_j1],
            RIGHT_HAND_CONTINUOUS_ROTATION_POSE[middle_j1],
        )
        self.assertAlmostEqual(
            controller.continuous_rotation_pose_target[middle_j2],
            pre_rotation[middle_j2] - np.deg2rad(15.0),
        )
        self.assertAlmostEqual(
            controller.continuous_rotation_pose_target[middle_j3],
            pre_rotation[middle_j3] + np.deg2rad(15.0),
        )

        controller.continuous_rotation_group_index = 1
        controller.continuous_rotation_pose_target = pre_rotation.copy()
        controller._start_continuous_release(now=2.5)
        for finger in (4, 2):
            joint_1 = FINGER_JOINT_INDEX[finger][0]
            joint_2 = FINGER_JOINT_INDEX[finger][1]
            joint_3 = FINGER_JOINT_INDEX[finger][2]
            joint_2_release_deg = 30.0 if finger == 4 else 20.0
            self.assertAlmostEqual(
                controller.continuous_rotation_pose_target[joint_1],
                RIGHT_HAND_CONTINUOUS_ROTATION_POSE[joint_1],
            )
            self.assertAlmostEqual(
                controller.continuous_rotation_pose_target[joint_2],
                pre_rotation[joint_2] - np.deg2rad(joint_2_release_deg),
            )
            self.assertAlmostEqual(
                controller.continuous_rotation_pose_target[joint_3],
                pre_rotation[joint_3] + np.deg2rad(20.0),
            )

        controller.continuous_rotation_group_index = 2
        controller.continuous_rotation_pose_target = pre_rotation.copy()
        controller._start_continuous_release(now=3.0)
        thumb_j2 = FINGER_JOINT_INDEX[1][1]
        thumb_j3 = FINGER_JOINT_INDEX[1][2]
        self.assertAlmostEqual(
            controller.continuous_rotation_pose_target[thumb_j2],
            pre_rotation[thumb_j2] - np.deg2rad(20.0),
        )
        self.assertAlmostEqual(
            controller.continuous_rotation_pose_target[thumb_j3],
            pre_rotation[thumb_j3] - np.deg2rad(15.0),
        )

        controller.continuous_rotation_group_index = 3
        before_pinky = RIGHT_HAND_CONTINUOUS_ROTATION_POSE.copy()
        controller.continuous_rotation_pose_target = before_pinky.copy()
        controller._start_continuous_release(now=4.0)
        pinky_j1 = FINGER_JOINT_INDEX[5][0]
        pinky_j2 = FINGER_JOINT_INDEX[5][1]
        self.assertAlmostEqual(
            controller.continuous_rotation_pose_target[pinky_j1],
            before_pinky[pinky_j1] - np.deg2rad(15.0),
        )
        self.assertAlmostEqual(
            controller.continuous_rotation_pose_target[pinky_j2],
            before_pinky[pinky_j2],
        )
        for finger in range(1, 5):
            indices = np.asarray(FINGER_JOINT_INDEX[finger], dtype=int)
            np.testing.assert_allclose(
                controller.continuous_rotation_pose_target[indices],
                pre_rotation[indices],
            )

    def test_sequence_moves_groups_then_returns_and_repeats(self):
        controller = self.make_controller()
        pre_rotation = controller.pose_type_targets[5].copy()
        controller.start_continuous_rotation(now=2.0)

        schedule = (
            (2.21, "continuous_move_middle"),
            (2.52, "continuous_release_ring_index"),
            (2.73, "continuous_move_ring_index"),
            (3.04, "continuous_release_thumb"),
            (3.25, "continuous_move_thumb"),
            (3.56, "continuous_release_pinky"),
            (3.77, "continuous_release_middle"),
        )
        for now, phase in schedule:
            controller._process_continuous_rotation(now)
            self.assertEqual(controller.continuous_rotation_phase, phase)

        pinky_j1 = FINGER_JOINT_INDEX[5][0]
        self.assertAlmostEqual(
            controller.continuous_rotation_pose_target[pinky_j1],
            pre_rotation[pinky_j1],
        )

    def test_each_move_uses_supplied_pose_for_that_group(self):
        controller = self.make_controller()
        controller.start_continuous_rotation(now=2.0)

        for group_index, fingers in enumerate(((3,), (4, 2), (1,))):
            controller.continuous_rotation_group_index = group_index
            controller._start_continuous_move(now=3.0 + group_index)
            for finger in fingers:
                indices = np.asarray(FINGER_JOINT_INDEX[finger], dtype=int)
                np.testing.assert_allclose(
                    controller.continuous_rotation_pose_target[indices],
                    RIGHT_HAND_CONTINUOUS_ROTATION_POSE[indices],
                )

if __name__ == "__main__":
    unittest.main()
