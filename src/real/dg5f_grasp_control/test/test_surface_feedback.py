import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from dg5f_grasp_control.config import RuntimeConfig
from dg5f_grasp_control.grasp_controller import GraspController, BLIND_RELEASE_JOINT_LIMITS
from dg5f_grasp_control.kinematics import set_hand_side, tip_position
from dg5f_grasp_control.poses import RIGHT_HAND_BLIND_GRASP_INITIAL_POSE
from dg5f_grasp_control.surface_feedback import radius_slope, virtual_contacts, slope_to_offset, regrasp_x_ik


class SurfaceFeedbackTest(unittest.TestCase):
    def setUp(self):
        set_hand_side("right")
        self.addCleanup(lambda: set_hand_side("left"))
        self.cfg = RuntimeConfig(hand_side="right")
        self.q = RIGHT_HAND_BLIND_GRASP_INITIAL_POSE.copy()

    def controller(self):
        controller = GraspController(self.cfg, log=None)
        self.addCleanup(controller.close)
        controller.apply_grasp_type(5, .1)
        controller.sync_joint_state(self.q)
        return controller

    def test_asymmetric_mm_gains_and_four_mm_limit(self):
        for slope, expected in [(.1, .0015), (-.1, -.0017), (0., 0.),
                                 (.01, .00015), (.26, .0039), (.3, .004), (10., .004), (-10., -.004)]:
            self.assertAlmostEqual(slope_to_offset(slope, self.cfg), expected)
        for invalid in (None, np.nan, np.inf):
            self.assertEqual(slope_to_offset(invalid, self.cfg), 0.)
        self.assertEqual(slope_to_offset(.23, replace(self.cfg, surface_feedback_enabled=False)), 0.)

    def test_pre_rotation_2_asymmetric_gains_are_separate(self):
        for slope, expected in [(0., 0.), (.1, .001), (.2, .002), (-.1, -.002),
                                (-.2, -.004), (.6, .004), (-.6, -.004)]:
            self.assertAlmostEqual(slope_to_offset(slope, self.cfg, 6), expected)
        self.assertAlmostEqual(slope_to_offset(.1, self.cfg, 5), .0015)
        self.assertAlmostEqual(slope_to_offset(-.1, self.cfg, 5), -.0017)
        # Pose 6 has its own zero reference, independent of legacy slope calibration.
        self.assertAlmostEqual(slope_to_offset(.1, replace(self.cfg, surface_feedback_target_slope=.2), 6), .001)
        for invalid in (None, np.nan, np.inf):
            self.assertEqual(slope_to_offset(invalid, self.cfg, 6), 0.)
        self.assertEqual(slope_to_offset(.1, replace(self.cfg, surface_feedback_enabled=False), 6), 0.)

    def test_pre_rotation_2_capture_and_stable_commit_use_pose_specific_gains(self):
        controller = self.controller()
        controller.apply_pose_type(6, 1.)
        controller.apply_grasp_type(5, 1.1)
        controller.sync_joint_state(self.q)
        with patch("dg5f_grasp_control.grasp_controller.radius_slope") as slope:
            controller._capture_blind_pinky_center()
            slope.assert_not_called()
        self.assertEqual(controller.surface_feedback_offset_m, 0.)
        self.assertFalse(controller.surface_feedback_final_valid)
        with patch("dg5f_grasp_control.grasp_controller.radius_slope", return_value=-.1):
            for i in range(5):
                ready = controller._surface_slope_stable(2.+i*.05)
        self.assertTrue(ready)
        self.assertAlmostEqual(controller.surface_feedback_slope, -.1)
        self.assertAlmostEqual(controller.surface_feedback_offset_m, -.002)
        self.assertEqual(controller.surface_feedback_snapshot_id, 1)
        self.assertEqual(controller.surface_feedback_contact_points.shape, (5, 3))
        controller.blind_rotation_direction = -1
        nominal = self.q[4:8].copy()
        with patch("dg5f_grasp_control.grasp_controller.regrasp_x_ik", return_value=(nominal, -.002, "FULL")) as ik:
            controller._blind_fk_release_target(2, nominal)
        self.assertAlmostEqual(ik.call_args.args[3], -.002)

    def test_pose2_pre_middle_gate_retains_final_snapshot(self):
        controller = self.controller()
        controller.apply_pose_type(6, 1.)
        controller.apply_grasp_type(5, 1.1)
        controller.sync_joint_state(self.q)
        heights = np.array([-12, 7, -3, 13, -7])
        angles = np.array([0, 1.1, 2.4, 3.8, 5.1])
        radius = np.sqrt(1600+8*heights)
        contacts = np.column_stack((100+heights, 18+radius*np.cos(angles), 90+radius*np.sin(angles)))/1000
        self.assertFalse(controller.surface_feedback_final_valid)
        controller.continuous_rotation_active = True
        controller._start_blind_middle_release(2.)
        self.assertEqual(controller.continuous_rotation_phase, "blind_surface_estimate")
        self.assertEqual(controller.use_fingers, [1, 2, 3, 4, 5])
        with patch.object(controller, "_blind_motion_ready", return_value=True), patch(
                "dg5f_grasp_control.grasp_controller.virtual_contacts", return_value=contacts):
            for i in range(4):
                controller._process_continuous_rotation(2.+i*.05)
                self.assertEqual(controller.continuous_rotation_phase, "blind_surface_estimate")
                self.assertFalse(controller.surface_feedback_final_valid)
            controller._process_continuous_rotation(2.2)
        self.assertEqual(controller.continuous_rotation_phase, "blind_middle_release")
        self.assertNotIn(3, controller.use_fingers)
        np.testing.assert_allclose(controller.surface_feedback_contact_points, contacts)
        self.assertAlmostEqual(controller.surface_feedback_slope, radius_slope(contacts))
        self.assertAlmostEqual(controller.surface_feedback_offset_m, slope_to_offset(radius_slope(contacts), self.cfg, 6))
        self.assertEqual(controller.surface_feedback_snapshot_id, 1)
        saved_offset = controller.surface_feedback_offset_m
        # Next cycle, including reverse order: keep the previous final until five new samples agree.
        controller.blind_rotation_direction = -1
        controller._start_blind_middle_release(3.)
        with patch.object(controller, "_blind_motion_ready", return_value=True), patch(
                "dg5f_grasp_control.grasp_controller.radius_slope", side_effect=[.1, -.1, .1, -.1, .1, None]):
            for i in range(6):
                controller._process_continuous_rotation(3.+i*.05)
                self.assertEqual(controller.continuous_rotation_phase, "blind_surface_estimate")
                self.assertEqual(controller.surface_feedback_snapshot_id, 1)
                self.assertEqual(controller.surface_feedback_offset_m, saved_offset)
                np.testing.assert_allclose(controller.surface_feedback_contact_points, contacts)
        with patch.object(controller, "_blind_motion_ready", return_value=True), patch(
                "dg5f_grasp_control.grasp_controller.virtual_contacts", return_value=contacts):
            for i in range(5):
                controller._process_continuous_rotation(3.4+i*.05)
        self.assertEqual(controller.continuous_rotation_phase, "blind_middle_release")
        self.assertEqual(controller.surface_feedback_snapshot_id, 2)
        controller.cancel_continuous_rotation()
        self.assertFalse(controller.surface_feedback_final_valid)
        self.assertEqual(controller.surface_feedback_contact_points.shape, (0, 3))

    def test_surface_slope_sign_and_degenerate_layout(self):
        heights = np.array([-12, 7, -3, 13, -7])
        angles = np.array([0, 1.1, 2.4, 3.8, 5.1])
        for k in (-8., 0., 8.):
            radius = np.sqrt(1600+k*heights)
            points = np.column_stack((100+heights, 18+radius*np.cos(angles), 90+radius*np.sin(angles)))/1000
            expected = k/(2*np.sqrt(1600+k*heights.mean()))
            self.assertAlmostEqual(radius_slope(points), expected)
            self.assertAlmostEqual(radius_slope(points[::-1]), expected)
            points[:, 0] = .1
            self.assertIsNone(radius_slope(points))
        self.assertIsNone(radius_slope(None))

    def test_virtual_contact_offsets_are_applied_once(self):
        center = np.array([.1, 0., .1])
        angles = np.arange(5)*2*np.pi/5
        points = center+np.column_stack((np.zeros(5), .05*np.cos(angles), .04*np.sin(angles)))
        result = virtual_contacts(points, center)
        np.testing.assert_allclose(np.linalg.norm(result-points, axis=1), .009)
        np.testing.assert_allclose(np.linalg.norm(points-center, axis=1)-np.linalg.norm(result-center, axis=1), .009)

    def test_small_positive_and_negative_ik_requests_reach_joint_targets(self):
        for finger in (1, 2, 4):
            ids = np.arange(4*(finger-1), 4*finger)
            lower, upper = np.asarray(BLIND_RELEASE_JOINT_LIMITS[finger])
            nominal = np.clip(self.q[ids], lower, upper)
            base = self.q.copy(); base[ids] = nominal
            for dx in (.000025, .00025, -.0017):
                adjusted, applied, status = regrasp_x_ik(self.q, finger, nominal, dx, lower, upper)
                trial = base.copy(); trial[ids] = adjusted
                delta = tip_position(trial, finger)-tip_position(base, finger)
                self.assertEqual(status, "FULL")
                self.assertAlmostEqual(applied, dx, delta=min(.00005, abs(dx)*.1))
                self.assertLess(np.linalg.norm(delta[1:]), .00005)
                self.assertTrue(np.all(adjusted >= lower) and np.all(adjusted <= upper))
                if finger == 1:
                    self.assertEqual(adjusted[0], nominal[0])

    def test_unreachable_or_invalid_ik_keeps_nominal(self):
        lower, upper = np.asarray(BLIND_RELEASE_JOINT_LIMITS[1])
        nominal = np.clip(self.q[:4], lower, upper)
        with patch("dg5f_grasp_control.surface_feedback.tip_jacobian", return_value=np.zeros((3, 4))):
            target, applied, status = regrasp_x_ik(self.q, 1, nominal, .004, lower, upper)
        np.testing.assert_array_equal(target, nominal)
        self.assertEqual(applied, 0.)
        self.assertEqual(status, "IK_FAILED")

    def test_5f_capture_caches_offset_and_invalid_capture_clears_it(self):
        controller = self.controller()
        with patch("dg5f_grasp_control.grasp_controller.radius_slope", return_value=.03):
            controller._capture_blind_pinky_center()
        self.assertAlmostEqual(controller.surface_feedback_offset_m, .00045)
        controller.use_fingers = [1, 2, 3]
        controller._capture_blind_pinky_center()
        self.assertAlmostEqual(controller.surface_feedback_offset_m, .00045)
        controller.use_fingers = [1, 2, 3, 4, 5]
        with patch("dg5f_grasp_control.grasp_controller.radius_slope", return_value=None):
            controller._capture_blind_pinky_center()
        self.assertEqual(controller.surface_feedback_offset_m, 0.)
        controller.cancel_continuous_rotation()
        self.assertIsNone(controller.surface_feedback_slope)

    def test_previous_release_sites_use_cached_offset_and_pd_consumes_ik(self):
        controller = self.controller()
        controller.blind_rotation_direction = -1
        controller.surface_feedback_slope = .23
        controller.surface_feedback_offset_m = slope_to_offset(.23, self.cfg)
        controller._start_blind_index_ring_release(1.)
        self.assertGreater(np.max(np.abs(controller.surface_feedback_applied_m[[1, 3]])), 0.)
        desired = controller.continuous_rotation_pose_target.copy()
        output = controller.step(self.q, np.zeros(20), 1.01)
        for finger in (2, 4):
            ids = np.arange(4*(finger-1), 4*finger)
            np.testing.assert_allclose(output.inactive_pd_target[ids], desired[ids])
        with patch.object(controller, "_blind_fk_release_target", side_effect=lambda f, q: q.copy()) as solve:
            controller._start_blind_thumb_release(1.1)
            self.assertEqual([call.args[0] for call in solve.call_args_list], [1])

    def test_first_forward_cycle_and_tactile_mode_keep_original_targets(self):
        controller = self.controller()
        for tactile, reverse in ((False, False), (True, True)):
            controller.blind_rotation_direction = -1 if reverse else 1
            controller.blind_use_tactile_feedback = tactile
            with patch.object(controller, "_blind_fk_release_target") as solve:
                controller._start_blind_index_ring_release(1.)
                controller._start_blind_thumb_release(1.1)
                solve.assert_not_called()

    def test_feedback_does_not_add_ordinary_grasp_torques(self):
        controller = self.controller()
        controller.surface_feedback_offset_m = .004
        enabled = controller.step(self.q, np.zeros(20), 1.).tau
        other = self.controller()
        other.cfg = replace(self.cfg, surface_feedback_enabled=False)
        disabled = other.step(self.q, np.zeros(20), 1.).tau
        np.testing.assert_array_equal(enabled, disabled)

    def test_only_pinky_recovery_waits_and_uses_five_sample_mean(self):
        for direction in (1, -1):
            controller = self.controller()
            controller.continuous_rotation_active = True
            controller.blind_rotation_direction = direction
            controller._start_blind_regrasp(3, 1.)
            with patch.object(controller, "_blind_motion_ready", return_value=True), \
                 patch("dg5f_grasp_control.grasp_controller.radius_slope", side_effect=[.130, .132, .134, .136, .138]), \
                 patch.object(controller, "_advance_blind_rotation") as advance:
                for i in range(4):
                    controller._process_continuous_rotation(1.+i*.05)
                    advance.assert_not_called()
                controller._process_continuous_rotation(1.2)
                advance.assert_called_once_with(3, 1.2, capture=False)
                self.assertAlmostEqual(controller.surface_feedback_slope, .134)
                self.assertAlmostEqual(controller.surface_feedback_offset_m, .00201)
                self.assertTrue(controller.surface_feedback_final_valid)
        controller = self.controller()
        controller.continuous_rotation_active = True
        for group in (0, 1, 2):
            controller._start_blind_regrasp(group, 2.)
            with patch.object(controller, "_blind_motion_ready", return_value=True), \
                 patch.object(controller, "_surface_slope_stable") as stable, \
                 patch.object(controller, "_advance_blind_rotation") as advance:
                controller._process_continuous_rotation(3.)
                stable.assert_not_called()
                advance.assert_called_once_with(group, 3.)
        controller._set_continuous_rotation_phase("blind_grasp_settle", 4.)
        with patch.object(controller, "_blind_motion_ready", return_value=True), \
             patch.object(controller, "_surface_slope_stable") as stable:
            controller._process_continuous_rotation(5.)
            stable.assert_not_called()

    def test_unstable_samples_wait_past_timeout_then_stable_values_pass(self):
        controller = self.controller()
        controller.continuous_rotation_active = True
        controller._start_blind_regrasp(3, 1.)
        with patch.object(controller, "_blind_motion_ready", return_value=True), \
             patch("dg5f_grasp_control.grasp_controller.radius_slope") as slope, \
             patch.object(controller, "_advance_blind_rotation") as advance:
            for i in range(30):
                slope.return_value = .11 if i % 2 else .15
                controller._process_continuous_rotation(1.+i*.05)
            advance.assert_not_called()
            slope.return_value = .14
            for i in range(5):
                controller._process_continuous_rotation(2.5+i*.05)
            advance.assert_called_once()

    def test_stability_tolerance_invalid_data_and_sampling_interval(self):
        controller = self.controller()
        for values, expected in [([.124, .13, .13, .13, .136], True),
                                  ([.1239, .13, .13, .13, .1361], False)]:
            controller._start_blind_regrasp(3, 1.)
            with patch("dg5f_grasp_control.grasp_controller.radius_slope", side_effect=values):
                for i in range(5):
                    ready = controller._surface_slope_stable(1.+i*.05)
            self.assertEqual(ready, expected)
        controller._start_blind_regrasp(3, 2.)
        with patch("dg5f_grasp_control.grasp_controller.radius_slope", return_value=.14) as slope:
            for i in range(5):
                self.assertFalse(controller._surface_slope_stable(2.+i*.001))
            self.assertEqual(slope.call_count, 1)
            self.assertEqual(len(controller.surface_feedback_samples), 1)
            controller._surface_slope_stable(2.3)
            self.assertEqual(len(controller.surface_feedback_samples), 1)
        with patch("dg5f_grasp_control.grasp_controller.radius_slope", return_value=None):
            self.assertFalse(controller._surface_slope_stable(2.35))
        self.assertEqual(len(controller.surface_feedback_samples), 0)
        self.assertAlmostEqual(controller.surface_feedback_offset_m, .00195)
        controller.cancel_continuous_rotation()
        self.assertEqual(len(controller.surface_feedback_samples), 0)

    def test_final_feedback_is_frozen_until_next_stable_pinky_recovery(self):
        controller = self.controller()
        controller._start_blind_regrasp(3, 1.)
        with patch("dg5f_grasp_control.grasp_controller.radius_slope", return_value=.365):
            for i in range(5):
                controller._surface_slope_stable(1.+i*.05)
        self.assertTrue(controller.surface_feedback_final_valid)
        self.assertAlmostEqual(controller.surface_feedback_offset_m, .004)
        controller.surface_feedback_applied_m[1] = .0029
        controller.surface_feedback_applied_valid[1] = True
        with patch("dg5f_grasp_control.grasp_controller.radius_slope", return_value=-.065):
            controller._capture_blind_pinky_center()
        self.assertAlmostEqual(controller.surface_feedback_slope, .365)
        self.assertAlmostEqual(controller.surface_feedback_offset_m, .004)
        self.assertAlmostEqual(controller.surface_feedback_applied_m[1], .0029)
        self.assertTrue(controller.surface_feedback_applied_valid[1])
        controller._start_blind_regrasp(3, 2.)
        with patch("dg5f_grasp_control.grasp_controller.radius_slope", return_value=-.065):
            for i in range(4):
                self.assertFalse(controller._surface_slope_stable(2.+i*.05))
                self.assertAlmostEqual(controller.surface_feedback_slope, .365)
            self.assertTrue(controller._surface_slope_stable(2.2))
        self.assertAlmostEqual(controller.surface_feedback_slope, -.065)
        self.assertAlmostEqual(controller.surface_feedback_offset_m, -.001105)
        self.assertFalse(np.any(controller.surface_feedback_applied_valid))
        controller.cancel_continuous_rotation()
        self.assertFalse(controller.surface_feedback_final_valid)
        self.assertEqual(controller.surface_feedback_offset_m, 0.)
        self.assertEqual(len(controller.surface_feedback_samples), 0)

    def test_initial_idle_5f_grasp_publishes_one_stable_estimate(self):
        controller = self.controller()
        with patch("dg5f_grasp_control.grasp_controller.radius_slope", return_value=.23) as slope:
            for i in range(4):
                controller.step(self.q, np.zeros(20), 1.+i*.05)
                self.assertFalse(controller.surface_feedback_final_valid)
            controller.step(self.q, np.zeros(20), 1.2)
            self.assertTrue(controller.surface_feedback_final_valid)
            self.assertAlmostEqual(controller.surface_feedback_offset_m, .00345)
            self.assertEqual(controller.continuous_rotation_phase, "idle")
            self.assertFalse(controller.continuous_rotation_active)
            slope.return_value = -.065
            controller.step(self.q, np.zeros(20), 1.3)
            self.assertAlmostEqual(controller.surface_feedback_slope, .23)
            self.assertEqual(slope.call_count, 5)

    def test_pose2_initial_5f_commits_surface_and_feedback_before_rotation(self):
        controller = self.controller()
        controller.apply_pose_type(6, 1.)
        controller.apply_grasp_type(5, 1.1)
        with patch("dg5f_grasp_control.grasp_controller.radius_slope", return_value=.1) as slope:
            controller.step(self.q, np.ones(20), 1.2)
            slope.assert_not_called()
            for i in range(4):
                controller.step(self.q, np.zeros(20), 1.3+i*.05)
                self.assertFalse(controller.surface_feedback_final_valid)
            controller.step(self.q, np.zeros(20), 1.5)
            self.assertTrue(controller.surface_feedback_final_valid)
            self.assertEqual(controller.surface_feedback_snapshot_id, 1)
            self.assertEqual(controller.surface_feedback_contact_points.shape, (5, 3))
            self.assertAlmostEqual(controller.surface_feedback_offset_m, .001)
            self.assertEqual(controller.continuous_rotation_phase, "idle")
            self.assertFalse(controller.continuous_rotation_active)
            saved = controller.surface_feedback_contact_points.copy()
            calls = slope.call_count
            slope.return_value = -.1
            for i in range(6):
                controller.step(self.q+.001, np.zeros(20), 1.6+i*.05)
            self.assertEqual(slope.call_count, calls)
            self.assertEqual(controller.surface_feedback_snapshot_id, 1)
            self.assertAlmostEqual(controller.surface_feedback_offset_m, .001)
            np.testing.assert_array_equal(controller.surface_feedback_contact_points, saved)

    def test_initial_estimate_waits_for_joint_motion_and_requires_5f(self):
        controller = self.controller()
        with patch.object(controller, "_surface_slope_stable") as stable:
            controller.step(self.q, np.ones(20), 1.)
            stable.assert_not_called()
            controller.apply_grasp_type(3, 1.1)
            controller.step(self.q, np.zeros(20), 1.2)
            stable.assert_not_called()

    def test_initial_blind_settle_publishes_without_adding_a_transition_wait(self):
        controller = self.controller()
        controller.continuous_rotation_active = True
        controller._set_continuous_rotation_phase("blind_grasp_settle", 1.)
        with patch.object(controller, "_blind_motion_ready", return_value=True), \
             patch("dg5f_grasp_control.grasp_controller.radius_slope", return_value=.23):
            controller._process_continuous_rotation(1.1)
        self.assertTrue(controller.surface_feedback_final_valid)
        self.assertAlmostEqual(controller.surface_feedback_slope, .23)
        self.assertEqual(controller.continuous_rotation_phase, "blind_middle_release")
