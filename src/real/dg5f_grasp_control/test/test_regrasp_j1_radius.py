import unittest
from unittest.mock import patch

import numpy as np

from dg5f_grasp_control.config import RuntimeConfig
from dg5f_grasp_control.grasp_controller import GraspController
from dg5f_grasp_control.kinematics import set_hand_side
from dg5f_grasp_control.poses import RIGHT_HAND_BLIND_GRASP_INITIAL_POSE
from dg5f_grasp_control.surface_feedback import regrasp_j1_release_deg, virtual_contacts


class RegraspJ1RadiusTest(unittest.TestCase):
    def controller(self):
        set_hand_side("right")
        self.addCleanup(lambda: set_hand_side("left"))
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        self.addCleanup(controller.close)
        controller.apply_grasp_type(5, .1)
        controller.sync_joint_state(RIGHT_HAND_BLIND_GRASP_INITIAL_POSE)
        return controller

    def test_minimum_contact_radius_and_interpolation_limits(self):
        center = np.array([.1, .02, .08])
        for diameter_mm, angle in [(40, 8), (55, 8), (57, 9.1), (65, 13.5), (75, 19), (100, 19)]:
            for nearest in (1, 2, 3):
                contacts = np.tile(center, (5, 1))
                contacts[1:4, 0] += .08
                contacts[nearest, 0] = center[0]+diameter_mm/2000
                # Thumb and pinky are deliberately closer but must not be included.
                self.assertAlmostEqual(regrasp_j1_release_deg(contacts, center, 19), angle)
                shift = np.array([.3, -.2, .1])
                self.assertAlmostEqual(regrasp_j1_release_deg(contacts+shift, center+shift, 19), angle)

    def test_nine_mm_tip_offset_is_not_subtracted_twice(self):
        center = np.zeros(3)
        points = np.array([[.05, 0, 0], [.0375, 0, 0], [0, .04, 0], [0, 0, .045], [-.05, 0, 0]])
        contacts = virtual_contacts(points, np.zeros(20), center, "right")
        self.assertAlmostEqual(np.linalg.norm(contacts[1]), .0285)
        self.assertAlmostEqual(regrasp_j1_release_deg(contacts, center, 19), 9.1)

    def test_invalid_geometry_has_no_radius_override(self):
        self.assertIsNone(regrasp_j1_release_deg(None, np.zeros(3), 19))
        self.assertIsNone(regrasp_j1_release_deg(np.zeros((5, 3)), None, 19))
        self.assertIsNone(regrasp_j1_release_deg(np.full((5, 3), np.nan), np.zeros(3), 19))

    def test_only_release_j1_changes_and_direction_ratios_are_preserved(self):
        controller = self.controller()
        q = controller.hand_q.copy()
        thumb = controller._blind_thumb_release_target()
        for direction in (1, -1):
            controller.blind_rotation_direction = direction
            for finger in (2, 3, 4):
                ids = np.arange(4*(finger-1), 4*finger)
                controller.blind_cached_j1_release_deg = None
                original = controller._blind_release_target(finger)
                controller.blind_cached_j1_release_deg = 9.1
                adjusted = controller._blind_release_target(finger)
                ratio = .6 if direction == 1 and finger == 4 else .7 if direction == -1 and finger == 2 else 1.
                self.assertAlmostEqual(adjusted[0]-q[ids[0]], -direction*np.deg2rad(9.1*ratio))
                np.testing.assert_array_equal(adjusted[1:], original[1:])
        controller.blind_rotation_direction = 1
        np.testing.assert_array_equal(controller._blind_thumb_release_target(), thumb)

    def test_initial_and_final_capture_update_but_intermediate_grasps_do_not(self):
        controller = self.controller()
        with patch("dg5f_grasp_control.grasp_controller.regrasp_j1_release_deg", return_value=9.1):
            controller._capture_blind_pinky_center()
        self.assertEqual(controller.blind_cached_j1_release_deg, 9.1)
        controller.surface_feedback_final_valid = True
        with patch("dg5f_grasp_control.grasp_controller.regrasp_j1_release_deg", return_value=19.):
            controller._capture_blind_pinky_center()
        self.assertEqual(controller.blind_cached_j1_release_deg, 9.1)
        controller._start_blind_regrasp(3, 1.)
        with patch("dg5f_grasp_control.grasp_controller.regrasp_j1_release_deg", return_value=13.5), \
             patch("dg5f_grasp_control.grasp_controller.radius_slope", return_value=.23):
            for i in range(4):
                self.assertFalse(controller._surface_slope_stable(1.+i*.05))
                self.assertEqual(controller.blind_cached_j1_release_deg, 9.1)
            self.assertTrue(controller._surface_slope_stable(1.2))
        self.assertEqual(controller.blind_cached_j1_release_deg, 13.5)
        controller.cancel_continuous_rotation()
        self.assertIsNone(controller.blind_cached_j1_release_deg)
