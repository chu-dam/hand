import unittest
from dataclasses import replace
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from dg5f_grasp_control.config import RuntimeConfig
from dg5f_grasp_control.grasp_controller import BLIND_RELEASE_JOINT_LIMITS, GraspController
from dg5f_grasp_control.hand_model import FINGER_JOINT_INDEX
from dg5f_grasp_control.kinematics import set_hand_side, tip_position
from dg5f_grasp_control.poses import RIGHT_HAND_BLIND_GRASP_INITIAL_POSE


class PinkyReleaseIKTest(unittest.TestCase):
    def controller(self, **settings):
        set_hand_side("right")
        controller = GraspController(replace(RuntimeConfig(hand_side="right"), **settings), log=None)
        self.addCleanup(controller.close)
        controller.apply_pose_type(6, 0.)
        controller.apply_grasp_type(5, .1)
        controller.sync_joint_state(RIGHT_HAND_BLIND_GRASP_INITIAL_POSE)
        controller.continuous_rotation_active = True
        controller._capture_blind_pinky_center()
        self.assertIsNotNone(controller.blind_pinky_reference_center)
        return controller

    def test_both_sides_of_pre_rotation_select_the_outward_line_direction(self):
        controller = self.controller()
        q = controller.hand_q.copy()
        p = tip_position(q, 5)
        pre = tip_position(controller.pose_type_targets[5], 5)
        v = (pre - p) / np.linalg.norm(pre - p)
        for sign in (-1., 1.):
            # On one side pre-rotation points inward; on the other it points outward.
            center = p - sign * .04 * v
            controller.blind_pinky_reference_center = center
            result = controller._blind_pinky_release_target()
            self.assertIsNotNone(result)
            angles, target = result
            np.testing.assert_allclose(target, p + sign * .010 * v, atol=1e-12)
            self.assertGreater(np.linalg.norm(target - center), np.linalg.norm(p - center))
            trial = q.copy()
            trial[FINGER_JOINT_INDEX[5]] = angles
            self.assertLessEqual(np.linalg.norm(tip_position(trial, 5) - target), .0005)
            lower, upper = np.array(BLIND_RELEASE_JOINT_LIMITS[5])
            self.assertTrue(np.all(angles >= lower))
            self.assertTrue(np.all(angles <= upper))

    def test_current_grasp_defines_target_and_pd_receives_solved_joint_angles(self):
        controller = self.controller()
        controller.blind_initial_grasp_q = np.ones(20)
        q = controller.hand_q.copy()
        angles, target = controller._blind_pinky_release_target()
        controller._start_blind_pinky_release(1.)
        self.assertEqual(controller.continuous_rotation_phase, "blind_pinky_release")
        self.assertEqual(set(controller.use_fingers), {1, 2, 3, 4})
        np.testing.assert_allclose(controller.continuous_rotation_pose_target[FINGER_JOINT_INDEX[5]], angles)
        self.assertAlmostEqual(np.linalg.norm(target - tip_position(q, 5)), .010)
        # Existing inactive-finger joint PD consumes the one-shot IK endpoint.
        output = controller.step(q, np.zeros(20), 1.01)
        np.testing.assert_allclose(output.inactive_pd_target[FINGER_JOINT_INDEX[5]], angles)

    def test_center_refreshes_after_5f_regrasp_and_is_frozen_during_partial_grasp(self):
        controller = self.controller()
        center = controller.blind_pinky_reference_center.copy()
        controller.apply_grasp_type(4, .2, internal=True)
        q = controller.hand_q.copy()
        q[FINGER_JOINT_INDEX[3][0]] += .02
        controller.sync_joint_state(q)
        controller._capture_blind_pinky_center()
        np.testing.assert_array_equal(controller.blind_pinky_reference_center, center)
        controller._start_blind_regrasp(1, .3)
        controller._advance_blind_rotation(1, .6)
        self.assertGreater(np.linalg.norm(controller.blind_pinky_reference_center - center), 1e-8)

    def test_invalid_reference_coincident_points_and_unreachable_target_keep_5f_grasp(self):
        for reason in ("missing", "nan", "coincident", "unreachable", "distance"):
            controller = self.controller()
            if reason == "missing":
                controller.blind_pinky_reference_center = None
            elif reason == "nan":
                controller.blind_pinky_reference_center = np.full(3, np.nan)
            elif reason == "coincident":
                controller.sync_joint_state(controller.pose_type_targets[5])
            else:
                controller.update_config(replace(controller.cfg, blind_pinky_release_distance_m=1. if reason == "unreachable" else -1.))
            controller._start_blind_pinky_release(1.)
            self.assertEqual(controller.continuous_rotation_phase, "blind_pinky_release_error")
            self.assertEqual(set(controller.use_fingers), {1, 2, 3, 4, 5})
            controller._process_continuous_rotation(10.)
            self.assertEqual(controller.continuous_rotation_phase, "blind_pinky_release_error")

    def test_failed_5f_fit_clears_cached_center_and_stop_resets_reference(self):
        from unittest.mock import patch

        controller = self.controller()
        with patch("dg5f_grasp_control.grasp_controller.fit_ellipse_section", return_value=None):
            controller._capture_blind_pinky_center()
        self.assertIsNone(controller.blind_pinky_reference_center)
        controller._capture_blind_pinky_center()
        controller.cancel_continuous_rotation()
        self.assertIsNone(controller.blind_pinky_reference_center)

    def test_configurable_distance_changes_cartesian_target(self):
        controller = self.controller(blind_pinky_release_distance_m=.005)
        solution = controller._blind_pinky_release_target()
        self.assertIsNotNone(solution)
        self.assertAlmostEqual(np.linalg.norm(solution[1] - tip_position(controller.hand_q, 5)), .005)

    def test_pinky_ik_limits_match_right_hand_urdf(self):
        path = Path(__file__).parents[3] / "vendor/dg5f_s_description/urdf/dg5fs_right.urdf"
        root = ET.parse(path).getroot()
        lower, upper = BLIND_RELEASE_JOINT_LIMITS[5]
        for i in range(4):
            limit = root.find(f"joint[@name='joint_5_{i + 1}']/limit")
            self.assertAlmostEqual(lower[i], float(limit.attrib["lower"]), places=9)
            self.assertAlmostEqual(upper[i], float(limit.attrib["upper"]), places=9)
