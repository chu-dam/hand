import unittest
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from dg5f_grasp_control.config import RuntimeConfig
from dg5f_grasp_control.grasp_controller import BLIND_RELEASE_JOINT_LIMITS, GraspController
from dg5f_grasp_control.hand_model import FINGER_JOINT_INDEX
from dg5f_grasp_control.kinematics import set_hand_side
from dg5f_grasp_control.poses import RIGHT_HAND_BLIND_GRASP_INITIAL_POSE


class PinkyReleaseTest(unittest.TestCase):
    def controller(self):
        set_hand_side("right")
        self.addCleanup(lambda: set_hand_side("left"))
        controller = GraspController(RuntimeConfig(hand_side="right"), log=None)
        self.addCleanup(controller.close)
        controller.apply_grasp_type(5, .1)
        controller.sync_joint_state(RIGHT_HAND_BLIND_GRASP_INITIAL_POSE)
        controller.continuous_rotation_active = True
        return controller

    def test_release_uses_current_j1_and_pre_rotation_j234_in_both_directions(self):
        controller = self.controller()
        ids = np.asarray(FINGER_JOINT_INDEX[5])
        controller.blind_initial_grasp_q = np.ones(20)*.01
        for direction in (1, -1):
            controller.blind_rotation_direction = direction
            for j1 in (.2, .4):
                controller.hand_q[ids] = [j1, .9, .8, .7]
                target = controller._blind_pinky_release_target()
                self.assertAlmostEqual(target[0], j1-np.deg2rad(7.))
                np.testing.assert_array_equal(target[1:], controller.pose_type_targets[5][ids[1:]])

    def test_missing_pca_or_pre_rotation_fk_coincidence_does_not_block_release(self):
        controller = self.controller()
        controller.blind_pinky_reference_center = None
        controller.sync_joint_state(controller.pose_type_targets[5])
        controller._start_blind_pinky_release(1.)
        self.assertEqual(controller.continuous_rotation_phase, "blind_pinky_release")
        self.assertEqual(controller.use_fingers, [1, 2, 3, 4])

    def test_joint_limits_clamp_the_seven_degree_release(self):
        controller = self.controller()
        ids = np.asarray(FINGER_JOINT_INDEX[5])
        lower, upper = np.asarray(BLIND_RELEASE_JOINT_LIMITS[5])
        controller.hand_q[ids[0]] = lower[0]+np.deg2rad(3.)
        target = controller._blind_pinky_release_target()
        self.assertAlmostEqual(target[0], lower[0])
        self.assertTrue(np.all(target >= lower) and np.all(target <= upper))

    def test_pd_holds_release_then_jacobian_grasp_replaces_it(self):
        controller = self.controller()
        q = controller.hand_q.copy()
        ids = np.asarray(FINGER_JOINT_INDEX[5])
        target = controller._blind_pinky_release_target()
        controller._start_blind_pinky_release(1.)
        output = controller.step(q, np.zeros(20), 1.01)
        np.testing.assert_allclose(output.inactive_pd_target[ids], target)
        controller._start_blind_pose_rotation(1.02)
        output = controller.step(q, np.zeros(20), 1.03)
        np.testing.assert_allclose(output.inactive_pd_target[ids], target)
        controller._start_blind_regrasp(3, 1.04)
        output = controller.step(q, np.zeros(20), 1.05)
        self.assertEqual(controller.use_fingers, [1, 2, 3, 4, 5])
        self.assertTrue(np.all(np.isnan(output.inactive_pd_target[ids])))
        np.testing.assert_array_equal(output.inactive_pd[ids], np.zeros(4))
        self.assertGreater(np.linalg.norm(output.grasp_tau[ids]), 0.)

    def test_first_stable_5f_joint_snapshot_is_saved_once(self):
        controller = self.controller()
        controller.continuous_rotation_active = False
        q = controller.hand_q.copy()
        with patch("dg5f_grasp_control.grasp_controller.radius_slope", return_value=.23):
            for i in range(5):
                controller.step(q, np.zeros(20), 1.+i*.05)
        np.testing.assert_array_equal(controller.blind_initial_grasp_q, q)
        controller.hand_q[:] += .01
        np.testing.assert_array_equal(controller.blind_initial_grasp_q, q)

    def test_pinky_limits_match_right_hand_urdf(self):
        path = Path(__file__).parents[3] / "vendor/dg5f_s_description/urdf/dg5fs_right.urdf"
        root = ET.parse(path).getroot()
        lower, upper = BLIND_RELEASE_JOINT_LIMITS[5]
        for i in range(4):
            limit = root.find(f"joint[@name='joint_5_{i+1}']/limit")
            self.assertAlmostEqual(lower[i], float(limit.attrib["lower"]), places=9)
            self.assertAlmostEqual(upper[i], float(limit.attrib["upper"]), places=9)
