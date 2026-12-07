import unittest
from types import SimpleNamespace

import numpy as np

from dg5f_grasp_control.config import RuntimeConfig
from dg5f_grasp_control.grasp_controller import GraspController
from dg5f_grasp_control.grasp_real_node import GraspRealRunner, compensation_effort
from dg5f_grasp_control.hand_model import FINGER_JOINT_INDEX
from dg5f_grasp_control.poses import (
    LEFT_POSE_TYPE_TARGETS,
    RIGHT_HAND_BLIND_GRASP_INITIAL_POSE,
    RIGHT_HAND_BLIND_GRASP_PRE_ROTATION_POSE,
    RIGHT_HAND_CONTINUOUS_ROTATION_POSE,
    RIGHT_HAND_PRE_ROTATION_POSE,
    RIGHT_HAND_PRE_ROTATION_2_POSE,
    RIGHT_POSE_TYPE_TARGETS,
    get_pose_type_targets,
)


class PoseSideTest(unittest.TestCase):
    def test_pre_rotation_copies_blind_grasping_pose(self):
        np.testing.assert_array_equal(
            RIGHT_HAND_PRE_ROTATION_POSE,
            RIGHT_HAND_BLIND_GRASP_PRE_ROTATION_POSE,
        )

    def test_compensation_effort_modes(self):
        gravity = np.array([1.0, 2.0])
        friction = np.array([0.1, -0.2])

        np.testing.assert_allclose(compensation_effort(0, gravity, friction), friction)
        np.testing.assert_allclose(compensation_effort(1, gravity, friction), gravity)
        np.testing.assert_allclose(compensation_effort(2, gravity, friction), gravity + friction)

    def test_controller_selects_pose_table_for_hand_side(self):
        left = GraspController(RuntimeConfig(hand_side="left"), log=None)
        right = GraspController(RuntimeConfig(hand_side="right"), log=None)

        self.assertIs(left.pose_type_targets, LEFT_POSE_TYPE_TARGETS)
        self.assertIs(right.pose_type_targets, RIGHT_POSE_TYPE_TARGETS)
        self.assertFalse(np.shares_memory(
            LEFT_POSE_TYPE_TARGETS[2],
            RIGHT_POSE_TYPE_TARGETS[2],
        ))
        self.assertNotIn(5, LEFT_POSE_TYPE_TARGETS)
        self.assertIs(
            RIGHT_POSE_TYPE_TARGETS[5],
            RIGHT_HAND_PRE_ROTATION_POSE,
        )
        self.assertIs(
            RIGHT_POSE_TYPE_TARGETS[6],
            RIGHT_HAND_PRE_ROTATION_2_POSE,
        )
        self.assertEqual(RIGHT_HAND_PRE_ROTATION_POSE.shape, (20,))
        self.assertTrue(np.all(np.isfinite(RIGHT_HAND_PRE_ROTATION_POSE)))
        np.testing.assert_allclose(
            RIGHT_HAND_BLIND_GRASP_PRE_ROTATION_POSE,
            [
                0.3875, -1.3275, -0.0548, 0.8802,
                -0.3433, 0.6871, 0.5681, 0.4410,
                0.0668, 0.2059, 1.4848, -0.4531,
                0.3669, 0.7437, 0.4677, 0.5086,
                0.5739, 1.2041, 0.7940, 0.9023,
            ],
        )
        np.testing.assert_allclose(
            RIGHT_HAND_BLIND_GRASP_INITIAL_POSE,
            [
                0.3840, -1.3364, 0.0363, 0.9135,
                -0.3058, 0.7697, 0.5857, 0.4304,
                0.0639, 0.2447, 1.4797, -0.4508,
                0.3564, 0.7683, 0.4613, 0.4887,
                0.6767, 1.2765, 0.9765, 0.9097,
            ],
        )
        self.assertEqual(RIGHT_HAND_CONTINUOUS_ROTATION_POSE.shape, (20,))
        self.assertTrue(np.all(np.isfinite(RIGHT_HAND_CONTINUOUS_ROTATION_POSE)))
    def test_invalid_hand_side_is_rejected(self):
        with self.assertRaises(ValueError):
            get_pose_type_targets("invalid")

    def test_right_pre_rotation_command_is_accepted(self):
        runner = GraspRealRunner.__new__(GraspRealRunner)
        runner.teaching_mode = False
        runner.pending_teaching_mode = None
        runner.pending_pose_type = None
        runner.controller = SimpleNamespace(pose_type_targets=RIGHT_POSE_TYPE_TARGETS)

        runner.pose_type_cb(SimpleNamespace(data=5))

        self.assertEqual(runner.pending_pose_type, 5)

    def test_pre_rotation_uses_its_own_pose_pd_gains(self):
        controller = GraspController(
            RuntimeConfig(
                hand_side="right",
                pose_kp=0.10,
                pose_kd=0.0,
                pose_pd_limit=1.0,
                pre_rotation_pose_kp=0.20,
                pre_rotation_pose_kd=0.0,
                pre_rotation_pose_pd_limit=1.0,
                pre_rotation_pinky_j1_kp=0.40,
                pre_rotation_pinky_j1_kd=0.0,
                pre_rotation_pinky_j1_tau_limit=2.0,
            ),
            log=None,
        )
        controller.apply_pose_type(5, now=1.0)
        target = RIGHT_HAND_PRE_ROTATION_POSE

        output = controller.step(
            target - 0.1,
            np.zeros(20),
            now=1.1,
        )

        expected = np.full(20, 0.02)
        expected[FINGER_JOINT_INDEX[5][0]] = 0.04
        np.testing.assert_allclose(output.tau, expected, atol=1e-12)

    def test_pre_rotation_2_preserves_shared_gains_with_separate_targets(self):
        cfg = RuntimeConfig(
            hand_side="right", pre_rotation_pose_kp=.6, pre_rotation_pose_kd=.085,
            pre_rotation_pose_pd_limit=.5, pre_rotation_pinky_j1_kp=1.,
            pre_rotation_pinky_j1_kd=.09, pre_rotation_pinky_j1_tau_limit=.6,
            blind_grasp_pre_rotation_pose_kp=3., blind_grasp_pre_rotation_pose_kd=5.,
        )
        first = GraspController(cfg, log=None)
        second = GraspController(cfg, log=None)
        self.addCleanup(first.close)
        self.addCleanup(second.close)
        first.apply_pose_type(5, now=1.)
        second.apply_pose_type(6, now=1.)
        np.testing.assert_array_equal(second._current_pre_grasp_pose(), RIGHT_HAND_PRE_ROTATION_2_POSE)
        np.testing.assert_array_equal(RIGHT_HAND_PRE_ROTATION_2_POSE[8:12], [.0578, .0042, 1.5924, .1569])
        np.testing.assert_array_equal(RIGHT_HAND_PRE_ROTATION_2_POSE[16:20], [.5424, 1.3137, .8250, 1.0837])
        np.testing.assert_array_equal(RIGHT_HAND_PRE_ROTATION_2_POSE[:8], RIGHT_HAND_PRE_ROTATION_POSE[:8])
        np.testing.assert_array_equal(RIGHT_HAND_PRE_ROTATION_2_POSE[12:16], RIGHT_HAND_PRE_ROTATION_POSE[12:16])
        self.assertFalse(np.shares_memory(RIGHT_HAND_PRE_ROTATION_2_POSE, RIGHT_HAND_PRE_ROTATION_POSE))
        for error in (.1, 2.):
            q = RIGHT_HAND_PRE_ROTATION_POSE-error
            velocity = np.linspace(-.1, .1, 20)
            expected = first.step(q, velocity, now=1.1)
            actual = second.step(RIGHT_HAND_PRE_ROTATION_2_POSE-error, velocity, now=1.1)
            np.testing.assert_allclose(actual.tau, expected.tau, rtol=0, atol=1e-12)
        # Shared ordinary/pinky gains, damping and saturation all apply to pose 6.
        np.testing.assert_allclose(actual.tau[:16], .5)
        self.assertEqual(actual.tau[FINGER_JOINT_INDEX[5][0]], .6)


if __name__ == "__main__":
    unittest.main()
