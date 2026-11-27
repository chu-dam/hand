import unittest

from dg5f_grasp_control.ball_control_panel import BallControlPanel


class FakePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class FakeStatus:
    def __init__(self):
        self.value = None

    def set(self, value):
        self.value = value


class BallControlPanelTest(unittest.TestCase):
    def setUp(self):
        self.panel = object.__new__(BallControlPanel)
        self.panel.pose_pub = FakePublisher()
        self.panel.rotation_pub = FakePublisher()
        self.panel.direction_pub = FakePublisher()
        self.panel.grasp_pub = FakePublisher()
        self.panel.status_var = FakeStatus()

    def test_four_operating_commands_publish_expected_values(self):
        self.panel.normal()
        self.panel.five_finger_grasp()
        self.panel.pre_rotation()
        self.panel.continuous_rotation()
        self.panel.reverse_direction()

        self.assertEqual(
            [message.data for message in self.panel.pose_pub.messages],
            [1, 5],
        )
        self.assertEqual(
            [message.data for message in self.panel.rotation_pub.messages],
            [True],
        )
        self.assertEqual(
            [message.data for message in self.panel.grasp_pub.messages],
            [5],
        )
        self.assertEqual(
            [message.data for message in self.panel.direction_pub.messages],
            [1],
        )

    def test_release_publishes_emergency_command(self):
        self.panel.release()

        self.assertEqual(
            [message.data for message in self.panel.grasp_pub.messages],
            [-1],
        )


if __name__ == "__main__":
    unittest.main()
