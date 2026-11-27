#!/usr/bin/env python3

import tkinter as tk

import rclpy
from std_msgs.msg import Bool, Int32


POSE_TOPIC = "/dg5f_grasp_control/right/pose_type"
CONTINUOUS_ROTATION_TOPIC = "/dg5f_grasp_control/right/continuous_rotation_cmd"
ROTATION_DIRECTION_TOPIC = "/dg5f_grasp_control/right/blind_direction_toggle"
GRASP_TOPIC = "/dg5f_grasp_control/right/grasp_type"


class BallControlPanel:
    def __init__(self, root, node):
        self.root = root
        self.node = node
        self.closed = False
        self.last_ready = None

        self.pose_pub = node.create_publisher(Int32, POSE_TOPIC, 10)
        self.rotation_pub = node.create_publisher(
            Bool, CONTINUOUS_ROTATION_TOPIC, 10
        )
        self.direction_pub = node.create_publisher(
            Int32, ROTATION_DIRECTION_TOPIC, 10
        )
        self.grasp_pub = node.create_publisher(Int32, GRASP_TOPIC, 10)

        root.title("DG5F-S Ball Control")
        root.geometry("420x550")
        root.resizable(False, False)
        root.configure(bg="#f4f6f8")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", self.release)

        tk.Label(
            root,
            text="DG5F-S BALL CONTROL",
            font=("Sans", 18, "bold"),
            bg="#f4f6f8",
            fg="#17212b",
        ).pack(pady=(24, 4))

        self.connection_var = tk.StringVar(value="WAITING FOR CONTROLLER")
        tk.Label(
            root,
            textvariable=self.connection_var,
            font=("Sans", 10, "bold"),
            bg="#f4f6f8",
            fg="#a06100",
        ).pack(pady=(0, 18))

        button_options = {
            "font": ("Sans", 12, "bold"),
            "width": 28,
            "height": 2,
            "disabledforeground": "#8a949e",
        }
        self.normal_button = tk.Button(
            root,
            text="NORMAL",
            command=self.normal,
            bg="#dfe7ee",
            activebackground="#ced9e2",
            **button_options,
        )
        self.normal_button.pack(pady=5)

        self.pre_rotation_button = tk.Button(
            root,
            text="PRE-ROTATION",
            command=self.pre_rotation,
            bg="#cfe8ff",
            activebackground="#b9dcfb",
            **button_options,
        )
        self.pre_rotation_button.pack(pady=5)

        self.five_finger_button = tk.Button(
            root,
            text="5F GRASP",
            command=self.five_finger_grasp,
            bg="#ffe7ad",
            activebackground="#f7d98d",
            **button_options,
        )
        self.five_finger_button.pack(pady=5)

        self.rotation_button = tk.Button(
            root,
            text="CONTINUOUS ROTATION",
            command=self.continuous_rotation,
            bg="#ccebd7",
            activebackground="#b6dfc5",
            **button_options,
        )
        self.rotation_button.pack(pady=5)

        self.reverse_button = tk.Button(
            root,
            text="REVERSE DIRECTION",
            command=self.reverse_direction,
            bg="#ddd2f2",
            activebackground="#cbbce8",
            **button_options,
        )
        self.reverse_button.pack(pady=5)

        self.release_button = tk.Button(
            root,
            text="RELEASE  (Esc)",
            command=self.release,
            bg="#e34b4b",
            fg="white",
            activebackground="#c83c3c",
            activeforeground="white",
            **button_options,
        )
        self.release_button.pack(pady=(14, 5))

        self.status_var = tk.StringVar(
            value="Controller 연결 대기 중 · ball_control.launch.py로 실행하세요."
        )
        tk.Label(
            root,
            textvariable=self.status_var,
            font=("Sans", 10),
            bg="#f4f6f8",
            fg="#34424f",
        ).pack(pady=(12, 0))

        self._refresh_connection()

    def _publish_int(self, publisher, value, label):
        message = Int32()
        message.data = int(value)
        publisher.publish(message)
        self.status_var.set(f"{label} 명령을 전송했습니다.")

    def normal(self):
        self._publish_int(self.pose_pub, 1, "Normal")

    def five_finger_grasp(self):
        self._publish_int(self.grasp_pub, 5, "5F Grasp")

    def pre_rotation(self):
        self._publish_int(self.pose_pub, 5, "Pre-rotation")

    def continuous_rotation(self):
        message = Bool()
        message.data = True
        self.rotation_pub.publish(message)
        self.status_var.set("Continuous Rotation 명령을 전송했습니다.")

    def reverse_direction(self):
        self._publish_int(self.direction_pub, 1, "Reverse Direction")

    def release(self, _event=None):
        self._publish_int(self.grasp_pub, -1, "RELEASE")

    def _refresh_connection(self):
        if self.closed:
            return
        rclpy.spin_once(self.node, timeout_sec=0.0)
        pose_ready = self.pose_pub.get_subscription_count() > 0
        rotation_ready = self.rotation_pub.get_subscription_count() > 0
        direction_ready = self.direction_pub.get_subscription_count() > 0
        grasp_ready = self.grasp_pub.get_subscription_count() > 0
        ready = pose_ready and rotation_ready and direction_ready and grasp_ready

        pose_state = tk.NORMAL if pose_ready else tk.DISABLED
        self.normal_button.configure(state=pose_state)
        self.pre_rotation_button.configure(state=pose_state)
        self.five_finger_button.configure(
            state=tk.NORMAL if grasp_ready else tk.DISABLED
        )
        self.rotation_button.configure(
            state=tk.NORMAL if rotation_ready else tk.DISABLED
        )
        self.reverse_button.configure(
            state=tk.NORMAL if direction_ready else tk.DISABLED
        )
        self.release_button.configure(
            state=tk.NORMAL if grasp_ready else tk.DISABLED
        )

        if ready != self.last_ready:
            self.last_ready = ready
            self.connection_var.set(
                "CONTROLLER READY" if ready else "WAITING FOR CONTROLLER"
            )
            if not ready:
                self.status_var.set(
                    "Controller 연결 대기 중 · ball_control.launch.py로 실행하세요."
                )
        self.root.after(250, self._refresh_connection)

    def close(self):
        self.closed = True
        self.root.destroy()


def main(args=None):
    rclpy.init(args=args)
    node = rclpy.create_node("ball_control_panel")
    root = tk.Tk()
    panel = BallControlPanel(root, node)
    try:
        root.mainloop()
    finally:
        panel.closed = True
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
