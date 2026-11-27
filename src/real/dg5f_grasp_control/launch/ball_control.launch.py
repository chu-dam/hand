from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

"""
cd /home/chu/ball_estimation
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=73
ros2 launch dg5f_grasp_control ball_control.launch.py
"""



def generate_launch_description():
    package_share = FindPackageShare("dg5f_grasp_control")
    controller_launch = PathJoinSubstitution([
        package_share,
        "launch",
        "grasp_with_effort_right.launch.py",
    ])

    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([controller_launch]),
        ),
        Node(
            package="dg5f_grasp_control",
            executable="ball_control_panel",
            name="ball_control_panel",
            output="screen",
        ),
    ])
