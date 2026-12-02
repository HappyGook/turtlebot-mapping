"""Starts color and text detection"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = os.path.join(
        get_package_share_directory('turtlebot3_lab_vision'),
        'config', 'vision_params.yaml')
    common = {
        'image_topic': LaunchConfiguration('image_topic'),
        'compressed': ParameterValue(LaunchConfiguration('compressed'), value_type=bool),
        'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool),
    }
    return LaunchDescription([
        DeclareLaunchArgument('image_topic', default_value='/camera/image_raw/compressed'),
        DeclareLaunchArgument('compressed', default_value='true'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(package='turtlebot3_lab_vision', executable='color_detector',
             name='color_detector', output='screen', parameters=[config, common]),
        Node(package='turtlebot3_lab_vision', executable='text_detector',
             name='text_detector', output='screen', parameters=[config, common]),
    ])