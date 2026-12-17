"""Startet Farb- und Texterkennung, Kamera-TF und Objekt-Lokalisierung."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = os.path.join(
        get_package_share_directory('turtlebot3_lab_vision'),
        'config', 'vision_params.yaml')
    sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    common = {
        'image_topic': LaunchConfiguration('image_topic'),
        'compressed': ParameterValue(LaunchConfiguration('compressed'), value_type=bool),
        'use_sim_time': sim_time,
    }
    return LaunchDescription([
        DeclareLaunchArgument('image_topic', default_value='/camera/image_raw/compressed'),
        DeclareLaunchArgument('compressed', default_value='true'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('target_frame', default_value='odom'),
        DeclareLaunchArgument('output_file', default_value='~/.ros/landmarks.yaml'),
        DeclareLaunchArgument('publish_camera_tf', default_value='true'),
        Node(package='tf2_ros', executable='static_transform_publisher',
             name='camera_tf', condition=IfCondition(LaunchConfiguration('publish_camera_tf')),
             arguments=['--x', '0.05', '--y', '0.0', '--z', '0.10',
                        '--roll', '0', '--pitch', '0', '--yaw', '0',
                        '--frame-id', 'base_link', '--child-frame-id', 'camera'],
             parameters=[{'use_sim_time': sim_time}]),
        Node(package='turtlebot3_lab_vision', executable='color_detector',
             name='color_detector', output='screen', parameters=[config, common]),
        Node(package='turtlebot3_lab_vision', executable='text_detector',
             name='text_detector', output='screen', parameters=[config, common]),
        Node(package='turtlebot3_lab_vision', executable='object_localizer',
             name='object_localizer', output='screen',
             parameters=[config, {'use_sim_time': sim_time,
                                  'target_frame': LaunchConfiguration('target_frame'),
                                  'output_file': LaunchConfiguration('output_file')}]),
    ])