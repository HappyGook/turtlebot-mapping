"""Autonomous mapping: Cartographer (custom lab .lua config) + Nav2 + explorer.

The explorer node itself does not start SLAM; it uses whatever publishes /map.
This launch makes sure Cartographer runs with the lab config (keeps box walls,
stable poses), which is needed for a correct map.

Usage:
  ros2 launch turtlebot3_explorer explore_launch.py save_prefix:=$HOME/maps/<name>
  # other config:  configuration_basename:=turtlebot3_lab_2d.lua
  # other dir:     cartographer_config_dir:=/path/to/config/cartographer
  # Nav2 already running elsewhere:  nav2:=false
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node

DEFAULT_CONFIG_DIR = os.path.join(
    os.path.expanduser('~'), 'turtlebot3_ws', 'turtlebot-mapping', 'config', 'cartographer')


def generate_launch_description():
    config_dir = LaunchConfiguration('cartographer_config_dir')
    config_basename = LaunchConfiguration('configuration_basename')
    use_sim_time = LaunchConfiguration('use_sim_time')

    cartographer = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('turtlebot3_cartographer'),
            'launch', 'cartographer.launch.py')),
        launch_arguments={
            'use_sim_time': use_sim_time,
            'cartographer_config_dir': config_dir,
            'configuration_basename': config_basename,
        }.items(),
    )

    # map comes from Cartographer -> navigation only (no map_server / AMCL)
    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('nav2_bringup'),
            'launch', 'navigation_launch.py')),
        launch_arguments={'use_sim_time': use_sim_time}.items(),
        condition=IfCondition(LaunchConfiguration('nav2')),
    )

    # waits in WAIT_FOR_DATA until /map and TF are there
    explorer = Node(
        package='turtlebot3_explorer',
        executable='explorer',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'robot_frame': LaunchConfiguration('robot_frame'),
            'save_prefix': LaunchConfiguration('save_prefix'),
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'cartographer_config_dir', default_value=DEFAULT_CONFIG_DIR,
            description='Directory with the custom Cartographer .lua files'),
        DeclareLaunchArgument(
            'configuration_basename', default_value='turtlebot3_lab_2d_stable.lua',
            description='Cartographer .lua config file inside cartographer_config_dir'),
        DeclareLaunchArgument('use_sim_time', default_value='False'),
        DeclareLaunchArgument('nav2', default_value='true',
                              description='Also start Nav2 navigation'),
        DeclareLaunchArgument('robot_frame', default_value='base_footprint'),
        DeclareLaunchArgument(
            'save_prefix',
            default_value=os.path.join(os.path.expanduser('~'), 'maps', 'lab_map'),
            description='Output prefix for .pgm/.yaml/.pbstream'),
        LogInfo(msg=['Cartographer config: ',
                     PathJoinSubstitution([config_dir, config_basename])]),
        cartographer,
        nav2,
        explorer,
    ])
