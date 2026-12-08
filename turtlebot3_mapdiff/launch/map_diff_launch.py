"""Serve the old map on /old_map (frame 'old_map') and start the map_diff node.

Cartographer runs separately (fresh mapping run, see Commands.md).

Usage:
  ros2 launch turtlebot3_mapdiff map_diff_launch.py map:=$HOME/maps/lab.yaml
  (rviz:=false to skip the preconfigured RViz window)
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # Stock nav2 map_server, renamed so it doesn't clash with Cartographer's /map and 'map' frame
    map_server = Node(
        package='nav2_map_server',
        executable='map_server',
        name='old_map_server',
        output='screen',
        parameters=[{'yaml_filename': LaunchConfiguration('map'),
                     'frame_id': 'old_map',
                     'topic_name': 'old_map'}],
        remappings=[('map', 'old_map')],  # fallback if topic_name isn't supported
    )

    # map_server is a lifecycle node: this configures + activates it
    lifecycle = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_old_map',
        output='screen',
        parameters=[{'autostart': True, 'node_names': ['old_map_server']}],
    )

    map_diff = Node(
        package='turtlebot3_mapdiff',
        executable='map_diff',
        output='screen',
        parameters=[{'save_prefix': LaunchConfiguration('save_prefix')}],
    )

    # old map, live map, changes and scan, with the QoS each topic needs (Fixed Frame: old_map)
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', os.path.join(get_package_share_directory('turtlebot3_mapdiff'),
                                      'rviz', 'map_diff.rviz')],
        condition=IfCondition(LaunchConfiguration('rviz')),
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'map',
            default_value=os.path.join(os.path.expanduser('~'), 'maps', 'map.yaml'),
            description='Full path to the OLD map .yaml file'),
        DeclareLaunchArgument(
            'save_prefix', default_value='',
            description='If set, <prefix>_diff.png is written on shutdown'),
        DeclareLaunchArgument('rviz', default_value='true'),
        map_server,
        lifecycle,
        map_diff,
        rviz,
    ])
