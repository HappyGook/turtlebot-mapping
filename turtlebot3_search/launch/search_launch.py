"""Start the search navigator (Aufgabe 5).

Needs Nav2 with map_server + AMCL running and the robot localized, e.g.
  ros2 launch turtlebot3_autoloc localize_launch.py map:=$HOME/maps/lab.yaml

Usage:
  ros2 launch turtlebot3_search search_launch.py
  ros2 launch turtlebot3_search search_launch.py params:=/path/to/my_params.yaml

Also starts the green room locator (green:=false to leave it out). The
recognition side reports the green plate as a point on its wall:
  ros2 topic pub --once /green geometry_msgs/PointStamped \
    "{header: {frame_id: map}, point: {x: 0.83, y: 0.25}}"
-> the locator finds the room around it and sends its middle on /search/goal_point.
Or, without the locator, the green room as a box in the map frame:
  ros2 topic pub --once /search/goal_room geometry_msgs/PolygonStamped \
    "{header: {frame_id: map}, polygon: {points: [{x: 0.3, y: -1.0}, {x: 1.0, y: -0.3}]}}"
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_params = os.path.join(get_package_share_directory('turtlebot3_search'),
                                  'config', 'search_params.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('params', default_value=default_params,
                              description='parameter file of the search navigator'),
        DeclareLaunchArgument('green', default_value='true',
                              description='also start the green room locator (/green)'),
        Node(
            package='turtlebot3_search',
            executable='search_navigator',
            name='search_navigator',
            output='screen',
            parameters=[LaunchConfiguration('params')],
        ),
        Node(
            package='turtlebot3_search',
            executable='green_room_locator',
            name='green_room_locator',
            output='screen',
            parameters=[LaunchConfiguration('params')],
            condition=IfCondition(LaunchConfiguration('green')),
        ),
    ])
