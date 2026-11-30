"""Launch the first-milestone visual detector, planner, and coordinator."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    image_topic = LaunchConfiguration('image_topic')
    camera_info_topic = LaunchConfiguration('camera_info_topic')
    map_topic = LaunchConfiguration('map_topic')
    map_frame = LaunchConfiguration('map_frame')

    return LaunchDescription([
        DeclareLaunchArgument('image_topic', default_value='/camera/image_raw'),
        DeclareLaunchArgument('camera_info_topic', default_value='/camera/camera_info'),
        DeclareLaunchArgument('map_topic', default_value='/map'),
        DeclareLaunchArgument('map_frame', default_value='map'),
        Node(
            package='turtlebot3_search',
            executable='visual_detector',
            name='visual_detector',
            output='screen',
            parameters=[{
                'image_topic': image_topic,
                'camera_info_topic': camera_info_topic,
                'map_frame': map_frame,
            }],
        ),
        Node(
            package='turtlebot3_search',
            executable='search_planner',
            name='search_planner',
            output='screen',
            parameters=[{
                'map_topic': map_topic,
                'map_frame': map_frame,
            }],
        ),
        Node(
            package='turtlebot3_search',
            executable='search_coordinator',
            name='search_coordinator',
            output='screen',
            parameters=[{'map_frame': map_frame}],
        ),
    ])
