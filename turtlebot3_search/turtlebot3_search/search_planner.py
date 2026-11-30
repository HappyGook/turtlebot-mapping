"""Validate visual detections against the map and publish RViz markers."""

import json
import math
from typing import Any

import rclpy
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from turtlebot3_search.geometry_utils import rotate_vector


class SearchPlanner(Node):
    """Keep distinct, traversable detections visible without moving the robot."""

    def __init__(self) -> None:
        super().__init__('search_planner')
        self.declare_parameter('map_topic', '/map')
        self.declare_parameter('detections_topic', '/search/detections')
        self.declare_parameter('markers_topic', '/search/markers')
        self.declare_parameter('next_goal_topic', '/search/next_goal')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('free_max', 50)
        self.declare_parameter('duplicate_radius_m', 0.25)

        get = self.get_parameter
        self.map_frame = str(get('map_frame').value)
        self.free_max = int(get('free_max').value)
        self.duplicate_radius_m = float(get('duplicate_radius_m').value)
        self.map_msg: OccupancyGrid | None = None
        self.found: list[dict[str, Any]] = []
        self.marker_id = 0

        self.marker_pub = self.create_publisher(
            MarkerArray, str(get('markers_topic').value), 10)
        self.goal_pub = self.create_publisher(
            PoseStamped, str(get('next_goal_topic').value), 10)
        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.create_subscription(
            OccupancyGrid, str(get('map_topic').value), self._on_map, map_qos)
        self.create_subscription(
            String, str(get('detections_topic').value), self._on_detections, 10)
        self.get_logger().info('Waiting for map and visual detections')

    def _on_map(self, msg: OccupancyGrid) -> None:
        """Keep the latest occupancy grid for checking detection locations."""
        self.map_msg = msg

    def _on_detections(self, msg: String) -> None:
        """Accept each new free-space detection and publish a marker and pose."""
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError as error:
            self.get_logger().warning(f'Ignoring malformed detection JSON: {error}')
            return
        if not isinstance(payload, dict):
            self.get_logger().warning('Detection JSON must be an object')
            return
        if payload.get('frame_id') != self.map_frame:
            self.get_logger().warning(
                f'Ignoring detections outside the configured {self.map_frame} frame')
            return

        detections = payload.get('detections')
        if not isinstance(detections, list):
            self.get_logger().warning('Detection JSON must contain a detections list')
            return
        for detection in detections:
            point = self._read_map_point(detection)
            color = detection.get('color') if isinstance(detection, dict) else None
            if point is None or not isinstance(color, str):
                self.get_logger().warning('Ignoring detection with invalid color or map point')
                continue
            if not self._is_free(point[0], point[1]):
                self.get_logger().info(
                    'Detection is not in known free map space; not publishing a goal',
                    throttle_duration_sec=5.0,
                )
                continue
            if self._is_duplicate(color, point):
                continue

            self.found.append({'color': color, 'point': point})
            self._publish_marker(color, point)
            self._publish_candidate_pose(point)
            self.get_logger().info(
                f'Accepted {color} detection at map ({point[0]:.2f}, {point[1]:.2f})')

    @staticmethod
    def _read_map_point(detection: Any) -> tuple[float, float, float] | None:
        """Read and validate the map coordinates from one JSON detection."""
        if not isinstance(detection, dict):
            return None
        point = detection.get('map')
        if not isinstance(point, dict):
            return None
        try:
            xyz = (float(point['x']), float(point['y']), float(point.get('z', 0.0)))
        except (KeyError, TypeError, ValueError):
            return None
        return xyz if all(math.isfinite(value) for value in xyz) else None

    def _is_free(self, x: float, y: float) -> bool:
        """Return whether a map-frame coordinate falls in a known free cell."""
        msg = self.map_msg
        if msg is None or msg.info.resolution <= 0.0:
            return False

        origin = msg.info.origin
        origin_rotation = (
            origin.orientation.x,
            origin.orientation.y,
            origin.orientation.z,
            origin.orientation.w,
        )
        local_x, local_y, _ = rotate_vector(
            (x - origin.position.x, y - origin.position.y, 0.0),
            (-origin_rotation[0], -origin_rotation[1],
             -origin_rotation[2], origin_rotation[3]),
        )
        grid_x = math.floor(local_x / msg.info.resolution)
        grid_y = math.floor(local_y / msg.info.resolution)
        if not (0 <= grid_x < msg.info.width and 0 <= grid_y < msg.info.height):
            return False

        value = msg.data[grid_y * msg.info.width + grid_x]
        return 0 <= value < self.free_max

    def _is_duplicate(self, color: str, point: tuple[float, float, float]) -> bool:
        """Avoid adding the same physical field again on every camera frame."""
        for previous in self.found:
            if previous['color'] != color:
                continue
            old_x, old_y, _ = previous['point']
            if math.hypot(point[0] - old_x, point[1] - old_y) < self.duplicate_radius_m:
                return True
        return False

    def _publish_marker(self, color: str, point: tuple[float, float, float]) -> None:
        """Publish a persistent, color-coded sphere in RViz."""
        palette = {
            'red': (1.0, 0.1, 0.1),
            'green': (0.1, 0.9, 0.1),
            'blue': (0.1, 0.3, 1.0),
            'yellow': (1.0, 0.9, 0.1),
        }
        red, green, blue = palette.get(color.lower(), (0.9, 0.5, 0.1))
        marker = Marker()
        marker.header.frame_id = self.map_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'search_detections'
        marker.id = self.marker_id
        self.marker_id += 1
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position = Point(x=point[0], y=point[1], z=point[2] + 0.04)
        marker.pose.orientation.w = 1.0
        marker.scale.x = marker.scale.y = marker.scale.z = 0.12
        marker.color.r = red
        marker.color.g = green
        marker.color.b = blue
        marker.color.a = 1.0

        marker_array = MarkerArray()
        marker_array.markers.append(marker)
        self.marker_pub.publish(marker_array)

    def _publish_candidate_pose(self, point: tuple[float, float, float]) -> None:
        """Publish the detection as a candidate pose; this node does not navigate."""
        pose = PoseStamped()
        pose.header.frame_id = self.map_frame
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = point[0]
        pose.pose.position.y = point[1]
        pose.pose.position.z = point[2]
        pose.pose.orientation.w = 1.0
        self.goal_pub.publish(pose)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = SearchPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
