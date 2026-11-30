"""Track search progress and publish a small machine-readable status summary."""

import json
import math
from typing import Any

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import String


class SearchCoordinator(Node):
    """Collect unique detections and report validated candidate-goal events."""

    def __init__(self) -> None:
        super().__init__('search_coordinator')
        self.declare_parameter('detections_topic', '/search/detections')
        self.declare_parameter('next_goal_topic', '/search/next_goal')
        self.declare_parameter('status_topic', '/search/status')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('duplicate_radius_m', 0.25)

        get = self.get_parameter
        self.map_frame = str(get('map_frame').value)
        self.duplicate_radius_m = float(get('duplicate_radius_m').value)
        self.detections: list[dict[str, Any]] = []
        self.candidate_count = 0
        self.latest_candidate: dict[str, float] | None = None
        self.status_pub = self.create_publisher(
            String, str(get('status_topic').value), 10)
        self.create_subscription(
            String, str(get('detections_topic').value), self._on_detections, 10)
        self.create_subscription(
            PoseStamped, str(get('next_goal_topic').value), self._on_candidate, 10)
        self._publish_status('waiting_for_detections')
        self.get_logger().info('Search coordinator is waiting for detections')

    def _on_detections(self, msg: String) -> None:
        """Record distinct detector outputs for the progress summary."""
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

        items = payload.get('detections')
        if not isinstance(items, list):
            self.get_logger().warning('Detection JSON must contain a detections list')
            return
        added = False
        for item in items:
            detection = self._validated_detection(item)
            if detection is None:
                continue
            if self._already_seen(detection):
                continue
            self.detections.append(detection)
            added = True
        if added:
            self._publish_status('detections_received')

    def _on_candidate(self, msg: PoseStamped) -> None:
        """Record map-valid candidate poses emitted by the search planner."""
        if msg.header.frame_id != self.map_frame:
            self.get_logger().warning(
                f'Ignoring candidate in {msg.header.frame_id}; expected {self.map_frame}')
            return
        x = float(msg.pose.position.x)
        y = float(msg.pose.position.y)
        if not math.isfinite(x) or not math.isfinite(y):
            self.get_logger().warning('Ignoring candidate pose with non-finite coordinates')
            return
        self.candidate_count += 1
        self.latest_candidate = {'x': x, 'y': y}
        self._publish_status('candidate_ready')
        self.get_logger().info(f'Candidate ready at map ({x:.2f}, {y:.2f})')

    @staticmethod
    def _validated_detection(item: Any) -> dict[str, Any] | None:
        """Extract only the color label and finite map coordinates."""
        if not isinstance(item, dict) or not isinstance(item.get('color'), str):
            return None
        point = item.get('map')
        if not isinstance(point, dict):
            return None
        try:
            x = float(point['x'])
            y = float(point['y'])
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(x) or not math.isfinite(y):
            return None
        return {'color': item['color'], 'x': x, 'y': y}

    def _already_seen(self, detection: dict[str, Any]) -> bool:
        """Deduplicate repeated frames using color and map-space distance."""
        return any(
            old['color'] == detection['color']
            and math.hypot(detection['x'] - old['x'], detection['y'] - old['y'])
            < self.duplicate_radius_m
            for old in self.detections
        )

    def _publish_status(self, state: str) -> None:
        """Publish counts and the latest candidate as a JSON status message."""
        by_color: dict[str, int] = {}
        for detection in self.detections:
            color = detection['color']
            by_color[color] = by_color.get(color, 0) + 1
        message = String()
        message.data = json.dumps({
            'state': state,
            'unique_detections': len(self.detections),
            'detections_by_color': by_color,
            'candidate_count': self.candidate_count,
            'latest_candidate': self.latest_candidate,
        }, separators=(',', ':'))
        self.status_pub.publish(message)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = SearchCoordinator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
