"""Publish saved Lab-Vision landmarks as RViz markers."""
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray
from turtlebot3_lab_vision.landmark_map_io import load_landmarks

COLORS = {'red': (1.0, 0.0, 0.0), 'green': (0.0, 1.0, 0.0),
          'blue': (0.0, 0.0, 1.0), 'yellow': (1.0, 1.0, 0.0)}
TEXT_COLOR = (1.0, 0.6, 0.0)


def markers_from_document(document):
    """Convert saved landmark coordinates to an RViz MarkerArray."""
    markers = MarkerArray()
    clear = Marker()
    clear.action = Marker.DELETEALL
    markers.markers.append(clear)

    for landmark in document['landmarks']:
        frame = document['frame']
        kind = landmark['kind']
        label = landmark['label']
        marker_id = landmark['id']
        color = COLORS.get(label, TEXT_COLOR) if kind == 'color' else TEXT_COLOR

        body = Marker()
        body.header.frame_id = frame
        body.ns, body.id = 'landmarks', marker_id
        body.type, body.action = Marker.CUBE, Marker.ADD
        body.pose.position.x, body.pose.position.y = landmark['x'], landmark['y']
        body.pose.orientation.w = 1.0
        body.scale.x = body.scale.y = body.scale.z = 0.15
        body.color.r, body.color.g, body.color.b = color
        body.color.a = 1.0
        markers.markers.append(body)

        text = Marker()
        text.header.frame_id = frame
        text.ns, text.id = 'labels', marker_id
        text.type, text.action = Marker.TEXT_VIEW_FACING, Marker.ADD
        text.pose.position.x, text.pose.position.y = landmark['x'], landmark['y']
        text.pose.position.z = 0.2
        text.pose.orientation.w = 1.0
        text.text = f'{label} ({landmark.get("count", 0)})'
        text.scale.z = 0.12
        text.color.r = text.color.g = text.color.b = text.color.a = 1.0
        markers.markers.append(text)

    return markers


class LandmarkMapViewer(Node):
    """Publish a saved landmark file once using transient-local durability."""

    def __init__(self):
        super().__init__('landmark_map_viewer')
        self.declare_parameter('landmarks_file', '')
        self.declare_parameter('map_file', '')
        self.declare_parameter('map_frame', 'map')

        landmarks_file = self.get_parameter('landmarks_file').value
        if not landmarks_file:
            raise ValueError('landmarks_file must point to a saved landmark file')
        map_file = self.get_parameter('map_file').value
        map_frame = self.get_parameter('map_frame').value
        document = load_landmarks(landmarks_file, map_frame, map_file)
        markers = markers_from_document(document)

        qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE)
        self._publisher = self.create_publisher(
            MarkerArray, '/vision/saved_landmarks', qos)
        self._publisher.publish(markers)
        self.get_logger().info(
            f'published {len(document["landmarks"])} landmarks from {landmarks_file} '
            f'in frame {map_frame}')


def main(args=None):
    rclpy.init(args=args)
    node = LandmarkMapViewer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
