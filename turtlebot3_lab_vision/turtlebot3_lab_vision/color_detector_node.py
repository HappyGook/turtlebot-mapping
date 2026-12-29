"""
Color-Detecing-Node 

Detects colored areas in camera image.
"""

from dataclasses import asdict
import json

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String

from turtlebot3_lab_vision.color_detector import (
    DEFAULT_RANGES, detect_colors, draw_detections)
from turtlebot3_lab_vision.image_utils import msg_to_bgr


def _flatten(bounds):
    return [v for lower, upper in bounds for v in (*lower, *upper)]


def _unflatten(values):
    values = list(values)
    return [(tuple(values[i:i + 3]), tuple(values[i + 3:i + 6]))
            for i in range(0, len(values), 6)]


class ColorDetectorNode(Node):
    """Subscribes to the camera image and publishes detected color areas as JSON"""

    def __init__(self):
        super().__init__('color_detector')
        self.declare_parameter('image_topic', '/camera/image_raw/compressed')
        self.declare_parameter('compressed', True)
        self.declare_parameter('min_area', 800)
        self.declare_parameter('publish_debug_image', True)
        for name, bounds in DEFAULT_RANGES.items():
            # Flat list per color: [H_lo,S_lo,V_lo,H_hi,S_hi,V_hi, ...]
            self.declare_parameter(f'hsv_{name}', _flatten(bounds))

        topic = self.get_parameter('image_topic').value
        msg_type = CompressedImage if self.get_parameter('compressed').value else Image
        # sensor_data-QoS (best effort) is compatible with camera publishers
        self.create_subscription(msg_type, topic, self._on_image, qos_profile_sensor_data)
        self._pub = self.create_publisher(String, 'vision/colors', 10)
        self._pub_debug = self.create_publisher(Image, 'vision/colors/debug', 1)
        self.get_logger().info(f'Listening on {topic}')

    def _ranges(self):
        return {n: _unflatten(self.get_parameter(f'hsv_{n}').value)
                for n in DEFAULT_RANGES}

    def _on_image(self, msg):
        bgr = msg_to_bgr(msg)
        if bgr is None:
            self.get_logger().warn('Image could not be decoded')
            return
        detections = detect_colors(
            bgr, self._ranges(), self.get_parameter('min_area').value)
        out = String()
        out.data = json.dumps({
            'stamp': {'sec': msg.header.stamp.sec, 'nanosec': msg.header.stamp.nanosec},
            'frame_id': msg.header.frame_id,
            'image_width': bgr.shape[1],
            'image_height': bgr.shape[0],
            'detections': [asdict(d) for d in detections],
        })
        self._pub.publish(out)
        if self.get_parameter('publish_debug_image').value:
            from cv_bridge import CvBridge
            dbg = CvBridge().cv2_to_imgmsg(draw_detections(bgr, detections), 'bgr8')
            dbg.header = msg.header
            self._pub_debug.publish(dbg)


def main(args=None):
    """Entry point of node"""
    rclpy.init(args=args)
    node = ColorDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()