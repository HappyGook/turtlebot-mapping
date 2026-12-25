"""
Text-Detector-Node

Reads text from the camera image (OCR)
"""

from dataclasses import asdict
import json

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String

from turtlebot3_lab_vision.image_utils import msg_to_bgr
from turtlebot3_lab_vision.text_detector import detect_text
from turtlebot3_lab_vision.text_detector import group_lines


class TextDetectorNode(Node):
    """Performs OCR at a limited rate on the most recent camera image"""

    def __init__(self):
        super().__init__('text_detector')
        self.declare_parameter('image_topic', '/camera/image_raw/compressed')
        self.declare_parameter('compressed', True)
        self.declare_parameter('ocr_rate_hz', 1.0)
        self.declare_parameter('lang', 'deu+eng')
        self.declare_parameter('min_conf', 60.0)

        topic = self.get_parameter('image_topic').value
        msg_type = CompressedImage if self.get_parameter('compressed').value else Image
        self.create_subscription(msg_type, topic, self._on_image, qos_profile_sensor_data)
        self._pub = self.create_publisher(String, 'vision/text', 10)
        self._pub_debug = self.create_publisher(Image, 'vision/text/debug', 1)
        self._bridge = CvBridge()
        self._latest = None
        period = 1.0 / self.get_parameter('ocr_rate_hz').value
        self.create_timer(period, self._run_ocr)

    def _on_image(self, msg):
        self._latest = msg  # only saving, the timer does the work

    def _run_ocr(self):
        msg, self._latest = self._latest, None
        if msg is None:
            return
        bgr = msg_to_bgr(msg)
        words = detect_text(bgr, self.get_parameter('lang').value,
                            self.get_parameter('min_conf').value)
        lines = group_lines(words)
        out = String()
        out.data = json.dumps({
            'stamp': {'sec': msg.header.stamp.sec, 'nanosec': msg.header.stamp.nanosec},
            'frame_id': msg.header.frame_id,
            'image_width': bgr.shape[1],
            'text': ' '.join(w.text for w in words),
            'words': [asdict(w) for w in words],
            'lines': [asdict(line) for line in lines],
        })
        self._pub.publish(out)
        for w in words:
            cv2.rectangle(bgr, (w.x, w.y), (w.x + w.w, w.y + w.h), (0, 255, 0), 2)
        dbg = self._bridge.cv2_to_imgmsg(bgr, 'bgr8')
        dbg.header = msg.header
        self._pub_debug.publish(dbg)


def main(args=None):
    """Entry point for node"""
    rclpy.init(args=args)
    node = TextDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()