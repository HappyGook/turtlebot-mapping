"""
Text-Detector-Node

Finds text-like ink in every image (vision/text_regions, fast) and reads it (vision/text, OCR)
"""

from concurrent.futures import ThreadPoolExecutor
import json
import threading

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String

from turtlebot3_lab_vision.image_utils import msg_to_bgr
from turtlebot3_lab_vision.text_detector import find_text, read_region


class TextDetectorNode(Node):
    """Looks for text at a fixed rate; OCR runs in its own thread on the newest find"""

    def __init__(self):
        super().__init__('text_detector')
        self.declare_parameter('image_topic', '/camera/image_raw/compressed')
        self.declare_parameter('compressed', True)
        self.declare_parameter('rate_hz', 5.0)
        self.declare_parameter('lang', 'deu+eng')
        self.declare_parameter('min_conf', 25.0)
        self.declare_parameter('ocr_timeout_s', 3.0)

        topic = self.get_parameter('image_topic').value
        msg_type = CompressedImage if self.get_parameter('compressed').value else Image
        self.create_subscription(msg_type, topic, self._on_image, qos_profile_sensor_data)
        self._pub_regions = self.create_publisher(String, 'vision/text_regions', 10)
        self._pub = self.create_publisher(String, 'vision/text', 10)
        self._pub_debug = self.create_publisher(Image, 'vision/text/debug', 1)
        self._bridge = CvBridge()
        self._latest = None
        self._job = None                        # newest find, waiting for the OCR thread
        self._wake = threading.Condition()
        self._running = True
        self._pool = ThreadPoolExecutor(3)      # one tesseract process each
        self._thread = threading.Thread(target=self._ocr_loop, daemon=True)
        self._thread.start()
        self.create_timer(1.0 / self.get_parameter('rate_hz').value, self._look)

    def _on_image(self, msg):
        self._latest = msg  # only saving, the timer does the work

    @staticmethod
    def _header(msg, bgr):
        stamp = msg.header.stamp
        return {'stamp': {'sec': stamp.sec, 'nanosec': stamp.nanosec},
                'frame_id': msg.header.frame_id,
                'image_width': bgr.shape[1], 'image_height': bgr.shape[0]}

    @staticmethod
    def _box(region):
        return dict(zip('xywh', region.box), letters=region.letters)

    def _look(self):
        msg, self._latest = self._latest, None
        if msg is None:
            return
        bgr = msg_to_bgr(msg)
        if bgr is None:
            self.get_logger().warn('Image could not be decoded')
            return
        regions, ink = find_text(bgr)
        self._pub_regions.publish(String(data=json.dumps(
            {**self._header(msg, bgr), 'regions': [self._box(r) for r in regions]})))
        if regions:
            with self._wake:
                self._job = (msg, bgr, regions, ink)    # replaces an older one
                self._wake.notify()

    def _ocr_loop(self):
        while True:
            with self._wake:
                self._wake.wait_for(lambda: self._job is not None or not self._running)
                if not self._running:
                    return
                job, self._job = self._job, None
            try:
                self._read(*job)
            except Exception as exc:            # keep the thread alive
                if self._running:
                    self.get_logger().warn(f'OCR failed: {exc}', throttle_duration_sec=5.0)

    def _read(self, msg, bgr, regions, ink):
        min_conf = self.get_parameter('min_conf').value
        blocks = []
        for region in regions[:2]:
            rows = read_region(ink, region, self.get_parameter('lang').value,
                               self.get_parameter('ocr_timeout_s').value, self._pool)
            sure = all(text and conf >= min_conf for text, conf in rows)
            size = sum(len(text) for text, _ in rows)
            blocks.append({**self._box(region),
                           'text': ' '.join(t for t, _ in rows if t),
                           'conf': sum(c * len(t) for t, c in rows) / size if size else 0.0,
                           'complete': sure})
        self._pub.publish(String(data=json.dumps(
            {**self._header(msg, bgr), 'blocks': blocks})))
        for b in blocks:
            cv2.rectangle(bgr, (b['x'], b['y']), (b['x'] + b['w'], b['y'] + b['h']),
                          (0, 255, 0) if b['complete'] else (0, 165, 255), 2)
            cv2.putText(bgr, f"{b['text']} {b['conf']:.0f}", (b['x'], max(b['y'] - 6, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        dbg = self._bridge.cv2_to_imgmsg(bgr, 'bgr8')
        dbg.header = msg.header
        self._pub_debug.publish(dbg)

    def stop(self):
        with self._wake:
            self._running = False
            self._wake.notify()
        self._pool.shutdown(wait=False)


def main(args=None):
    """Entry point for node"""
    rclpy.init(args=args)
    node = TextDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
