"""Vision-Node: detects colored fields (HSV) and text (OCR) in camera images"""

import json

import cv2
import numpy as np
import pytesseract
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

# HSV-Ranges (OpenCV: H 0-179, S/V 0-255) TODO: calibrate on site
# Red lies on the edge of the Hue circle and therefore needs two areas
COLOR_RANGES = {
    'red':    [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (179, 255, 255))],
    'green':  [((40, 80, 50), (85, 255, 255))],
    'blue':   [((100, 120, 50), (130, 255, 255))],
    'yellow': [((20, 100, 100), (35, 255, 255))],
}


class VisionNode(Node):
    """Subscribes camera images and publishes findings as JSON"""

    def __init__(self):
        super().__init__('vision_node')
        self.declare_parameter('image_topic', '/camera/image_raw/compressed')
        self.declare_parameter('min_area', 800)
        self.declare_parameter('ocr_every_n', 10)
        self.declare_parameter('ocr_min_conf', 60.0)
        self.declare_parameter('ocr_lang', 'deu+eng')

        self.min_area = self.get_parameter('min_area').value
        self.ocr_every_n = self.get_parameter('ocr_every_n').value
        self.ocr_min_conf = self.get_parameter('ocr_min_conf').value
        self.ocr_lang = self.get_parameter('ocr_lang').value

        self.bridge = CvBridge()
        self.frame_count = 0
        self.last_texts = []

        self.sub = self.create_subscription(
            CompressedImage, self.get_parameter('image_topic').value,
            self.image_callback, qos_profile_sensor_data)
        self.det_pub = self.create_publisher(String, '/vision/detections', 10)
        self.dbg_pub = self.create_publisher(CompressedImage, '/vision/debug_image', 1)

    # ------------------------------------------------------------------
    def image_callback(self, msg: CompressedImage) -> None:
        "Processes one image: colors every frame, OCR only every n-th frame."

        frame = self.bridge.compressed_imgmsg_to_cv2(msg, 'bgr8')
        self.frame_count += 1

        colors = self.detect_colors(frame)
        if self.frame_count % self.ocr_every_n == 0:
            self.last_texts = self.detect_text(frame)

        out = String()
        out.data = json.dumps({
            'stamp': msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            'image_width': frame.shape[1],
            'colors': colors,
            'texts': self.last_texts,
        })
        self.det_pub.publish(out)
        self.publish_debug(frame, colors, self.last_texts, msg.header)

    # ------------------------------------------------------------------
    def detect_colors(self, bgr):
        """Finds colored areas using HSV threshold and contour analysis"""

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        kernel = np.ones((5, 5), np.uint8)
        found = []
        for name, ranges in COLOR_RANGES.items():
            mask = np.zeros(hsv.shape[:2], np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # Remove noise
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # Fill the gaps
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                area = cv2.contourArea(c)
                if area < self.min_area:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                m = cv2.moments(c)
                found.append({
                    'color': name, 'area': float(area),
                    'cx': int(m['m10'] / m['m00']), 'cy': int(m['m01'] / m['m00']),
                    'bbox': [x, y, w, h],
                })
        return found

    def detect_text(self, bgr):
        """Reads text using Tesseract OCR, filtered by confidence"""

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        data = pytesseract.image_to_data(
            binary, lang=self.ocr_lang, config='--psm 11',
            output_type=pytesseract.Output.DICT)
        texts = []
        for i, word in enumerate(data['text']):
            conf = float(data['conf'][i])
            if not word.strip() or conf < self.ocr_min_conf:
                continue
            texts.append({
                'text': word, 'conf': conf,
                'bbox': [data['left'][i] // 2, data['top'][i] // 2,
                         data['width'][i] // 2, data['height'][i] // 2],  # /2 because of resize
            })
        return texts

    def publish_debug(self, frame, colors, texts, header):
        """Draws detections onto the image so they can be seen in rqt"""

        for d in colors:
            x, y, w, h = d['bbox']
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.putText(frame, d['color'], (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        for t in texts:
            x, y, w, h = t['bbox']
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 255), 2)
            cv2.putText(frame, t['text'], (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        dbg = self.bridge.cv2_to_compressed_imgmsg(frame)
        dbg.header = header
        self.dbg_pub.publish(dbg)


def main(args=None):
    rclpy.init(args=args)
    node = VisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()