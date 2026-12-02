"""Helperfunctions for Image convertion"""
import cv2
from cv_bridge import CvBridge
import numpy as np
from sensor_msgs.msg import CompressedImage

_BRIDGE = CvBridge()


def msg_to_bgr(msg):
    """Converts Image or CompressedImage into a BGR OpenCV image"""
    if isinstance(msg, CompressedImage):
        # JPEG-Bytes -> uint8-Array -> decoded Image
        return cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
    return _BRIDGE.imgmsg_to_cv2(msg, desired_encoding='bgr8')