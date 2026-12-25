"""
Color detection via HSV-Segmentation with OpenCV
"""

from dataclasses import dataclass

import cv2
import numpy as np

# One list of (lower, upper) HSV boundaries per color. OpenCV: H 0-179, S/V 0-255
# Red is located at the edge of the hue circle and therefore requires two zones
DEFAULT_RANGES = {
    'red': [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (179, 255, 255))],
    'green': [((40, 80, 60), (85, 255, 255))],
    'blue': [((100, 120, 60), (130, 255, 255))],
    #'yellow': [((20, 100, 100), (35, 255, 255))],
}


@dataclass
class ColorDetection:
    """A found color area (bounding box in pixels)."""

    name: str
    x: int
    y: int
    w: int
    h: int
    area: float


def detect_colors(bgr, ranges=None, min_area=800):
    """Finds contiguous areas of the configured colors"""
    ranges = ranges or DEFAULT_RANGES
    blurred = cv2.GaussianBlur(bgr, (5, 5), 0)           # Reduce noise
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)       # Color tone independent of brightness
    kernel = np.ones((5, 5), np.uint8)
    detections = []
    for name, bounds in ranges.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lower, upper in bounds:
            mask |= cv2.inRange(hsv, np.array(lower), np.array(upper))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)    # Pixel noise gone
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)   # Close holes
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            detections.append(ColorDetection(name, x, y, w, h, area))
    return detections


def draw_detections(bgr, detections):
    """Draws boxes and labels into a copy of the image (debug output)"""
    out = bgr.copy()
    for d in detections:
        cv2.rectangle(out, (d.x, d.y), (d.x + d.w, d.y + d.h), (255, 255, 255), 2)
        cv2.putText(out, d.name, (d.x, max(d.y - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out