"""Detect a configured color in camera images and project it onto the map floor."""

import json
import math

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Time as RosTime
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from turtlebot3_search.geometry_utils import rotate_vector


class VisualDetector(Node):
    """Find color blobs and publish their estimated floor positions as JSON."""

    def __init__(self) -> None:
        super().__init__('visual_detector')
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera_info')
        self.declare_parameter('detections_topic', '/search/detections')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('color_label', 'green')
        self.declare_parameter('hsv_lower', [35, 60, 40])
        self.declare_parameter('hsv_upper', [85, 255, 255])
        self.declare_parameter('min_area_px', 150)
        self.declare_parameter('max_detections', 10)

        get = self.get_parameter
        self.map_frame = str(get('map_frame').value)
        self.color_label = str(get('color_label').value)
        self.hsv_lower = tuple(int(v) for v in get('hsv_lower').value)
        self.hsv_upper = tuple(int(v) for v in get('hsv_upper').value)
        self.min_area_px = int(get('min_area_px').value)
        self.max_detections = int(get('max_detections').value)
        if len(self.hsv_lower) != 3 or len(self.hsv_upper) != 3:
            raise ValueError('hsv_lower and hsv_upper must each contain three values')
        limits = (179, 255, 255)
        if any(
            low < 0 or high > limit or low > high
            for low, high, limit in zip(self.hsv_lower, self.hsv_upper, limits)
        ):
            raise ValueError('HSV thresholds must be ordered within OpenCV HSV limits')
        if self.min_area_px < 1 or self.max_detections < 1:
            raise ValueError('min_area_px and max_detections must be positive')

        self.bridge = CvBridge()
        self.camera_info: CameraInfo | None = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.detections_pub = self.create_publisher(
            String, str(get('detections_topic').value), 10)

        self.create_subscription(
            CameraInfo, str(get('camera_info_topic').value), self._on_camera_info, 10)
        self.create_subscription(Image, str(get('image_topic').value), self._on_image, 10)
        self.get_logger().info(
            f'Looking for {self.color_label} HSV in {get("image_topic").value}')

    def _on_camera_info(self, msg: CameraInfo) -> None:
        """Cache the latest camera intrinsics used to turn pixels into rays."""
        self.camera_info = msg

    def _on_image(self, msg: Image) -> None:
        """Detect matching contours and publish only points projectable onto the floor."""
        if self.camera_info is None:
            self.get_logger().info(
                'Waiting for CameraInfo before projecting detections',
                throttle_duration_sec=5.0,
            )
            return

        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as error:
            self.get_logger().error(f'Could not convert camera image: {error}')
            return

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            self.hsv_lower,
            self.hsv_upper,
        )
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        found: list[dict[str, object]] = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            area = float(cv2.contourArea(contour))
            if area < self.min_area_px:
                continue
            moments = cv2.moments(contour)
            if moments['m00'] == 0:
                continue
            pixel_x = moments['m10'] / moments['m00']
            pixel_y = moments['m01'] / moments['m00']
            map_point = self._project_pixel_to_floor(
                pixel_x, pixel_y, msg.header.frame_id, msg.header.stamp)
            if map_point is None:
                continue
            image_area = max(float(image.shape[0] * image.shape[1]), 1.0)
            found.append({
                'color': self.color_label,
                # This is a relative blob-size score, not a classifier probability.
                'confidence': min(area / image_area, 1.0),
                'pixel': {'x': pixel_x, 'y': pixel_y},
                'map': {'x': map_point[0], 'y': map_point[1], 'z': map_point[2]},
            })
            if len(found) >= self.max_detections:
                break

        if found:
            payload = String()
            payload.data = json.dumps(
                {'frame_id': self.map_frame, 'detections': found},
                separators=(',', ':'),
            )
            self.detections_pub.publish(payload)
            self.get_logger().info(f'Published {len(found)} {self.color_label} detection(s)')

    def _project_pixel_to_floor(
        self,
        pixel_x: float,
        pixel_y: float,
        camera_frame: str,
        stamp: RosTime,
    ) -> tuple[float, float, float] | None:
        """Project the camera ray through a pixel onto the z=0 plane in map."""
        info = self.camera_info
        if info is None or info.k[0] <= 0.0 or info.k[4] <= 0.0:
            self.get_logger().warn('CameraInfo has invalid focal lengths')
            return None

        try:
            transform = self.tf_buffer.lookup_transform(
                self.map_frame,
                camera_frame,
                Time.from_msg(stamp),
            ).transform
        except TransformException as error:
            self.get_logger().warn(
                f'Cannot transform {camera_frame} to {self.map_frame}: {error}',
                throttle_duration_sec=5.0,
            )
            return None

        normalized_pixel = cv2.undistortPoints(
            np.asarray([[[pixel_x, pixel_y]]], dtype=np.float64),
            np.asarray(info.k, dtype=np.float64).reshape(3, 3),
            np.asarray(info.d, dtype=np.float64) if info.d else None,
        )[0, 0]
        ray_camera = (
            float(normalized_pixel[0]),
            float(normalized_pixel[1]),
            1.0,
        )
        rotation = (
            transform.rotation.x,
            transform.rotation.y,
            transform.rotation.z,
            transform.rotation.w,
        )
        ray_map = rotate_vector(ray_camera, rotation)
        origin = (
            transform.translation.x,
            transform.translation.y,
            transform.translation.z,
        )
        if ray_map[2] >= -1e-6:
            return None

        distance = -origin[2] / ray_map[2]
        if not math.isfinite(distance) or distance <= 0.0:
            return None
        return (
            origin[0] + distance * ray_map[0],
            origin[1] + distance * ray_map[1],
            0.0,
        )


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = VisualDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
