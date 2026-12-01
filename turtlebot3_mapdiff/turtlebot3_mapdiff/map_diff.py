"""Map diff: compare an old map with the live Cartographer map and show what changed.

Inputs : /old_map (OccupancyGrid, nav2 map_server, frame 'old_map')
         /map     (OccupancyGrid, Cartographer, fresh run of the changed lab)
Outputs: /map_diff/markers (MarkerArray): added obstacles red, removed walls green
         /map_diff/updated (OccupancyGrid): old map with re-observed cells replaced
                           -> save with: map_saver_cli -t /map_diff/updated
         TF old_map -> map, so the live map and robot show up on top of the old map
         <save_prefix>_diff.png on shutdown (optional)

A fresh Cartographer run has its own 'map' frame (wherever the robot started), so
the new map is first aligned to the old one: initial guess from the 'initial_pose'
parameter (new start pose in the old map, 0,0,0 = started at the same spot), then
refined with OpenCV's ECC image registration on the wall cells.
Assumes both maps have the same resolution and an origin yaw of 0 (map_saver output).
"""
import math
import os

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point, TransformStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy import ndimage
from std_msgs.msg import ColorRGBA
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray


def grid(msg):
    return np.array(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)


def origin(msg):
    return np.array([msg.info.origin.position.x, msg.info.origin.position.y])


class MapDiff(Node):
    def __init__(self):
        super().__init__('map_diff')
        p = self.declare_parameter
        self.init_pose = p('initial_pose', [0.0, 0.0, 0.0]).value  # x, y, yaw of new frame in old map
        self.occ = p('occupied_thresh', 65).value  # same meaning as map_saver's 0.65 / 0.25
        self.free = p('free_thresh', 25).value
        self.tol_m = p('tolerance', 0.10).value     # ignore differences closer than this to a wall
        self.min_cells = p('min_blob_cells', 4).value  # drop change blobs smaller than this (noise)
        self.align = p('align', True).value
        self.save_prefix = os.path.expanduser(p('save_prefix', '').value)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        # best effort + volatile is compatible with whatever QoS Cartographer publishes with
        live = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(OccupancyGrid, '/old_map', self._on_old, latched)
        self.create_subscription(OccupancyGrid, '/map', self._on_new, live)
        self.marker_pub = self.create_publisher(MarkerArray, '/map_diff/markers', 1)
        self.updated_pub = self.create_publisher(OccupancyGrid, '/map_diff/updated', latched)
        self.tf_pub = StaticTransformBroadcaster(self)

        self.old = self.new = None
        self.warp = None   # 2x3 affine: old-map pixel -> new-map pixel
        self.added = self.removed = None
        self.create_timer(p('period_s', 2.0).value, self._tick)
        self.get_logger().info('map_diff started, waiting for /old_map and /map')

    def _on_old(self, msg):
        self.old = msg

    def _on_new(self, msg):
        self.new = msg

    # ---- alignment -----------------------------------------------------
    def _initial_warp(self):
        """Pixel warp from the initial_pose guess: p_old = R p_new + t."""
        x, y, yaw = self.init_pose
        R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        res = self.old.info.resolution
        # pixel (u, v) centre -> world: origin + res * (u + 0.5, v + 0.5)
        b = (R.T @ (origin(self.old) + 0.5 * res - [x, y]) - origin(self.new)) / res - 0.5
        return np.hstack([R.T, b[:, None]]).astype(np.float32)

    def _publish_tf(self):
        """Inverse of _initial_warp: turn the (refined) pixel warp back into old_map -> map."""
        res = self.old.info.resolution
        R = self.warp[:, :2].T.astype(float)
        t = origin(self.old) + 0.5 * res - R @ (origin(self.new) + res * (self.warp[:, 2] + 0.5))
        yaw = math.atan2(R[1, 0], R[0, 0])
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id = self.old.header.frame_id
        tf.child_frame_id = self.new.header.frame_id
        tf.transform.translation.x, tf.transform.translation.y = float(t[0]), float(t[1])
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.tf_pub.sendTransform(tf)

    def _refine(self, old, new):
        """ECC registration on wall images, warm-started from the last warp."""
        tmpl = (old >= self.occ).astype(np.float32)
        img = (new >= self.occ).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
        try:
            # coarse-to-fine: a strong blur widens the catch range, a light one makes it precise
            warp = self.warp.copy()
            for blur in (31, 5):
                cc, warp = cv2.findTransformECC(tmpl, img, warp, cv2.MOTION_EUCLIDEAN,
                                                criteria, None, blur)
            self.warp = warp
            self.get_logger().info(f'ECC alignment ok (correlation {cc:.2f})', once=True)
        except cv2.error as e:  # not converged: keep the previous warp
            self.get_logger().warn(f'ECC alignment failed, keeping last estimate: {e}',
                                   throttle_duration_sec=10.0)

    # ---- main loop -----------------------------------------------------
    def _tick(self):
        if self.old is None or self.new is None:
            return
        if abs(self.old.info.resolution - self.new.info.resolution) > 1e-6:
            self.get_logger().error('old and new map resolution differ', throttle_duration_sec=10.0)
            return
        old, new = grid(self.old), grid(self.new)
        if self.warp is None:
            self.warp = self._initial_warp()
        if self.align:
            self._refine(old, new)
        self._publish_tf()

        # resample the new map onto the old map's grid (outside the new map = unknown)
        h, w = old.shape
        new = cv2.warpAffine(new.astype(np.float32), self.warp, (w, h),
                             flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                             borderValue=-1).astype(np.int16)

        old_occ, new_occ = old >= self.occ, new >= self.occ
        old_free = (old >= 0) & (old < self.free)
        new_free = (new >= 0) & (new < self.free)
        # a wall seen 1-2 cells off due to alignment/sensor noise is not a change
        r = max(1, round(self.tol_m / self.old.info.resolution))
        near_old = ndimage.binary_dilation(old_occ, iterations=r)
        near_new = ndimage.binary_dilation(new_occ, iterations=r)

        self.added = self._drop_small(new_occ & old_free & ~near_old)
        self.removed = self._drop_small(old_occ & new_free & ~near_new)

        self._publish_markers()
        updated = OccupancyGrid(header=self.old.header, info=self.old.info)
        updated.data = np.where(new >= 0, new, old).astype(np.int8).ravel().tolist()
        self.updated_pub.publish(updated)

    def _drop_small(self, mask):
        labels, n = ndimage.label(mask)
        if n == 0:
            return mask
        sizes = ndimage.sum(mask, labels, range(1, n + 1))
        return np.isin(labels, np.nonzero(sizes >= self.min_cells)[0] + 1)

    def _publish_markers(self):
        info = self.old.info
        markers = MarkerArray()
        for i, (name, mask, rgb) in enumerate([('added', self.added, (1.0, 0.0, 0.0)),
                                                ('removed', self.removed, (0.0, 1.0, 0.0))]):
            m = Marker(header=self.old.header, ns=name, id=i, type=Marker.CUBE_LIST)
            m.scale.x = m.scale.y = info.resolution
            m.scale.z = 0.05
            m.pose.orientation.w = 1.0
            m.color = ColorRGBA(r=rgb[0], g=rgb[1], b=rgb[2], a=0.9)
            rows, cols = np.nonzero(mask)
            ox, oy = origin(self.old)
            m.points = [Point(x=ox + (c + 0.5) * info.resolution, y=oy + (r + 0.5) * info.resolution)
                        for r, c in zip(rows, cols)]
            markers.markers.append(m)
        self.marker_pub.publish(markers)
        self.get_logger().info(f'changes: {int(self.added.sum())} cells added, '
                               f'{int(self.removed.sum())} cells removed',
                               throttle_duration_sec=10.0)

    def save_png(self):
        """Old map in grey/black, changes in red/green, same layout as map_saver's .pgm."""
        if not self.save_prefix or self.added is None:
            return
        old = grid(self.old)
        img = np.full(old.shape + (3,), 205, np.uint8)  # unknown grey
        img[(old >= 0) & (old < self.free)] = 254
        img[old >= self.occ] = 0
        img[self.added] = (0, 0, 255)    # BGR red
        img[self.removed] = (0, 200, 0)  # BGR green
        path = f'{self.save_prefix}_diff.png'
        cv2.imwrite(path, np.flipud(img))  # grid row 0 is the bottom of the image
        self.get_logger().info(f'saved {path}')


def main():
    rclpy.init()
    node = MapDiff()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save_png()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
