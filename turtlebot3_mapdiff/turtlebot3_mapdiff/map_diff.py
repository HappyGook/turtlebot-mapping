"""Map diff: compare an old map with the live Cartographer map and show what changed.

Inputs : /old_map (OccupancyGrid, nav2 map_server, frame 'old_map')
         /map     (OccupancyGrid, Cartographer, fresh run of the changed lab)
Outputs: /map_diff/markers (MarkerArray): added obstacles red, removed walls green
         /map_diff/updated (OccupancyGrid): old map with re-observed cells replaced
                           -> save with: map_saver_cli -t /map_diff/updated
         TF old_map -> map, so the live map and robot show up on top of the old map
         <save_prefix>_diff.png on shutdown (optional)

A fresh Cartographer run has its own 'map' frame (wherever the robot started), so
the new map is first aligned to the old one (see alignment.py).
Assumes both maps have the same resolution and an origin yaw of 0 (map_saver output).

RViz: map_server publishes /old_map only once (latched), so its Map display needs
Durability = Transient Local, otherwise it says "No map received" (see rviz/map_diff.rviz).
"""
import math
import os

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy import ndimage
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import MarkerArray

from turtlebot3_mapdiff.alignment import align, warp_to_pose
from turtlebot3_mapdiff.publishers import change_markers, occupancy_grid, transform


def grid(msg):
    return np.array(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)


def origin(msg):
    return np.array([msg.info.origin.position.x, msg.info.origin.position.y])


class MapDiff(Node):
    def __init__(self):
        super().__init__('map_diff')
        p = self.declare_parameter
        self.occ = p('occupied_thresh', 65).value  # same meaning as map_saver's 0.65 / 0.25
        self.free = p('free_thresh', 25).value
        self.tol_m = p('tolerance', 0.10).value     # ignore differences closer than this to a wall
        self.min_cells = p('min_blob_cells', 4).value  # drop change blobs smaller than this (noise)
        self.min_align_cells = p('min_align_cells', 100).value  # new walls needed before aligning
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
        if self.warp is None:
            #  placeholder until aligned
            self.tf_pub.sendTransform(
                transform(msg.header.frame_id, 'map', self.get_clock().now().to_msg()))

    def _on_new(self, msg):
        self.new = msg

    # ---- main loop -----------------------------------------------------
    def _tick(self):
        if self.old is None or self.new is None:
            return
        res = self.old.info.resolution
        if abs(res - self.new.info.resolution) > 1e-6:
            self.get_logger().error('old and new map resolution differ', throttle_duration_sec=10.0)
            return
        old, new = grid(self.old), grid(self.new)
        if (new >= self.occ).sum() < self.min_align_cells:  # too little seen to align reliably
            self.get_logger().info('waiting for more of the new map before aligning',
                                   throttle_duration_sec=10.0)
            return
        # re-aligned each tick: the new map grows, early matches get corrected
        self.warp = align(old >= self.occ, new >= self.occ)
        x, y, yaw = warp_to_pose(self.warp, origin(self.old), origin(self.new), res)
        self.tf_pub.sendTransform(transform(self.old.header.frame_id, self.new.header.frame_id,
                                            self.get_clock().now().to_msg(), x, y, yaw))
        self.get_logger().info(f'new map in old map: x={x:.2f} y={y:.2f} '
                               f'yaw={math.degrees(yaw):.1f} deg', throttle_duration_sec=10.0)

        # resample the new map onto the old map's grid (outside the new map = unknown)
        h, w = old.shape
        new = cv2.warpAffine(new.astype(np.float32), self.warp, (w, h),
                             flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                             borderValue=-1).astype(np.int16)

        old_occ, new_occ = old >= self.occ, new >= self.occ
        old_free = (old >= 0) & (old < self.free)
        new_free = (new >= 0) & (new < self.free)
        # a wall seen 1-2 cells off due to alignment/sensor noise is not a change
        r = max(1, round(self.tol_m / res))
        near_old = ndimage.binary_dilation(old_occ, iterations=r)
        near_new = ndimage.binary_dilation(new_occ, iterations=r)

        self.added = self._drop_small(new_occ & old_free & ~near_old)
        self.removed = self._drop_small(old_occ & new_free & ~near_new)

        self.marker_pub.publish(change_markers(self.old.header, self.old.info,
                                               self.added, self.removed))
        self.get_logger().info(f'changes: {int(self.added.sum())} cells added, '
                               f'{int(self.removed.sum())} cells removed',
                               throttle_duration_sec=10.0)
        # only confidently observed cells replace the old cells
        self.updated_pub.publish(occupancy_grid(self.old.header, self.old.info,
                                                np.where(new_occ | new_free, new, old)))

    def _drop_small(self, mask):
        labels, n = ndimage.label(mask)
        if n == 0:
            return mask
        sizes = ndimage.sum(mask, labels, range(1, n + 1))
        return np.isin(labels, np.nonzero(sizes >= self.min_cells)[0] + 1)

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
