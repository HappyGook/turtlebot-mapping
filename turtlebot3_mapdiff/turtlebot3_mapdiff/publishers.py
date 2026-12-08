"""Builders for the messages map_diff publishes (the node only calls .publish)."""
import math

import numpy as np
from geometry_msgs.msg import Point, TransformStamped
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray


def transform(parent, child, stamp, x=0.0, y=0.0, yaw=0.0):
    """2D pose as a TF (defaults: identity)."""
    tf = TransformStamped()
    tf.header.stamp = stamp
    tf.header.frame_id, tf.child_frame_id = parent, child
    tf.transform.translation.x, tf.transform.translation.y = x, y
    tf.transform.rotation.z, tf.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return tf


def change_markers(header, info, added, removed):
    """One cube per changed cell: added red, removed green (masks on the grid of `info`)."""
    markers = MarkerArray()
    ox, oy, res = info.origin.position.x, info.origin.position.y, info.resolution
    for i, (name, mask, rgb) in enumerate([('added', added, (1.0, 0.0, 0.0)),
                                            ('removed', removed, (0.0, 1.0, 0.0))]):
        m = Marker(header=header, ns=name, id=i, type=Marker.CUBE_LIST)
        m.scale.x = m.scale.y = res
        m.scale.z = 0.05
        m.pose.orientation.w = 1.0
        m.color = ColorRGBA(r=rgb[0], g=rgb[1], b=rgb[2], a=0.9)
        rows, cols = np.nonzero(mask)
        m.points = [Point(x=ox + (c + 0.5) * res, y=oy + (r + 0.5) * res)
                    for r, c in zip(rows, cols)]
        markers.markers.append(m)
    return markers


def occupancy_grid(header, info, data):
    """2D int array (rows = y) -> OccupancyGrid with the given header/info."""
    msg = OccupancyGrid(header=header, info=info)
    msg.data = data.astype(np.int8).ravel().tolist()
    return msg
