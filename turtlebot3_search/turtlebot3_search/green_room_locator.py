"""Green room locator: from the point where the green plate was seen to the
middle of its room, as a goal for the search navigator.

Runs on the remote PC next to Nav2 / the search navigator; it does not drive.

Inputs : /map (OccupancyGrid, latched)
         /green (PointStamped)            where the green plate is: a point on the
                                          wall or just in front of it. Any frame TF
                                          can turn into the map frame (map, odom,
                                          base_footprint, camera...); stamp is ignored
                                          (latest transform).
         TF map -> robot_frame            robot pose: the side of a wall the robot can
                                          see is the side the plate is on
Outputs: /search/goal_point (PointStamped, latched)   drivable middle of the room;
                                          the search navigator ends its tour there
         /green_room/box (PolygonStamped, latched)    room rectangle, map frame
         /green_room/markers (MarkerArray, latched)   rectangle, rays, plate, goal

The room is found on the map only (room_finder.py): snap the point to the
nearest wall face, cast ray bundles from there to the first wall in each of
the four directions (perpendicular to / along the plate wall), refine from
the middle of the box. A new /green point more than ``min_change`` away from
the last one is evaluated again (the newer report wins).
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Point32, PointStamped, PolygonStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import ColorRGBA, Header
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .planner import SearchParams
from .room_finder import RoomParams, find_room
from .visibility import WallModel


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class GreenRoomLocator(Node):
    def __init__(self):
        super().__init__('green_room_locator')
        rp, sp = RoomParams(), SearchParams()
        for name in RoomParams.__dataclass_fields__:
            self.declare_parameter(name, getattr(rp, name))
        # map interpretation: same as the search navigator
        for name in ('occ_min', 'gap_close_m', 'outline', 'outline_join_m', 'outline_min_frac'):
            self.declare_parameter(name, getattr(sp, name))
        self.declare_parameter('robot_frame', 'base_footprint')
        self.declare_parameter('green_topic', '/green')
        self.declare_parameter('goal_topic', '/search/goal_point')
        self.declare_parameter('min_change', 0.15)    # m: closer /green reports are the same plate
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.rp = RoomParams(**{n: g(n) for n in RoomParams.__dataclass_fields__})
        self.robot_frame = g('robot_frame')
        self.min_change = g('min_change')

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self._on_map, latched)
        self.create_subscription(PointStamped, g('green_topic'), self._on_green, 10)
        self.goal_pub = self.create_publisher(PointStamped, g('goal_topic'), latched)
        self.box_pub = self.create_publisher(PolygonStamped, '/green_room/box', latched)
        self.marker_pub = self.create_publisher(MarkerArray, '/green_room/markers', latched)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.map_msg = None
        self.model = None
        self.pending = None          # (x, y) in the map frame, waiting for the map
        self.last_xy = None          # last evaluated plate point
        self.create_timer(0.5, self._tick)
        self.get_logger().info(f'green room locator up, waiting for {g("green_topic")}')

    # ================= callbacks ========================================
    def _on_map(self, msg):
        self.map_msg = msg
        self.model = None            # rebuilt on the next request

    def _on_green(self, msg):
        xy = self._to_map(msg)
        if xy is None:
            return
        if self.last_xy is not None and \
                math.hypot(xy[0] - self.last_xy[0], xy[1] - self.last_xy[1]) < self.min_change:
            return                   # same plate again
        self.get_logger().info(f'green plate at ({xy[0]:.2f}, {xy[1]:.2f}) [map]')
        self.pending = xy
        self._tick()

    def _tick(self):
        if self.pending is None:
            return
        if self.map_msg is None:
            self.get_logger().info('green plate received, waiting for /map',
                                   throttle_duration_sec=5.0)
            return
        xy, self.pending = self.pending, None
        self._locate(xy)

    # ================= the work =========================================
    def _locate(self, xy):
        pose = self._robot_pose()
        robot_xy = pose[:2] if pose else None
        if self.model is None and not self._build_model(robot_xy or xy):
            return
        room = find_room(self.model, xy, robot_xy, self.rp)
        if room is None:
            self.get_logger().error(f'({xy[0]:.2f}, {xy[1]:.2f}): neither near a wall nor in '
                                    'free space -> ignored')
            return
        self.last_xy = xy
        depth, width = room.size
        heading = math.degrees(math.atan2(room.u[1], room.u[0]))
        self.get_logger().info(
            f'room {depth:.2f} x {width:.2f} m (depth along {heading:.0f} deg from the plate '
            f'wall), centre ({room.centre[0]:.2f}, {room.centre[1]:.2f}) -> goal '
            f'({room.goal[0]:.2f}, {room.goal[1]:.2f})')
        if room.open_sides:
            self.get_logger().warn(f'no wall within {self.rp.max_range:.1f} m on side(s) '
                                   f'{", ".join(room.open_sides)}: room may be too large')
        hdr = Header(frame_id=self.map_frame(), stamp=self.get_clock().now().to_msg())
        self.goal_pub.publish(PointStamped(header=hdr, point=Point(x=float(room.goal[0]),
                                                                  y=float(room.goal[1]))))
        box = PolygonStamped(header=hdr)
        box.polygon.points = [Point32(x=float(x), y=float(y)) for x, y in room.corners()]
        self.box_pub.publish(box)
        self.marker_pub.publish(room_markers(hdr, room, xy))

    def _build_model(self, start_xy):
        info = self.map_msg.info
        data = np.array(self.map_msg.data, dtype=np.int16).reshape(info.height, info.width)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        try:
            self.model = WallModel(data, info.resolution,
                                   (info.origin.position.x, info.origin.position.y), start_xy,
                                   occ_min=g('occ_min'), gap_close_m=g('gap_close_m'),
                                   outline=g('outline'), outline_join_m=g('outline_join_m'),
                                   outline_min_frac=g('outline_min_frac'))
        except ValueError as e:
            self.get_logger().error(f'map model failed: {e}')
            return False
        return True

    # ================= helpers ==========================================
    def map_frame(self):
        return (self.map_msg.header.frame_id if self.map_msg else '') or 'map'

    def _lookup(self, source):
        """(x, y, yaw) of ``source`` in the map frame, latest transform, or None."""
        try:
            t = self.tf_buffer.lookup_transform(self.map_frame(), source, rclpy.time.Time())
        except TransformException as e:
            self.get_logger().warn(f'no transform {self.map_frame()} <- {source}: {e}',
                                   throttle_duration_sec=5.0)
            return None
        tr = t.transform
        return tr.translation.x, tr.translation.y, yaw_of(tr.rotation)

    def _to_map(self, msg):
        frame = msg.header.frame_id or self.map_frame()
        x, y = msg.point.x, msg.point.y
        if frame == self.map_frame():
            return x, y
        tf = self._lookup(frame)
        if tf is None:
            return None
        tx, ty, yaw = tf
        c, s = math.cos(yaw), math.sin(yaw)
        return tx + c * x - s * y, ty + s * x + c * y

    def _robot_pose(self):
        return self._lookup(self.robot_frame)


def room_markers(header, room, reported_xy):
    out = MarkerArray()
    out.markers.append(Marker(header=header, action=Marker.DELETEALL))

    def mk(ns, kind, color, scale):
        m = Marker(header=header, ns=ns, id=0, type=kind)
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = scale
        m.color = ColorRGBA(r=color[0], g=color[1], b=color[2], a=color[3])
        out.markers.append(m)
        return m

    def pt(xy, z=0.03):
        return Point(x=float(xy[0]), y=float(xy[1]), z=z)

    box = mk('box', Marker.LINE_STRIP, (0.0, 0.8, 0.2, 1.0), 0.02)
    box.points = [pt(c) for c in room.corners() + room.corners()[:1]]
    rays = mk('rays', Marker.LINE_LIST, (0.0, 0.7, 0.9, 0.5), 0.005)
    for a, b in room.rays:
        rays.points += [pt(a, 0.02), pt(b, 0.02)]
    plate = mk('plate', Marker.SPHERE, (1.0, 0.1, 0.1, 1.0), 0.08)
    plate.pose.position = pt(reported_xy, 0.05)
    goal = mk('goal', Marker.CYLINDER, (0.0, 0.8, 0.2, 0.8), 0.2)
    goal.scale.z = 0.02
    goal.pose.position = pt(room.goal, 0.01)
    return out


def main(args=None):
    rclpy.init(args=args)
    node = GreenRoomLocator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
