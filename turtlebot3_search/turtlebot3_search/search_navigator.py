"""Search navigator (Aufgabe 5): drive so that the camera sees every wall, then
stop in the middle of the 'green' room.

Runs on the remote PC next to Nav2 (map_server + AMCL, robot already localized).
It only moves the robot; camera, recognition and the LLM run in other nodes.

Inputs : /map (OccupancyGrid, latched)          TF map -> robot_frame
         /search/goal_room (PolygonStamped)     box of the green room, map frame,
                                                sent by the recognition side
         /search/start (std_msgs/Empty)         only if autostart:=false
Outputs: Nav2 actions /navigate_to_pose and /spin
         /search/state (String)                 NAVIGATING | TURNING | DWELLING |
                                                GOTO_ROOM | WAIT_ROOM | DONE
                                                (DWELLING = robot stands still facing a wall)
         /search/viewpoints (MarkerArray)       tour, views, FOV, room centre
         /search/coverage (OccupancyGrid)       wall cells: 100 not seen yet, 0 seen

State machine:
  WAIT_INPUT -> NEXT_STOP -> NAVIGATING -> (TURN -> TURNING -> DWELL)* -> NEXT_STOP ...
             -> FINISH -> GOTO_ROOM -> DONE        (or WAIT_ROOM -> ... if no room yet)

The plan (planner.py) is made once from the map: ray-cast visibility, greedy
set cover, shortest tour. While driving, coverage is booked from the *actual*
pose after each dwell, and views whose walls are already seen are skipped.
When the room box arrives, the rest of the tour is reordered to end there.
"""
import math
from enum import Enum, auto

import numpy as np
import rclpy
from geometry_msgs.msg import PolygonStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Empty, String
from tf2_ros import Buffer, TransformException, TransformListener

from .nav2_interface import Nav2Mixin
from .planner import SearchParams, Stop, build_plan, order_stops, room_center, travel_cell
from .rviz_interface import RvizMixin
from .tour import dijkstra


class State(Enum):
    WAIT_INPUT = auto()
    NEXT_STOP = auto()
    NAVIGATING = auto()
    TURN = auto()
    TURNING = auto()
    DWELL = auto()
    FINISH = auto()
    GOTO_ROOM = auto()
    WAIT_ROOM = auto()
    DONE = auto()


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class SearchNavigator(Nav2Mixin, RvizMixin, Node):
    def __init__(self):
        super().__init__('search_navigator')
        d = SearchParams()
        # ---- camera / visibility model (see planner.SearchParams)
        self.declare_parameter('fov_deg', d.fov_deg)
        self.declare_parameter('d_min', d.d_min)
        self.declare_parameter('d_max', d.d_max)
        self.declare_parameter('max_incidence_deg', d.max_incidence_deg)
        self.declare_parameter('n_headings', d.n_headings)
        self.declare_parameter('cand_spacing', d.cand_spacing)
        self.declare_parameter('cand_clearance', d.cand_clearance)
        self.declare_parameter('robot_radius', d.robot_radius)
        self.declare_parameter('occ_min', d.occ_min)
        self.declare_parameter('gap_close_m', d.gap_close_m)
        self.declare_parameter('bounds', [0.0, 0.0, 0.0, 0.0])   # all 0 = none
        self.declare_parameter('unknown_is_wall', d.unknown_is_wall)
        self.declare_parameter('coverage_target', d.coverage_target)
        self.declare_parameter('min_gain_cells', d.min_gain_cells)
        self.declare_parameter('same_stop_bonus', d.same_stop_bonus)
        self.declare_parameter('dwell_s', d.dwell_s)
        self.declare_parameter('speed', d.speed)
        self.declare_parameter('turn_speed', d.turn_speed)
        # ---- execution
        self.declare_parameter('robot_frame', 'base_footprint')
        self.declare_parameter('autostart', True)
        self.declare_parameter('time_budget_s', 1200.0)
        self.declare_parameter('safety_margin_s', 90.0)      # kept free for the final drive
        self.declare_parameter('room_reserve_s', 60.0)       # assumed drive to an unknown room
        self.declare_parameter('room_wait_s', 120.0)         # wait for the room box after coverage
        self.declare_parameter('yaw_tolerance_deg', 10.0)
        self.declare_parameter('goal_timeout_s', 60.0)
        self.declare_parameter('room_retries', 2)
        # Nav2 goal checker (TB3 default 0.25 m is too coarse for viewpoints); <= 0 keeps Nav2's
        self.declare_parameter('controller_server', '/controller_server')
        self.declare_parameter('goal_checker', 'general_goal_checker')
        self.declare_parameter('goal_xy_tolerance', 0.10)
        self.declare_parameter('goal_yaw_tolerance', 0.15)

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        bounds = list(g('bounds'))
        self.sp = SearchParams(
            fov_deg=g('fov_deg'), d_min=g('d_min'), d_max=g('d_max'),
            max_incidence_deg=g('max_incidence_deg'), n_headings=g('n_headings'),
            cand_spacing=g('cand_spacing'), cand_clearance=g('cand_clearance'),
            robot_radius=g('robot_radius'), occ_min=g('occ_min'), gap_close_m=g('gap_close_m'),
            bounds=tuple(bounds) if any(bounds) else None, unknown_is_wall=g('unknown_is_wall'),
            coverage_target=g('coverage_target'), min_gain_cells=g('min_gain_cells'),
            same_stop_bonus=g('same_stop_bonus'), dwell_s=g('dwell_s'), speed=g('speed'),
            turn_speed=g('turn_speed'))
        self.robot_frame = g('robot_frame')
        self.started = g('autostart')
        self.budget = g('time_budget_s') - g('safety_margin_s')
        self.room_reserve = g('room_reserve_s')
        self.room_wait = g('room_wait_s')
        self.yaw_tol = math.radians(g('yaw_tolerance_deg'))
        self.room_retries = g('room_retries')

        # ---- ROS interfaces
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self._on_map, latched)
        self.create_subscription(PolygonStamped, '/search/goal_room', self._on_room, 10)
        self.create_subscription(Empty, '/search/start', self._on_start, 10)
        self.state_pub = self.create_publisher(String, '/search/state', latched)
        self._init_nav2(g('controller_server'), g('goal_timeout_s'))
        self._init_rviz(latched)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ---- run state
        self.state = State.WAIT_INPUT
        self.map_msg = None
        self.plan = None
        self.queue = []              # stops still to drive to, in order
        self.stop = None             # current stop (only the views still useful)
        self.view_i = 0
        self.covered = None          # bool per wall cell, from the actual poses
        self.room_box = None
        self.room_xy = None
        self.room_field = None       # path length to the room centre for every cell
        self.reorder = False
        self.t0 = None
        self.dwell_until = None
        self.room_deadline = None
        self.room_tries = 0
        self.stats = dict(stops=0, views=0, skipped_views=0, failed_stops=0)
        self.last_state_msg = None

        self.create_timer(0.2, self._tick)
        self.get_logger().info('search navigator up, waiting for map / pose / Nav2'
                               + ('' if self.started else ' / /search/start'))

    # ================= callbacks ========================================
    def _on_map(self, msg):
        if self.plan is not None:
            self.get_logger().info('new /map ignored: plan already made', once=True)
            return
        self.map_msg = msg

    def _on_start(self, _msg):
        self.started = True

    def _on_room(self, msg):
        pts = msg.polygon.points
        if not pts:
            return
        if msg.header.frame_id and self.map_msg is not None \
                and msg.header.frame_id != self.map_msg.header.frame_id:
            self.get_logger().warn(f'room box in frame {msg.header.frame_id}, expected '
                                   f'{self.map_msg.header.frame_id}; using it as is')
        xs, ys = [p.x for p in pts], [p.y for p in pts]
        box = (min(xs), min(ys), max(xs), max(ys))
        if box == self.room_box:
            return
        self.room_box = box
        self.get_logger().info('green room box: ' + ', '.join(f'{v:.2f}' for v in box))
        if self.plan is not None:
            self._set_room()

    def _set_room(self):
        xy = room_center(self.plan.model, self.plan.passable, self.room_box)
        if xy is None:
            self.get_logger().error('no drivable cell inside the room box -> ignored')
            return
        cell = travel_cell(self.plan, xy)
        self.room_xy = xy
        self.room_field = dijkstra(self.plan.passable, cell, self.plan.model.res)
        self.reorder = True
        self.get_logger().info(f'room centre ({xy[0]:.2f}, {xy[1]:.2f}): tour will end there')

    # ================= main loop ========================================
    def _tick(self):
        self._check_goal_timeout()
        handler = {
            State.WAIT_INPUT: self._wait_input,
            State.NEXT_STOP: self._next_stop,
            State.TURN: self._turn,
            State.DWELL: self._dwell,
            State.FINISH: self._finish,
            State.WAIT_ROOM: self._wait_room,
        }.get(self.state)
        if handler is not None:
            handler()

    def _wait_input(self):
        pose = self._robot_pose()
        if self.map_msg is None or pose is None or not self.started \
                or not self.nav2_ready():
            return
        info = self.map_msg.info
        data = np.array(self.map_msg.data, dtype=np.int16).reshape(info.height, info.width)
        try:
            self.plan = build_plan(data, info.resolution,
                                   (info.origin.position.x, info.origin.position.y),
                                   pose[:2], self.sp)
        except ValueError as e:
            self.get_logger().error(f'planning failed: {e}', throttle_duration_sec=5.0)
            self.plan = None
            return
        self.get_logger().info('plan: ' + self.plan.summary())
        if self.plan.unreachable:
            self.get_logger().warn(f'{len(self.plan.unreachable)} stops unreachable')
        self.queue = list(self.plan.stops)
        self.covered = np.zeros(self.plan.model.n_targets, dtype=bool)
        if self.room_box is not None:
            self._set_room()
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self._set_goal_tolerance(g('goal_checker'), g('goal_xy_tolerance'),
                                 g('goal_yaw_tolerance'))
        self.t0 = self.get_clock().now()
        self._publish_markers()
        self._publish_coverage()
        self.state = State.NEXT_STOP

    def _next_stop(self):
        pose = self._robot_pose()
        if pose is None:
            return
        if self.reorder and self.queue:
            self.queue, _ = order_stops(self.plan, pose[:2], self.queue, self.room_xy)
            self._publish_markers()
        self.reorder = False

        # drop views whose walls were already seen from earlier poses
        while self.queue:
            s = self.queue[0]
            keep = [(y, v) for y, v in zip(s.headings, s.views) if self._useful(v)]
            self.stats['skipped_views'] += len(s.headings) - len(keep)
            if keep:
                break
            self.queue.pop(0)
        if not self.queue:
            self.get_logger().info('all planned views done')
            self.state = State.FINISH
            return
        if self._out_of_time(pose, self.queue[0], len(keep)):
            self.get_logger().warn(f'time budget: skipping {len(self.queue)} remaining stops')
            self.queue.clear()
            self.state = State.FINISH
            return

        s = self.queue.pop(0)
        self.stop = Stop(s.x, s.y, [k[0] for k in keep], [k[1] for k in keep])
        self.view_i = 0
        self.stats['stops'] += 1
        self._publish_markers(current=0)
        self._set_state(State.NAVIGATING, 'NAVIGATING')
        self.get_logger().info(f'stop -> ({s.x:.2f}, {s.y:.2f}), {len(keep)} view(s), '
                               f'{len(self.queue)} stops left, '
                               f'coverage {100.0 * self._coverage():.0f}%')
        self._navigate(s.x, s.y, self.stop.headings[0], self._on_stop_reached)

    def _on_stop_reached(self, ok):
        if ok:
            self.state = State.TURN
        else:
            # the views would be taken from a wrong place: skip, coverage of
            # the actual pose is not booked, so the walls stay open for later stops
            self.get_logger().warn('stop not reached -> skipped')
            self.stats['failed_stops'] += 1
            self.state = State.NEXT_STOP

    def _turn(self):
        pose = self._robot_pose()
        if pose is None:
            return
        err = math.remainder(self.stop.headings[self.view_i] - pose[2], 2.0 * math.pi)
        if abs(err) <= self.yaw_tol:
            self._start_dwell()
            return
        self._set_state(State.TURNING, 'TURNING')
        if not self._spin(err, lambda ok: self._start_dwell()):
            self._start_dwell()               # no /spin server: take the view as is

    def _start_dwell(self):
        self.dwell_until = self.get_clock().now() + Duration(seconds=self.sp.dwell_s)
        self._set_state(State.DWELL, 'DWELLING')

    def _dwell(self):
        if self.get_clock().now() < self.dwell_until:
            return
        pose = self._robot_pose()
        if pose is not None:
            p = self.sp
            seen = self.plan.model.visible(pose[0], pose[1], pose[2], p.fov_deg, p.d_min,
                                           p.d_max, p.max_incidence_deg)
            self.covered[seen] = True
            self._publish_coverage()
        self.stats['views'] += 1
        self.view_i += 1
        while self.view_i < len(self.stop.headings) and \
                not self._useful(self.stop.views[self.view_i]):
            self.view_i += 1
            self.stats['skipped_views'] += 1
        self.state = State.TURN if self.view_i < len(self.stop.headings) else State.NEXT_STOP

    def _finish(self):
        if self.room_xy is None:
            if self.room_deadline is None:
                self.room_deadline = self.get_clock().now() + Duration(seconds=self.room_wait)
                self.get_logger().info(f'no green room yet, waiting up to {self.room_wait:.0f} s')
            self._set_state(State.WAIT_ROOM, 'WAIT_ROOM')
            return
        pose = self._robot_pose()
        x, y = self.room_xy
        yaw = math.atan2(y - pose[1], x - pose[0]) if pose else 0.0
        self._publish_markers()
        self._set_state(State.GOTO_ROOM, 'GOTO_ROOM')
        self.get_logger().info(f'-> green room centre ({x:.2f}, {y:.2f})')
        self._navigate(x, y, yaw, self._on_room_reached)

    def _on_room_reached(self, ok):
        if ok:
            self._done('stopped in the green room')
        elif self.room_tries < self.room_retries:
            self.room_tries += 1
            self.get_logger().warn(f'room not reached, retry {self.room_tries}')
            self.state = State.FINISH
        else:
            self._done('room NOT reached')

    def _wait_room(self):
        if self.room_xy is not None:
            self.state = State.FINISH
        elif self.get_clock().now() > self.room_deadline:
            self._done('no green room box received')

    def _done(self, why):
        self._set_state(State.DONE, 'DONE')
        elapsed = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        s = self.stats
        self.get_logger().info(
            f'DONE ({why}) after {elapsed / 60:.1f} min: coverage {100 * self._coverage():.0f}% '
            f'of coverable walls, {s["stops"]} stops, {s["views"]} views, '
            f'{s["skipped_views"]} views skipped, {s["failed_stops"]} stops failed')

    # ================= helpers ==========================================
    def _useful(self, view):
        return (~self.covered[view]).sum() >= self.sp.min_gain_cells

    def _coverage(self):
        c = self.plan.coverable
        return self.covered[c].sum() / max(1, c.sum())

    def _out_of_time(self, pose, nxt, n_views):
        """Would driving to ``nxt``, taking its views and then reaching the room
        still fit into the time budget?"""
        p = self.sp
        elapsed = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        to_stop = 1.3 * math.hypot(nxt.x - pose[0], nxt.y - pose[1]) / p.speed
        views = n_views * (p.dwell_s + math.pi / 2 / p.turn_speed) + p.stop_overhead_s
        to_room = self.room_reserve
        if self.room_field is not None:
            cell = travel_cell(self.plan, (nxt.x, nxt.y))
            d = self.room_field[cell] if cell is not None else math.inf
            to_room = d / p.speed if math.isfinite(d) else self.room_reserve
        return elapsed + to_stop + views + to_room > self.budget

    def _robot_pose(self):
        try:
            t = self.tf_buffer.lookup_transform(self.map_frame(), self.robot_frame,
                                                rclpy.time.Time())
        except TransformException:
            return None
        tr = t.transform
        return tr.translation.x, tr.translation.y, yaw_of(tr.rotation)

    def map_frame(self):
        return (self.map_msg.header.frame_id if self.map_msg else '') or 'map'

    def _set_state(self, state, text):
        self.state = state
        if text != self.last_state_msg:
            self.state_pub.publish(String(data=text))
            self.last_state_msg = text


def main(args=None):
    rclpy.init(args=args)
    node = SearchNavigator()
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
