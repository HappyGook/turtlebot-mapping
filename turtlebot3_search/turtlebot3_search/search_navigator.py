"""Search navigator (Aufgabe 5): drive so that the camera sees every wall, then
stop in the middle of the 'green' room.

Runs on the remote PC next to Nav2 (map_server + AMCL, robot already localized).
It only moves the robot; camera, recognition and the LLM run in other nodes.

Inputs : /map (OccupancyGrid, latched)          TF map -> robot_frame
         /global_costmap/costmap (OccupancyGrid) keeps stops out of Nav2's inscribed zone
         /search/goal_room (PolygonStamped)     box of the green room, map frame,
                                                sent by the recognition side
         /search/inspect (PointStamped)         "something is there, look closer":
                                                approximate point on a wall, map frame
         /search/start (std_msgs/Empty)         only if autostart:=false
Outputs: Nav2 actions /navigate_to_pose and /spin
         /search/state (String)                 NAVIGATING | TURNING | DWELLING | LINGER |
                                                INSPECTING | GOTO_ROOM | WAIT_ROOM | DONE
                                                (DWELLING/INSPECTING: robot stands still
                                                facing a wall; LINGER: last chance to send
                                                /search/inspect before it leaves the stop)
         /search/viewpoints (MarkerArray)       tour, views, FOV, room centre
         /search/coverage (OccupancyGrid)       wall cells: 100 not seen yet, 0 seen

State machine:
  WAIT_INPUT -> NEXT_STOP -> NAVIGATING -> (TURN -> TURNING -> DWELL)* -> [correction view]
             -> LINGER -> NEXT_STOP ... -> [mop-up stops] -> FINISH -> GOTO_ROOM -> DONE
                                                         (or WAIT_ROOM -> ... if no room yet)
  /search/inspect requests are served at NEXT_STOP before the next tour stop.

The plan (planner.py) is made once from the map: ray-cast visibility with pose
margins, greedy set cover over stops, shortest tour. While driving, coverage is
booked from the *actual* pose (a face counts if seen at the start AND the end of
a dwell); views whose walls are already seen are skipped, faces a stop missed
get one correction view, and what is still missing at the end gets mop-up stops.
"""
import math
from enum import Enum, auto

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PolygonStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Empty, String
from tf2_ros import Buffer, TransformException, TransformListener

from .nav2_interface import Nav2Mixin
from .planner import (SearchParams, Stop, build_plan, correction_heading, inspect_view,
                      order_stops, room_center, select_stops, travel_cell)
from .rviz_interface import RvizMixin
from .tour import dijkstra


class State(Enum):
    WAIT_INPUT = auto()
    NEXT_STOP = auto()
    NAVIGATING = auto()
    TURN = auto()
    TURNING = auto()
    DWELL = auto()
    LINGER = auto()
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
        # ---- camera / visibility model / planning (see planner.SearchParams)
        for name in ('fov_deg', 'd_min', 'd_max', 'max_incidence_deg', 'n_headings',
                     'cand_spacing', 'cand_clearance', 'robot_radius', 'occ_min', 'gap_close_m',
                     'unknown_is_wall', 'coverage_target', 'min_gain_cells', 'pos_margin',
                     'yaw_margin_deg', 'stop_cost_s', 'tight_stop_cost_s', 'comfort_clearance',
                     'max_cost', 'merge_radius', 'dwell_s', 'speed', 'turn_speed'):
            self.declare_parameter(name, getattr(d, name))
        self.declare_parameter('bounds', [0.0, 0.0, 0.0, 0.0])   # all 0 = none
        # ---- execution
        self.declare_parameter('robot_frame', 'base_footprint')
        self.declare_parameter('autostart', True)
        self.declare_parameter('use_costmap', True)
        self.declare_parameter('costmap_wait_s', 5.0)        # plan without it after this
        self.declare_parameter('time_budget_s', 1200.0)
        self.declare_parameter('safety_margin_s', 90.0)      # kept free for the final drive
        self.declare_parameter('room_reserve_s', 60.0)       # assumed drive to an unknown room
        self.declare_parameter('room_wait_s', 120.0)         # wait for the room box after coverage
        self.declare_parameter('yaw_tolerance_deg', 6.0)     # larger heading error -> Spin
        self.declare_parameter('goal_timeout_s', 60.0)
        self.declare_parameter('room_retries', 2)
        self.declare_parameter('corrections_per_stop', 1)    # extra views for missed faces
        self.declare_parameter('mopup_rounds', 1)            # re-plan rounds for missed faces
        self.declare_parameter('linger_s', 1.0)              # wait after a stop for /search/inspect
        self.declare_parameter('inspect_dwell_s', 5.0)
        self.declare_parameter('inspect_radius', 0.3)        # requests closer than this: same spot
        # Nav2 goal checker (TB3 default 0.25 m is too coarse for viewpoints); <= 0 keeps Nav2's
        self.declare_parameter('controller_server', '/controller_server')
        self.declare_parameter('goal_checker', 'general_goal_checker')
        self.declare_parameter('goal_xy_tolerance', 0.10)
        self.declare_parameter('goal_yaw_tolerance', 0.10)

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        bounds = list(g('bounds'))
        self.sp = SearchParams(**{n: g(n) for n in SearchParams.__dataclass_fields__
                                  if n not in ('bounds', 'exact_max', 'stop_overhead_s')},
                               bounds=tuple(bounds) if any(bounds) else None)
        self.robot_frame = g('robot_frame')
        self.started = g('autostart')
        self.use_costmap = g('use_costmap')
        self.costmap_wait = g('costmap_wait_s')
        self.budget = g('time_budget_s') - g('safety_margin_s')
        self.room_reserve = g('room_reserve_s')
        self.room_wait = g('room_wait_s')
        self.yaw_tol = math.radians(g('yaw_tolerance_deg'))
        self.room_retries = g('room_retries')
        self.max_corrections = g('corrections_per_stop')
        self.mopup_left = g('mopup_rounds')
        self.linger = g('linger_s')
        self.inspect_dwell = g('inspect_dwell_s')
        self.inspect_radius = g('inspect_radius')

        # ---- ROS interfaces
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self._on_map, latched)
        self.create_subscription(OccupancyGrid, '/global_costmap/costmap', self._on_costmap,
                                 latched)
        self.create_subscription(PolygonStamped, '/search/goal_room', self._on_room, 10)
        self.create_subscription(PointStamped, '/search/inspect', self._on_inspect, 10)
        self.create_subscription(Empty, '/search/start', self._on_start, 10)
        self.state_pub = self.create_publisher(String, '/search/state', latched)
        self._init_nav2(g('controller_server'), g('goal_timeout_s'))
        self._init_rviz(latched)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ---- run state
        self.state = State.WAIT_INPUT
        self.map_msg = None
        self.costmap = None          # (data, res, ox, oy) of the Nav2 global costmap
        self.ready_since = None      # map + pose + Nav2 there (for costmap_wait_s)
        self.plan = None
        self.queue = []              # stops still to drive to, in order
        self.stop = None             # current stop (only the views still useful)
        self.view_i = 0
        self.corrections = 0         # correction views taken at the current stop
        self.covered = None          # bool per wall face, from the actual poses
        self.dwell_pose = None       # pose at the start of the running dwell
        self.inspect_todo = []       # requested points (x, y) not yet inspected
        self.inspect_done = []       # points already inspected
        self.room_box = None
        self.room_xy = None
        self.room_field = None       # path length to the room centre for every cell
        self.reorder = False
        self.t0 = None
        self.timer_until = None      # end of the running dwell / linger
        self.room_deadline = None
        self.room_tries = 0
        self.stats = dict(stops=0, views=0, skipped_views=0, failed_stops=0, corrections=0,
                          mopup_stops=0, inspections=0)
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

    def _on_costmap(self, msg):
        i = msg.info
        self.costmap = (np.array(msg.data, dtype=np.int16).reshape(i.height, i.width),
                        i.resolution, i.origin.position.x, i.origin.position.y)

    def _on_start(self, _msg):
        self.started = True

    def _on_room(self, msg):
        pts = msg.polygon.points
        if not pts:
            return
        self._check_frame(msg.header.frame_id, 'room box')
        xs, ys = [p.x for p in pts], [p.y for p in pts]
        box = (min(xs), min(ys), max(xs), max(ys))
        if box == self.room_box:
            return
        self.room_box = box
        self.get_logger().info('green room box: ' + ', '.join(f'{v:.2f}' for v in box))
        if self.plan is not None:
            self._set_room()

    def _on_inspect(self, msg):
        self._check_frame(msg.header.frame_id, 'inspect point')
        xy = (msg.point.x, msg.point.y)
        if any(math.hypot(xy[0] - a, xy[1] - b) < self.inspect_radius
               for a, b in self.inspect_todo + self.inspect_done):
            return                          # same spot already requested / inspected
        self.inspect_todo.append(xy)
        self.get_logger().info(f'inspect request ({xy[0]:.2f}, {xy[1]:.2f})')
        if self.state == State.LINGER:
            self.state = State.NEXT_STOP    # no need to wait out the linger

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
            State.LINGER: self._linger,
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
        now = self.get_clock().now()
        if self.ready_since is None:
            self.ready_since = now
        if self.use_costmap and self.costmap is None:
            if (now - self.ready_since).nanoseconds * 1e-9 < self.costmap_wait:
                return
            self.get_logger().warn('no /global_costmap/costmap: planning without it')
        info = self.map_msg.info
        data = np.array(self.map_msg.data, dtype=np.int16).reshape(info.height, info.width)
        try:
            self.plan = build_plan(data, info.resolution,
                                   (info.origin.position.x, info.origin.position.y),
                                   pose[:2], self.sp,
                                   costmap=self.costmap if self.use_costmap else None)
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
        if self.inspect_todo and self._start_inspection(pose):
            return
        if self.reorder and self.queue:
            self.queue, _ = order_stops(self.plan, pose[:2], self.queue, self.room_xy)
            self._publish_markers()
        self.reorder = False

        # drop views whose walls were already seen from earlier poses
        keep = []
        while self.queue:
            s = self.queue[0]
            keep = [(y, v) for y, v in zip(s.headings, s.views) if self._useful(v)]
            self.stats['skipped_views'] += len(s.headings) - len(keep)
            if keep:
                break
            self.queue.pop(0)
        if not self.queue:
            if self._plan_mopup(pose):
                return                      # next tick drives the mop-up stops
            self.get_logger().info('all planned views done')
            self.state = State.FINISH
            return
        if self._out_of_time(pose, self.queue[0], len(keep)):
            self.get_logger().warn(f'time budget: skipping {len(self.queue)} remaining stops')
            self.queue.clear()
            self.mopup_left = 0
            self.state = State.FINISH
            return

        s = self.queue.pop(0)
        self.stop = Stop(s.x, s.y, [k[0] for k in keep], [k[1] for k in keep])
        self.view_i = 0
        self.corrections = 0
        self.stats['stops'] += 1
        self._publish_markers(current=0)
        self._set_state(State.NAVIGATING, 'NAVIGATING')
        self.get_logger().info(f'stop -> ({s.x:.2f}, {s.y:.2f}), {len(keep)} view(s), '
                               f'{len(self.queue)} stops left, '
                               f'coverage {100.0 * self._coverage():.0f}%')
        self._navigate(s.x, s.y, self.stop.headings[0], self._on_stop_reached)

    def _on_stop_reached(self, ok):
        if ok:
            pose = self._robot_pose()
            if pose is not None:
                off = math.hypot(pose[0] - self.stop.x, pose[1] - self.stop.y)
                if off > 0.12:            # Nav2 xy tolerance 0.10 + noise
                    self.get_logger().warn(f'Nav2 succeeded {off:.2f} m from the stop '
                                           '(goal in costmap?), views from the actual pose')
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
        inspecting = self.stop.inspect
        dwell = self.inspect_dwell if inspecting else self.sp.dwell_s
        self.dwell_pose = self._robot_pose()
        self.timer_until = self.get_clock().now() + Duration(seconds=dwell)
        self._set_state(State.DWELL, 'INSPECTING' if inspecting else 'DWELLING')

    def _dwell(self):
        if self.get_clock().now() < self.timer_until:
            return
        self._book_view()
        self.stats['views'] += 1
        self.view_i += 1
        while self.view_i < len(self.stop.headings) and \
                not self._useful(self.stop.views[self.view_i]):
            self.view_i += 1
            self.stats['skipped_views'] += 1
        if self.view_i < len(self.stop.headings) or self._add_correction():
            self.state = State.TURN
            return
        self.timer_until = self.get_clock().now() + Duration(seconds=self.linger)
        self._set_state(State.LINGER, 'LINGER')

    def _linger(self):
        if self.inspect_todo or self.get_clock().now() >= self.timer_until:
            self.state = State.NEXT_STOP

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
        elif self.inspect_todo:
            self.state = State.NEXT_STOP    # serve the request, then come back here
        elif self.get_clock().now() > self.room_deadline:
            self._done('no green room box received')

    def _done(self, why):
        self._set_state(State.DONE, 'DONE')
        elapsed = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        s = self.stats
        self.get_logger().info(
            f'DONE ({why}) after {elapsed / 60:.1f} min: coverage {100 * self._coverage():.0f}% '
            f'of coverable walls, {s["stops"]} stops ({s["mopup_stops"]} mop-up, '
            f'{s["inspections"]} inspections), {s["views"]} views ({s["corrections"]} '
            f'corrections), {s["skipped_views"]} views skipped, {s["failed_stops"]} stops failed')

    # ================= closed loop: booking, corrections, mop-up, inspection
    def _book_view(self):
        """A face counts as seen if it was in view at the start AND the end of the
        dwell (the robot drifts a few degrees after a Spin)."""
        pose = self._robot_pose()
        if pose is None:
            return
        p = self.sp
        seen = np.zeros_like(self.covered)
        seen[self.plan.model.visible(*pose, p.fov_deg, p.d_min, p.d_max,
                                     p.max_incidence_deg)] = True
        if self.dwell_pose is not None:
            start = np.zeros_like(self.covered)
            start[self.plan.model.visible(*self.dwell_pose, p.fov_deg, p.d_min, p.d_max,
                                          p.max_incidence_deg)] = True
            seen &= start
        self.covered |= seen
        self._publish_coverage()

    def _add_correction(self):
        """Faces this stop should have seen but did not (pose error): add one
        heading from the actual position that sees most of them."""
        if self.corrections >= self.max_corrections or self.stop.inspect:
            return False
        pose = self._robot_pose()
        if pose is None:
            return False
        missed = np.zeros_like(self.covered)
        for v in self.stop.views:
            missed[v] = True
        missed &= ~self.covered
        if missed.sum() < self.sp.min_gain_cells:
            return False
        yaw, n = correction_heading(self.plan.model, pose[0], pose[1], missed, self.sp)
        if yaw is None or n < self.sp.min_gain_cells:
            return False
        self.corrections += 1
        self.stats['corrections'] += 1
        self.stop.headings.append(yaw)
        self.stop.views.append(np.flatnonzero(missed))
        self.get_logger().info(f'correction view {math.degrees(yaw):.0f} deg for {n} missed faces')
        return True

    def _plan_mopup(self, pose):
        """After the tour: new stops for the coverable faces still not seen."""
        if self.mopup_left <= 0:
            return False
        self.mopup_left -= 1
        missing = self.plan.coverable & ~self.covered
        if self._coverage() >= self.sp.coverage_target or missing.sum() < self.sp.min_gain_cells:
            return False
        stops = select_stops(self.plan, missing)
        stops, _ = order_stops(self.plan, pose[:2], stops, self.room_xy)
        if not stops:
            return False
        self.queue = stops
        self.stats['mopup_stops'] += len(stops)
        self.get_logger().info(f'mop-up: {int(missing.sum())} faces missing -> '
                               f'{len(stops)} more stops')
        self._publish_markers()
        return True

    def _start_inspection(self, pose):
        """Drive to a close, head-on view of a requested point. False if none."""
        while self.inspect_todo:
            xy = self.inspect_todo.pop(0)
            self.inspect_done.append(xy)
            view = inspect_view(self.plan, xy, pose[:2])
            if view is None:
                self.get_logger().warn(f'inspect ({xy[0]:.2f}, {xy[1]:.2f}): no wall / view '
                                       'found -> ignored')
                continue
            x, y, yaw, face = view
            stop = Stop(x, y, [yaw], [np.array([face])], inspect=True)
            if self._out_of_time(pose, stop, 1):
                self.get_logger().warn('inspect: no time left -> ignored')
                continue
            self.stop = stop
            self.view_i = 0
            self.corrections = 0
            self.reorder = bool(self.queue)  # continue the tour from the new place
            self.stats['inspections'] += 1
            self._publish_markers(current=0)
            self._set_state(State.NAVIGATING, 'NAVIGATING')
            self.get_logger().info(f'inspect -> ({x:.2f}, {y:.2f}) facing '
                                   f'{math.degrees(yaw):.0f} deg')
            self._navigate(x, y, yaw, self._on_stop_reached)
            return True
        return False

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

    def _check_frame(self, frame, what):
        if frame and frame != self.map_frame():
            self.get_logger().warn(f'{what} in frame {frame}, expected {self.map_frame()}; '
                                   'using it as is')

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
