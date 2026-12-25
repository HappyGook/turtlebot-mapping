"""Search navigator (Aufgabe 5): drive so that the camera sees every wall, then
stop in the middle of the 'green' room.

Runs on the remote PC next to Nav2 (map_server + AMCL, robot already localized).
It only moves the robot; camera, recognition and the LLM run in other nodes.

Inputs : /map (OccupancyGrid, latched)          TF map -> robot_frame
         /global_costmap/costmap (OccupancyGrid) keeps stops out of Nav2's inscribed zone
         /search/goal_room (PolygonStamped)     box of the green room, map frame,
                                                sent by the recognition side
         /search/goal_point (PointStamped, latched) middle of the green room, map frame
                                                (green_room_locator); wins over goal_room
         /search/inspect (PointStamped)         "something is there, look closer":
                                                approximate point on a wall, map frame
         /search/pause (std_msgs/Bool)          true: stop driving (current goal is
                                                cancelled), false: continue the plan
         /search/start (std_msgs/Empty)         only if autostart:=false
Outputs: Nav2 actions /navigate_to_pose, /spin and /backup, AMCL /request_nomotion_update
         /search/state (String)                 NAVIGATING | TURNING | DWELLING | LINGER |
                                                INSPECTING | PAUSED | RECOVERING | GOTO_ROOM |
                                                WAIT_ROOM | DONE
                                                (DWELLING/INSPECTING: robot stands still
                                                facing a wall; LINGER: last chance to send
                                                /search/inspect before it leaves the stop)
         /search/viewpoints (MarkerArray)       tour, views, FOV, room centre
         /search/coverage (OccupancyGrid)       wall cells: 100 not seen yet, 0 seen

State machine:
  WAIT_INPUT -> NEXT_STOP -> NAVIGATING -> (TURN -> TURNING -> DWELL)* -> LINGER -> NEXT_STOP
             ... -> [mop-up stops] -> FINISH -> GOTO_ROOM -> DONE
                                      (or WAIT_ROOM -> ... if no room yet)
  any driving state -> PAUSED (foreign Nav2 goal / /search/pause) -> NEXT_STOP
  /search/inspect requests are served at NEXT_STOP before the next tour stop.
  stop / room not reached -> RECOVER (back up, full turn, AMCL update) -> NEXT_STOP / FINISH

The plan (planner.py) is made once from the map: a stand-off view in front of
every stretch of wall, shortest tour. While driving, coverage is booked from
the *actual* pose (a face counts if seen at the start AND the end of a dwell).
Faces a stop should have seen but did not (Nav2 failed, pose error) are
re-planned at once from other spots (``retries_per_face``); what is still
missing when the queue is empty gets mop-up rounds until ``coverage_target``.
Both skip small holes (<= ``hole_max_m`` between seen wall): the detector
pauses the robot itself if a sheet there is partly in view.
Coverage is saved to ``progress_file``, so a restarted node continues.

Arrival is checked by this node too: within ``arrive_tolerance`` of the goal for
``arrive_settle_s`` -> the Nav2 goal is cancelled and the stop counts as reached
(Nav2's goal checker never succeeds when robot and PC clocks differ, and its
fine-positioning near walls tends to stall until ``goal_timeout_s``).
No progress (< ``stall_move`` m in ``stall_s``) also cancels the goal early. After a
stop or the room was not reached, the robot backs up, turns once on the spot and
forces an AMCL update before it goes on: a stuck robot is usually mislocalized
(drift next to a wall), and the full turn lets AMCL see every wall again.
"""
import math
import os
import time
import zlib
from enum import Enum, auto

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PolygonStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Empty, String
from tf2_ros import Buffer, TransformException, TransformListener

from .map_source import MapSourcePublisher
from .nav2_interface import Nav2Mixin
from .planner import (SearchParams, Stop, big_holes, build_plan, inspect_view, order_stops,
                      plan_stops, room_center, travel_cell, via_points)
from .wallscan import wall_runs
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
    PAUSED = auto()
    RECOVER = auto()
    FINISH = auto()
    GOTO_ROOM = auto()
    WAIT_ROOM = auto()
    DONE = auto()


# states in which the robot follows the plan and may be paused
DRIVING = (State.NEXT_STOP, State.NAVIGATING, State.TURN, State.DWELL, State.LINGER,
           State.RECOVER, State.FINISH, State.GOTO_ROOM)


CLOCK_SKEW_WARN_S = 2.0     # latest TF this much off the node's clock -> warn


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class SearchNavigator(Nav2Mixin, RvizMixin, Node):
    def __init__(self):
        super().__init__('search_navigator')
        d = SearchParams()
        # ---- camera / visibility model / planning (see planner.SearchParams)
        for name in ('fov_deg', 'standoff', 'd_min', 'view_range', 'max_incidence_deg',
                     'stand_clearance', 'robot_radius', 'occ_min', 'gap_close_m', 'outline',
                     'outline_join_m', 'outline_min_frac', 'outline_targets', 'unknown_is_wall',
                     'coverage_target',
                     'min_gain_cells', 'pos_margin', 'yaw_margin_deg', 'max_cost', 'merge_radius',
                     'selection', 'view_cost_s', 'stop_cost_s',
                     'dwell_s', 'speed', 'turn_speed', 'stop_overhead_s'):
            self.declare_parameter(name, getattr(d, name))
        self.declare_parameter('side_angles_deg', list(d.side_angles_deg))
        self.declare_parameter('bounds', [0.0, 0.0, 0.0, 0.0])   # all 0 = none
        # ---- execution
        self.declare_parameter('robot_frame', 'base_footprint')
        self.declare_parameter('autostart', True)
        self.declare_parameter('map_file', '')   # '' = ask map_server (for /map_source)
        self.declare_parameter('use_costmap', True)
        self.declare_parameter('costmap_wait_s', 5.0)        # plan without it after this
        self.declare_parameter('time_budget_s', 1200.0)
        self.declare_parameter('safety_margin_s', 90.0)      # kept free for the final drive
        self.declare_parameter('room_reserve_s', 60.0)       # assumed drive to an unknown room
        self.declare_parameter('room_wait_s', 120.0)         # wait for the room box after coverage
        self.declare_parameter('yaw_tolerance_deg', 6.0)     # larger heading error -> Spin
        self.declare_parameter('goal_timeout_s', 45.0)
        self.declare_parameter('room_retries', 2)
        self.declare_parameter('near_enough', 0.15)          # Nav2 failed this close: views anyway
        # own arrival check: this close to the goal for arrive_settle_s -> goal cancelled, stop
        # counts as reached (Nav2's goal checker never fires if robot and PC clocks differ)
        self.declare_parameter('arrive_tolerance', 0.10)
        self.declare_parameter('arrive_settle_s', 1.0)
        # goal not in straight view (behind a wall): drive via waypoints along the own travel
        # path; Nav2's DWB stands still in front of the wall otherwise (bags search_1218_*)
        self.declare_parameter('use_waypoints', True)
        self.declare_parameter('waypoint_tolerance', 0.20)   # m: waypoint passed -> next goal
        self.declare_parameter('waypoint_max_leg', 1.5)      # m: longest leg between waypoints
        # no progress: moved less than stall_move in stall_s -> goal cancelled (<= 0: off)
        self.declare_parameter('stall_s', 20.0)
        self.declare_parameter('stall_move', 0.05)
        # recovery after a stop / the room was not reached (all 0: straight to the next goal)
        self.declare_parameter('recover_backup_m', 0.15)
        self.declare_parameter('recover_spin_deg', 360.0)
        self.declare_parameter('recover_settle_s', 2.0)
        self.declare_parameter('retries_per_face', 2)        # re-plans for a missed face
        # missed wall runs up to this long between seen wall are left as they are: no retry,
        # no mop-up, queued views for them are skipped (<= 0: every face counts)
        self.declare_parameter('hole_max_m', 0.05)
        self.declare_parameter('mopup_rounds', 3)            # re-plan rounds after the tour
        self.declare_parameter('linger_s', 1.0)              # wait after a stop for /search/inspect
        self.declare_parameter('inspect_dwell_s', 5.0)
        self.declare_parameter('inspect_radius', 0.3)        # requests closer than this: same spot
        self.declare_parameter('inspect_standoff', 0.25)     # preferred close-look distance
        self.declare_parameter('resume_quiet_s', 2.0)        # foreign Nav2 goal ended -> resume after
        self.declare_parameter('progress_file', '~/.ros/search_progress.npz')   # '' = off
        self.declare_parameter('progress_max_age_s', 1800.0)  # older progress is ignored
        # Nav2 goal checker (TB3 default 0.25 m is too coarse for viewpoints); <= 0 keeps Nav2's
        self.declare_parameter('controller_server', '/controller_server')
        self.declare_parameter('goal_checker', 'general_goal_checker')
        self.declare_parameter('goal_xy_tolerance', 0.10)
        self.declare_parameter('goal_yaw_tolerance', 0.10)

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        bounds = list(g('bounds'))
        skip = ('bounds', 'exact_max', 'side_angles_deg')
        self.sp = SearchParams(**{n: g(n) for n in SearchParams.__dataclass_fields__
                                  if n not in skip},
                               side_angles_deg=tuple(g('side_angles_deg')),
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
        self.near_enough = g('near_enough')
        self.arrive_tol = g('arrive_tolerance')
        self.arrive_settle = g('arrive_settle_s')
        self.use_waypoints = g('use_waypoints')
        self.wp_tol = g('waypoint_tolerance')
        self.wp_max_leg = g('waypoint_max_leg')
        self.stall_s = g('stall_s')
        self.stall_move = g('stall_move')
        self.recover_backup = g('recover_backup_m')
        self.recover_spin = math.radians(g('recover_spin_deg'))
        self.recover_settle = g('recover_settle_s')
        self.max_tries = g('retries_per_face')
        self.hole_max = g('hole_max_m')
        self.mopup_left = g('mopup_rounds')
        self.linger = g('linger_s')
        self.inspect_dwell = g('inspect_dwell_s')
        self.inspect_radius = g('inspect_radius')
        self.inspect_standoff = g('inspect_standoff')
        self.resume_quiet = g('resume_quiet_s')
        path = g('progress_file')
        self.progress_file = os.path.expanduser(path) if path else ''
        self.progress_max_age = g('progress_max_age_s')

        # ---- ROS interfaces
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self._on_map, latched)
        self.create_subscription(OccupancyGrid, '/global_costmap/costmap', self._on_costmap,
                                 latched)
        self.create_subscription(PolygonStamped, '/search/goal_room', self._on_room, 10)
        self.create_subscription(PointStamped, '/search/goal_point', self._on_room_point, latched)
        self.create_subscription(PointStamped, '/search/inspect', self._on_inspect, 10)
        self.create_subscription(Bool, '/search/pause', self._on_pause, 10)
        self.create_subscription(Empty, '/search/start', self._on_start, 10)
        self.state_pub = self.create_publisher(String, '/search/state', latched)
        self._init_nav2(g('controller_server'), g('goal_timeout_s'))
        self._init_rviz(latched)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        # once, latched: which map is loaded -> Lab-Vision names its landmark file after it
        self.map_source = MapSourcePublisher(self, g('map_file'))

        # ---- run state
        self.state = State.WAIT_INPUT
        self.map_msg = None
        self.map_key = None          # checksum of the map, for the progress file
        self.costmap = None          # (data, res, ox, oy) of the Nav2 global costmap
        self.ready_since = None      # map + pose + Nav2 there (for costmap_wait_s)
        self.plan = None
        self.queue = []              # stops still to drive to, in order
        self.stop = None             # current stop (only the views still useful)
        self.view_i = 0
        self.covered = None          # bool per wall face, from the actual poses
        self.tries = None            # per wall face: how often it was planned and missed
        self.failed_xy = []          # stop positions Nav2 could not reach
        self.dwell_pose = None       # pose at the start of the running dwell
        self.inspect_todo = []       # requested points (x, y) not yet inspected
        self.inspect_done = []       # points already inspected
        self.room_box = None
        self.room_point = None       # room goal given directly (wins over room_box)
        self.room_xy = None
        self.room_field = None       # path length to the room centre for every cell
        self.reorder = False
        self.pause_requested = False
        self.paused_from = None      # state to continue with after PAUSED
        self.t0 = None
        self.timer_until = None      # end of the running dwell / linger
        self.arrive_xy = None        # goal of the running NavigateToPose (own arrival check)
        self.arrive_since = None     # robot within arrive_tolerance of it since
        self.goto_goal = None        # (x, y, yaw, done_cb) of the running _goto
        self.waypoints = []          # waypoints still to pass on the way there
        self.cur_tol = 0.0           # arrival tolerance / settle time of the current Nav2 goal
        self.cur_settle = 0.0
        self.arrived = False         # goal cancelled by the arrival check
        self.stalled = False         # goal cancelled by the stall check
        self.prog_xy = None          # last position with progress, and its time
        self.prog_t = None
        self.recover_steps = []      # what is left of the running recovery
        self.after_recover = None    # state to continue with after RECOVER
        self.recoveries = 0
        self.room_deadline = None
        self.room_tries = 0
        self.stats = dict(stops=0, views=0, skipped_views=0, failed_stops=0, retries=0,
                          mopup_stops=0, inspections=0, pauses=0)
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

    def _on_pause(self, msg):
        if msg.data == self.pause_requested:
            return
        self.pause_requested = msg.data
        self.get_logger().info('pause requested' if msg.data else 'resume requested')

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
        if self.room_point is not None:
            self.get_logger().info('green room point already given: box ignored')
        elif self.plan is not None:
            self._set_room()

    def _on_room_point(self, msg):
        self._check_frame(msg.header.frame_id, 'room point')
        xy = (msg.point.x, msg.point.y)
        if xy == self.room_point:
            return
        self.room_point = xy
        self.get_logger().info(f'green room point: ({xy[0]:.2f}, {xy[1]:.2f})')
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
        if self.room_point is not None:
            xy = self.room_point
            cell = travel_cell(self.plan, xy)
            if cell is None:
                self.get_logger().error('room point not near any drivable cell -> ignored')
                return
            if cell != self.plan.model.to_cell(*xy):
                xy = self.plan.model.to_world(*cell)   # nearest drivable cell
        else:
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
        if self.state in DRIVING and self._should_pause():
            self._pause()
            return
        self._watch_goal()
        handler = {
            State.WAIT_INPUT: self._wait_input,
            State.NEXT_STOP: self._next_stop,
            State.TURN: self._turn,
            State.DWELL: self._dwell,
            State.LINGER: self._linger,
            State.PAUSED: self._paused,
            State.RECOVER: self._recovering,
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
        origin = (info.origin.position.x, info.origin.position.y)
        try:
            self.plan = build_plan(data, info.resolution, origin, pose[:2], self.sp,
                                   costmap=self.costmap if self.use_costmap else None)
        except ValueError as e:
            self.get_logger().error(f'planning failed: {e}', throttle_duration_sec=5.0)
            self.plan = None
            return
        self.get_logger().info('plan: ' + self.plan.summary())
        if self.plan.unreachable:
            self.get_logger().warn(f'{len(self.plan.unreachable)} stops unreachable')
        n = self.plan.model.n_targets
        self.covered = np.zeros(n, dtype=bool)
        self.tries = np.zeros(n, dtype=int)
        self.map_key = f'{zlib.crc32(data.tobytes()):08x}-{info.resolution:.3f}-' \
                       f'{origin[0]:.2f}-{origin[1]:.2f}'
        self.queue = list(self.plan.stops)
        if self._load_progress():
            self.queue = plan_stops(self.plan, self.plan.coverable & ~self.covered)
            self.reorder = True
        if self.room_box is not None or self.room_point is not None:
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
            keep = [(y, v) for y, v in zip(s.headings, s.views) if s.inspect or self._useful(v)]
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
        self.stop = Stop(s.x, s.y, [k[0] for k in keep], [k[1] for k in keep], s.inspect)
        self.view_i = 0
        self.stats['stops'] += 1
        self._publish_markers(current=0)
        self._set_state(State.NAVIGATING, 'NAVIGATING')
        self.get_logger().info(f'stop -> ({s.x:.2f}, {s.y:.2f}), {len(keep)} view(s), '
                               f'{len(self.queue)} stops left, '
                               f'coverage {100.0 * self._coverage():.0f}%')
        self._goto(s.x, s.y, self.stop.headings[0], self._on_stop_reached)

    def _on_stop_reached(self, ok):
        arrived = self._end_goto()
        if self.state != State.NAVIGATING:
            return                          # paused meanwhile: stop already re-queued
        pose = self._robot_pose()
        off = math.hypot(pose[0] - self.stop.x, pose[1] - self.stop.y) if pose else math.inf
        if arrived:
            self.state = State.TURN         # own arrival check: heading is fixed by TURN
            return
        ok = self._trust_success(ok, off)
        if not ok and self._should_pause():
            self._pause()                   # preempted by another node / /search/pause
            return
        if ok:
            if off > 0.12:                  # Nav2 xy tolerance 0.10 + noise
                self.get_logger().warn(f'Nav2 succeeded {off:.2f} m from the stop '
                                       '(goal in costmap?), views from the actual pose')
            self.state = State.TURN
        elif off <= self.near_enough:
            self.get_logger().warn(f'stop not reached, but only {off:.2f} m off -> views from here')
            self.state = State.TURN
        else:
            # nothing booked: the faces of this stop are re-planned from other spots
            self.get_logger().warn(f'stop not reached ({off:.2f} m off) -> re-planning its walls')
            self.stats['failed_stops'] += 1
            self.failed_xy.append((self.stop.x, self.stop.y))
            if not self.stop.inspect:
                self._retry(self.stop.views)
            self._recover(State.NEXT_STOP)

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
        if self.state not in (State.TURN, State.TURNING):
            return                          # paused while turning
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
        if self.view_i < len(self.stop.headings):
            self.state = State.TURN
            return
        if not self.stop.inspect:
            self._retry(self.stop.views)    # faces this stop missed (pose error, occlusion)
        self.timer_until = self.get_clock().now() + Duration(seconds=self.linger)
        self._set_state(State.LINGER, 'LINGER')

    def _linger(self):
        if self.inspect_todo or self.get_clock().now() >= self.timer_until:
            self.state = State.NEXT_STOP

    # ================= pause / resume ===================================
    def _should_pause(self):
        return self.pause_requested or self.foreign_nav_active()

    def _pause(self):
        """Hand the robot over: re-queue what is left of the current stop and wait."""
        if self.state in (State.NAVIGATING, State.TURN, State.TURNING, State.DWELL) \
                and self.stop is not None:
            rest = Stop(self.stop.x, self.stop.y, self.stop.headings[self.view_i:],
                        self.stop.views[self.view_i:], self.stop.inspect)
            if rest.headings:
                self.queue.insert(0, rest)
        self.paused_from = State.FINISH if self.state in (State.FINISH, State.GOTO_ROOM) \
            or (self.state == State.RECOVER and self.after_recover == State.FINISH) \
            else State.NEXT_STOP
        if self.nav_busy() and self.pause_requested:
            self.cancel_action()            # a foreign goal has preempted ours already
        self.stop = None
        self.stats['pauses'] += 1
        self._set_state(State.PAUSED, 'PAUSED')
        why = '/search/pause' if self.pause_requested else 'another node is driving (Nav2 goal)'
        self.get_logger().info(f'paused: {why}; {len(self.queue)} stops kept')

    def _paused(self):
        if self.pause_requested or self.foreign_nav_active(self.resume_quiet) or self.nav_busy():
            return
        self.reorder = True                 # continue from wherever the robot is now
        self.get_logger().info(f'resuming: {len(self.queue)} stops left, '
                               f'coverage {100.0 * self._coverage():.0f}%')
        self.state = self.paused_from or State.NEXT_STOP

    # ================= end of the run ===================================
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
        self._goto(x, y, yaw, self._on_room_reached)

    def _on_room_reached(self, ok):
        arrived = self._end_goto()
        if self.state != State.GOTO_ROOM:
            return
        pose = self._robot_pose()
        off = math.hypot(pose[0] - self.room_xy[0], pose[1] - self.room_xy[1]) \
            if pose else math.inf
        if arrived or self._trust_success(ok, off):
            self._done(f'stopped in the green room, {off:.2f} m from its centre')
        elif self._should_pause():
            self._pause()
        elif self.room_tries < self.room_retries:
            self.room_tries += 1
            self.get_logger().warn(f'room not reached ({off:.2f} m off), retry {self.room_tries}')
            self._recover(State.FINISH)
        else:
            self._done(f'room NOT reached, {off:.2f} m from its centre')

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
        missing = self.plan.coverable & ~self.covered
        runs = sorted((len(r) for r in wall_runs(self.plan.nbrs, missing)), reverse=True)
        self.get_logger().info(
            f'DONE ({why}) after {elapsed / 60:.1f} min: coverage {100 * self._coverage():.0f}% '
            f'of coverable walls ({int(missing.sum())} faces missing in {len(runs)} holes, '
            f'largest {runs[0] if runs else 0} faces), {s["stops"]} stops '
            f'({s["mopup_stops"]} mop-up, {s["retries"]} retry, {s["inspections"]} inspections), '
            f'{s["views"]} views, {s["skipped_views"]} views skipped, '
            f'{s["failed_stops"]} stops failed, {self.recoveries} recoveries, '
            f'{s["pauses"]} pauses')
        if self.progress_file and os.path.exists(self.progress_file):
            os.remove(self.progress_file)   # the next run starts fresh

    # ================= own arrival check ================================
    def _goto(self, x, y, yaw, done_cb):
        """NavigateToPose with this node's own arrival check (see _check_arrival).
        A goal not in straight view (behind a wall) is approached via waypoints
        along the own travel path (planner.via_points): Nav2's local controller
        turns towards a goal close behind a wall and stands still."""
        self.goto_goal = (x, y, yaw, done_cb)
        self.waypoints = []
        pose = self._robot_pose()
        if self.use_waypoints and self.plan is not None and pose is not None:
            self.waypoints = via_points(self.plan, pose[:2], (x, y), self.wp_max_leg)
            if self.waypoints:
                self.get_logger().info(
                    'goal behind a wall -> via ' + ', '.join(f'({a:.2f}, {b:.2f})'
                                                            for a, b in self.waypoints))
        self._goto_leg()

    def _goto_leg(self):
        """Send the next waypoint, or the goal itself once none is left."""
        x, y, yaw, done_cb = self.goto_goal
        if self.waypoints:
            wx, wy = self.waypoints[0]
            nx, ny = self.waypoints[1] if len(self.waypoints) > 1 else (x, y)
            x, y, yaw, done_cb = wx, wy, math.atan2(ny - wy, nx - wx), self._on_waypoint
            self.cur_tol, self.cur_settle = self.wp_tol, 0.0
        else:
            self.cur_tol, self.cur_settle = self.arrive_tol, self.arrive_settle
        self.arrive_xy = (x, y)
        self.arrive_since = None
        self.arrived = False
        self.stalled = False
        self.prog_xy, self.prog_t = None, None
        self._navigate(x, y, yaw, done_cb)

    def _on_waypoint(self, ok):
        arrived = self._end_goto()
        if self.state not in (State.NAVIGATING, State.GOTO_ROOM) or not self.waypoints:
            self.waypoints = []             # paused meanwhile: the stop is re-queued
            return
        pose = self._robot_pose()
        wx, wy = self.waypoints[0]
        off = math.hypot(pose[0] - wx, pose[1] - wy) if pose else math.inf
        if arrived or (ok and off <= 1.5 * self.wp_tol):
            self.waypoints.pop(0)
        elif self._should_pause():
            self.waypoints = []
            self.goto_goal[3](False)        # the goal's callback pauses
            return
        else:
            self.get_logger().warn(f'waypoint ({wx:.2f}, {wy:.2f}) not reached ({off:.2f} m '
                                   'off) -> straight to the goal')
            self.waypoints = []
        self._goto_leg()

    def _end_goto(self):
        """Called first in the result callbacks: True if the goal was cancelled
        because the robot had arrived (the cancel is reported as a failure)."""
        arrived = self.arrived
        self.arrive_xy, self.arrive_since, self.arrived = None, None, False
        self.stalled = False
        return arrived

    def _watch_goal(self):
        """Arrival and stall check for the running NavigateToPose (call periodically)."""
        if self.arrive_xy is None or self.arrived or self.stalled or self.goal_handle is None \
                or self.state not in (State.NAVIGATING, State.GOTO_ROOM):
            return
        if self._check_stall():
            return
        self._check_arrival()

    def _trust_success(self, ok, off):
        """Nav2's 'succeeded' only counts if the robot really is near the goal.
        With robot and PC clocks out of sync, Nav2 cannot transform the goal into
        the odom frame and checks the robot against (0, 0, 0 deg) in odom, i.e. the
        robot's start pose: passing there ends ANY goal with success (bag
        search_1214_0939: 'Reached the goal!' 1.5 m from the green room centre)."""
        if ok and off > self.near_enough:
            self.get_logger().warn(f'Nav2 reports success but the robot is {off:.2f} m from '
                                   'the goal (clock skew?) -> treated as not reached')
            return False
        return ok

    def _check_stall(self):
        """Moved less than ``stall_move`` in ``stall_s`` (turning does not count):
        cancel the goal; the result callback then treats it as not reached."""
        if self.stall_s <= 0.0:
            return False
        pose = self._robot_pose()
        if pose is None:
            return False
        now = self.get_clock().now()
        if self.prog_xy is None or \
                math.hypot(pose[0] - self.prog_xy[0], pose[1] - self.prog_xy[1]) > self.stall_move:
            self.prog_xy, self.prog_t = pose[:2], now
            return False
        if (now - self.prog_t).nanoseconds * 1e-9 < self.stall_s:
            return False
        off = math.hypot(pose[0] - self.arrive_xy[0], pose[1] - self.arrive_xy[1])
        if off <= self.cur_tol:
            return False                    # standing at the goal: arrival check's job
        self.stalled = True
        self.get_logger().warn(f'no progress for {self.stall_s:.0f} s ({off:.2f} m from the '
                               'goal) -> Nav2 goal cancelled')
        self.cancel_action()
        return True

    def _check_arrival(self):
        """Robot within ``arrive_tolerance`` of the goal for ``arrive_settle_s``:
        cancel the Nav2 goal and treat the stop as reached. Nav2 alone often does
        not finish such goals: its goal checker never succeeds when the robot's
        clock differs from this PC's (TF can't transform the goal), and the DWB
        fine-positioning near a wall ends in 'Failed to make progress' + recoveries
        until goal_timeout_s. The heading is corrected afterwards by a Spin (TURN)."""
        pose = self._robot_pose()
        if pose is None:
            return
        off = math.hypot(pose[0] - self.arrive_xy[0], pose[1] - self.arrive_xy[1])
        if off > self.cur_tol:
            self.arrive_since = None
            return
        now = self.get_clock().now()
        if self.arrive_since is None:
            self.arrive_since = now
        if (now - self.arrive_since).nanoseconds * 1e-9 < self.cur_settle:
            return
        self.arrived = True
        if not self.waypoints:
            self.get_logger().info(f'arrived ({off:.2f} m off) -> Nav2 goal cancelled, '
                                   'continuing')
        self.cancel_action()

    # ================= recovery =========================================
    def _recover(self, then):
        """Back up, turn once on the spot, force an AMCL update, then go on with
        ``then``. A robot that cannot reach its goal is mostly mislocalized or
        stuck at a wall; driving the same goal again does not help."""
        self.recover_steps = ['backup', 'spin', 'settle']
        self.after_recover = then
        self.timer_until = None
        self.recoveries += 1
        self._set_state(State.RECOVER, 'RECOVERING')
        self.get_logger().info('recovery: back up, full turn, AMCL update')
        self._recover_step()

    def _recover_step(self):
        while self.recover_steps:
            step = self.recover_steps.pop(0)
            if step == 'backup' and self.recover_backup > 0.0:
                if self._backup(self.recover_backup, 0.05, self._on_recover_step):
                    return
            elif step == 'spin' and self.recover_spin > 0.0:
                if self._spin(self.recover_spin, self._on_recover_step):
                    return
            elif step == 'settle' and self.recover_settle > 0.0:
                self._amcl_update()
                self.timer_until = self.get_clock().now() + Duration(seconds=self.recover_settle)
                return
        self.timer_until = None
        self.reorder = True                 # the robot may be elsewhere now
        self.state = self.after_recover or State.NEXT_STOP

    def _on_recover_step(self, ok):
        if self.state != State.RECOVER:
            return                          # paused meanwhile
        if not ok:
            self.get_logger().warn('recovery step failed (blocked?) -> next step')
        self._recover_step()

    def _recovering(self):
        if self.timer_until is not None and self.get_clock().now() >= self.timer_until:
            self._amcl_update()             # a second forced update after settling
            self.timer_until = None
            self._recover_step()

    # ================= closed loop: booking, retries, mop-up, inspection
    def _book_view(self):
        """A face counts as seen if it was in view at the start AND the end of the
        dwell (the robot drifts a few degrees after a Spin)."""
        pose = self._robot_pose()
        if pose is None:
            return
        p = self.sp
        seen = np.zeros_like(self.covered)
        seen[self.plan.model.visible(*pose, p.fov_deg, p.d_min, p.view_range,
                                     p.max_incidence_deg)] = True
        if self.dwell_pose is not None:
            start = np.zeros_like(self.covered)
            start[self.plan.model.visible(*self.dwell_pose, p.fov_deg, p.d_min, p.view_range,
                                          p.max_incidence_deg)] = True
            seen &= start
        self.covered |= seen
        self._publish_coverage()
        self._save_progress()

    def _retry(self, views):
        """Re-plan the faces of ``views`` that are still not seen, from other
        spots if Nav2 failed somewhere; each face at most ``retries_per_face``."""
        missed = np.zeros_like(self.covered)
        for v in views:
            missed[v] = True
        # faces a queued stop will still look at are not missed yet
        open_ = self.plan.coverable & ~self.covered & ~self._pending()
        missed &= open_
        if not missed.any():
            return
        # small holes between seen wall stay (detector pauses us if a sheet is half in view)
        missed = big_holes(self.plan, open_, self.hole_max, touching=missed)
        if not missed.any():
            return
        self.tries[missed] += 1
        missed &= self.tries <= self.max_tries
        if not missed.any():
            return
        stops = plan_stops(self.plan, missed, avoid=self.failed_xy)
        if not stops:
            return
        self.queue = stops + self.queue
        self.reorder = True
        self.stats['retries'] += len(stops)
        self.get_logger().info(f'{int(missed.sum())} faces missed -> {len(stops)} retry stop(s)')

    def _plan_mopup(self, pose):
        """After the tour: new stops for the coverable faces still not seen."""
        if self.mopup_left <= 0:
            return False
        missing = big_holes(self.plan, self.plan.coverable & ~self.covered, self.hole_max)
        # faces already planned and missed this often are given up (bag search_1218_1234:
        # the same mop-up stop three times for the same 7 faces)
        missing &= self.tries <= self.max_tries
        if self._coverage() >= self.sp.coverage_target or not missing.any():
            return False
        self.mopup_left -= 1
        stops = plan_stops(self.plan, missing, avoid=self.failed_xy)
        stops, _ = order_stops(self.plan, pose[:2], stops, self.room_xy)
        if not stops:
            return False
        self.queue = stops
        self.stats['mopup_stops'] += len(stops)
        self.get_logger().info(f'mop-up: {int(missing.sum())} faces missing -> '
                               f'{len(stops)} more stops ({self.mopup_left} rounds left)')
        self._publish_markers()
        return True

    def _start_inspection(self, pose):
        """Drive to a close, head-on view of a requested point. False if none."""
        while self.inspect_todo:
            xy = self.inspect_todo.pop(0)
            self.inspect_done.append(xy)
            view = inspect_view(self.plan, xy, pose[:2], d_best=self.inspect_standoff)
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
            self.reorder = bool(self.queue)  # continue the tour from the new place
            self.stats['inspections'] += 1
            self._publish_markers(current=0)
            self._set_state(State.NAVIGATING, 'NAVIGATING')
            self.get_logger().info(f'inspect -> ({x:.2f}, {y:.2f}) facing '
                                   f'{math.degrees(yaw):.0f} deg')
            self._goto(x, y, yaw, self._on_stop_reached)
            return True
        return False

    # ================= progress file ====================================
    def _save_progress(self):
        if not self.progress_file:
            return
        m = self.plan.model
        rc = np.column_stack([m.target_rc, m.target_side])[self.covered]
        try:
            os.makedirs(os.path.dirname(self.progress_file) or '.', exist_ok=True)
            tmp = self.progress_file + '.tmp.npz'
            np.savez(tmp, key=self.map_key, stamp=time.time(), seen=rc)
            os.replace(tmp, self.progress_file)
        except OSError as e:
            self.get_logger().warn(f'progress not saved: {e}', throttle_duration_sec=60.0)

    def _load_progress(self):
        """Faces seen by an earlier run on the same map (node restarted). True if any."""
        if not self.progress_file or not os.path.exists(self.progress_file):
            return False
        try:
            f = np.load(self.progress_file)
            key, stamp, seen = str(f['key']), float(f['stamp']), f['seen']
        except (OSError, ValueError, KeyError) as e:
            self.get_logger().warn(f'progress file unreadable ({e}) -> fresh start')
            return False
        age = time.time() - stamp
        if key != self.map_key or age > self.progress_max_age:
            self.get_logger().info('progress file is for another map or too old -> fresh start')
            return False
        m = self.plan.model
        for r, c, side in seen.reshape(-1, 3):
            i = m.face_index[r, c, side] if 0 <= r < m.h and 0 <= c < m.w else -1
            if i >= 0:
                self.covered[i] = True
        self.get_logger().info(f'resuming earlier run ({age / 60:.0f} min ago): '
                               f'coverage {100.0 * self._coverage():.0f}% already')
        return self.covered.any()

    # ================= helpers ==========================================
    def _useful(self, view):
        """A view is still worth taking if it adds enough unseen faces (a view
        planned for fewer faces than min_gain_cells only needs those)."""
        n = int((~self.covered[view]).sum())
        return n > 0 and n >= min(self.sp.min_gain_cells, len(view))

    def _pending(self):
        """Faces the queued stops are still planned to see."""
        out = np.zeros_like(self.covered)
        for s in self.queue:
            for v in s.views:
                out[v] = True
        return out

    def _coverage(self):
        c = self.plan.coverable
        return self.covered[c].sum() / max(1, c.sum())

    def _out_of_time(self, pose, nxt, n_views):
        """Would driving to ``nxt``, taking its views and then reaching the room
        still fit into the time budget?"""
        p = self.sp
        elapsed = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        to_stop = 1.3 * math.hypot(nxt.x - pose[0], nxt.y - pose[1]) / p.speed
        dwell = self.inspect_dwell if nxt.inspect else p.dwell_s
        views = n_views * (dwell + math.pi / 2 / p.turn_speed) + p.stop_overhead_s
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
        stamp = rclpy.time.Time.from_msg(t.header.stamp)
        if stamp.nanoseconds > 0:
            skew = (self.get_clock().now() - stamp).nanoseconds * 1e-9
            if abs(skew) > CLOCK_SKEW_WARN_S:
                self.get_logger().warn(
                    f'TF {self.map_frame()} -> {self.robot_frame} is {skew:.1f} s off this '
                    'clock: robot and PC clocks not synchronised (chrony/ntp)? Nav2 cannot '
                    'confirm goals then; arrival is detected by this node instead',
                    throttle_duration_sec=60.0)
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
