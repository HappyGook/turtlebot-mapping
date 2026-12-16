"""Talking to Nav2: NavigateToPose / Spin goals, goal timeout, goal checker tolerances.

One action runs at a time; its result is reported to a callback ``done_cb(ok)``.
NavigateToPose goals of OTHER nodes (e.g. the recognition side driving the
robot somewhere) are seen on the action status topic: ``foreign_nav_active()``.
"""
import math
import uuid

from action_msgs.msg import GoalStatus, GoalStatusArray
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import BackUp, NavigateToPose, Spin
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_srvs.srv import Empty
from unique_identifier_msgs.msg import UUID

ACTIVE = (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_CANCELING)


class Nav2Mixin:
    """Mixed into SearchNavigator; uses its logger, clock and ``map_frame()``."""

    def _init_nav2(self, controller_server, goal_timeout_s):
        self.nav_client = ActionClient(self, NavigateToPose, '/navigate_to_pose')
        self.spin_client = ActionClient(self, Spin, '/spin')
        self.backup_client = ActionClient(self, BackUp, '/backup')
        self.nomotion_client = self.create_client(Empty, '/request_nomotion_update')
        self.param_client = self.create_client(
            SetParameters, controller_server.rstrip('/') + '/set_parameters')
        self.goal_timeout = goal_timeout_s
        self.goal_handle = None
        self.goal_started = None
        self.pending = None          # callback(ok) of the running action
        self.own_goals = set()       # uuids (bytes) of the goals this node sent
        self.foreign_goals = set()   # active NavigateToPose goals of other nodes
        self.foreign_seen = None     # time a foreign goal was last active
        status_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(GoalStatusArray, '/navigate_to_pose/_action/status',
                                 self._on_nav_status, status_qos)

    def nav2_ready(self):
        return self.nav_client.server_is_ready()

    def _on_nav_status(self, msg):
        self.foreign_goals = {bytes(st.goal_info.goal_id.uuid) for st in msg.status_list
                              if st.status in ACTIVE
                              and bytes(st.goal_info.goal_id.uuid) not in self.own_goals}
        if self.foreign_goals:
            self.foreign_seen = self.get_clock().now()

    def foreign_nav_active(self, quiet_s=0.0):
        """Another node's NavigateToPose goal is running (or ended < quiet_s ago)."""
        if self.foreign_goals:
            return True
        return self.foreign_seen is not None and \
            (self.get_clock().now() - self.foreign_seen).nanoseconds * 1e-9 < quiet_s

    def nav_busy(self):
        return self.pending is not None

    def cancel_action(self):
        """Cancel the running action (its callback then reports failure)."""
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()

    # ---------------------------------------------------------- goals
    def _navigate(self, x, y, yaw, done_cb):
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = self.map_frame()
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)
        self._send(self.nav_client, goal, done_cb)

    def _spin(self, angle, done_cb):
        """Turn in place by ``angle`` rad (relative). Returns False if /spin is not
        available (nothing sent, ``done_cb`` not called)."""
        if not self.spin_client.server_is_ready():
            return False
        goal = Spin.Goal()
        goal.target_yaw = float(angle)
        goal.time_allowance = Duration(seconds=10.0 + abs(angle) / 0.3).to_msg()
        self._send(self.spin_client, goal, done_cb)
        return True

    def _backup(self, dist, speed, done_cb):
        """Drive ``dist`` m straight back (Nav2 checks for collisions). Returns False
        if /backup is not available (nothing sent, ``done_cb`` not called)."""
        if not self.backup_client.server_is_ready():
            return False
        goal = BackUp.Goal()
        goal.target.x = float(abs(dist))
        goal.speed = float(abs(speed))
        goal.time_allowance = Duration(seconds=10.0 + abs(dist) / max(abs(speed), 0.01)).to_msg()
        self._send(self.backup_client, goal, done_cb)
        return True

    def _amcl_update(self):
        """Ask AMCL for a filter update without motion (no-op if AMCL is not reachable)."""
        if self.nomotion_client.service_is_ready():
            self.nomotion_client.call_async(Empty.Request())
            return True
        return False

    def _send(self, client, goal, done_cb):
        self.pending = done_cb
        self.goal_handle = None
        self.goal_started = self.get_clock().now()
        gid = uuid.uuid4().bytes
        self.own_goals.add(gid)      # before sending: the status may arrive first
        client.send_goal_async(goal, goal_uuid=UUID(uuid=list(gid))) \
            .add_done_callback(self._on_goal_response)

    def _on_goal_response(self, fut):
        handle = fut.result()
        if not handle.accepted:
            self.get_logger().warn('goal rejected')
            self._action_done(False)
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(
            lambda f: self._action_done(f.result().status == GoalStatus.STATUS_SUCCEEDED))

    def _action_done(self, ok):
        cb, self.pending = self.pending, None
        self.goal_handle = None
        self.goal_started = None
        if cb is not None:
            cb(ok)

    def _check_goal_timeout(self):
        """Cancel the running action after ``goal_timeout`` s (call periodically).
        The result callback then reports it as failed."""
        if self.goal_handle is None or self.goal_started is None:
            return
        if (self.get_clock().now() - self.goal_started).nanoseconds * 1e-9 > self.goal_timeout:
            self.get_logger().warn('action timeout -> cancel')
            self.goal_handle.cancel_goal_async()
            self.goal_started = None          # cancel once

    # ---------------------------------------------------------- tolerances
    def _set_goal_tolerance(self, checker, xy_tolerance, yaw_tolerance):
        """Tighter goal checker so views are taken close to the planned pose
        (values <= 0 keep Nav2's)."""
        values = [(f'{checker}.xy_goal_tolerance', xy_tolerance),
                  (f'{checker}.yaw_goal_tolerance', yaw_tolerance)]
        values = [(n, v) for n, v in values if v > 0.0]
        if not values:
            return
        if not self.param_client.service_is_ready():
            self.get_logger().warn('controller_server parameters not reachable: '
                                   'keeping Nav2 goal tolerances')
            return
        req = SetParameters.Request()
        req.parameters = [Parameter(name=n, value=ParameterValue(
            type=ParameterType.PARAMETER_DOUBLE, double_value=float(v))) for n, v in values]

        def done(fut):
            res = fut.result()
            for (n, v), r in zip(values, res.results if res else []):
                if r.successful:
                    self.get_logger().info(f'Nav2 {n} = {v}')
                else:
                    self.get_logger().warn(f'could not set {n}: {r.reason}')
        self.param_client.call_async(req).add_done_callback(done)
