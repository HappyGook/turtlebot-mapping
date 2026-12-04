"""Low-level motion: velocity commands, turning, driving straight, free space from the scan."""

import math
import time

import numpy as np
from geometry_msgs.msg import Twist

from turtlebot3_autoloc.scan_match import angle_diff, rotate


class MotionMixin:
    """Mixed into AutoLocalize; uses its parameters, publisher and state."""

    def drive(self, angular, linear=0.0):
        twist = Twist()
        twist.linear.x = linear
        twist.angular.z = angular
        self.cmd_pub.publish(twist)

    def stop(self):
        for _ in range(5):   # make sure the stop command arrives
            self.drive(0.0)
            self.wait(0.05)

    def scan_points(self):
        """Valid scan points in the base frame, (N, 2)."""
        s = self.scan
        r = np.array(s.ranges, dtype=float)
        ang = s.angle_min + np.arange(len(r)) * s.angle_increment
        ok = np.isfinite(r) & (r > s.range_min) & (r < s.range_max)
        r, ang = r[ok], ang[ok]
        v = np.stack([r * np.cos(ang), r * np.sin(ang), np.zeros_like(r)], axis=1)
        if self.laser is not None:
            v = rotate(self.laser[2], v)
            v[:, 0] += self.laser[0]
            v[:, 1] += self.laser[1]
        return v[:, :2]

    def free_along(self, pts, heading):
        """How far the robot can drive straight towards heading (base frame, rad)."""
        c, s = math.cos(heading), math.sin(heading)
        x = pts[:, 0] * c + pts[:, 1] * s
        y = -pts[:, 0] * s + pts[:, 1] * c
        radius = self.p('robot_radius')
        blocked = (np.abs(y) < radius + self.p('side_margin')) & (x > 0)
        reach = x[blocked].min() if blocked.any() else self.scan.range_max
        return reach - radius - self.p('front_margin')

    def turn_by(self, angle):
        if self.odom is None:   # no odometry: time-based
            speed = math.copysign(self.p('angular_speed'), angle)
            end = time.time() + abs(angle) / self.p('angular_speed')
            while time.time() < end:
                self.drive(speed)
                self.wait(0.05)
            self.stop()
            return
        top = self.p('angular_speed')
        low = min(0.15, top)
        target = self.odom[2] + angle
        deadline = time.time() + abs(angle) / top * 2.0 + 3.0
        while time.time() < deadline:
            err = angle_diff(target, self.odom[2])
            if abs(err) < 0.03:
                break
            w = max(min(1.5 * err, top), -top)
            if abs(w) < low:
                w = math.copysign(low, err)
            self.drive(w)
            self.wait(0.05)
        self.stop()

    def turn_step(self):
        self.turn_by(self.p('step_angle'))

    def drive_straight(self, dist):
        """Drive forward up to dist (odometry), stop early if the scan shows a wall ahead."""
        if self.odom is None:
            self.get_logger().warn('No odometry, not driving')
            return 0.0
        x0, y0, _ = self.odom
        speed = self.p('linear_speed')
        deadline = time.time() + dist / speed * 2.0 + 3.0
        driven = 0.0
        while time.time() < deadline:
            driven = math.hypot(self.odom[0] - x0, self.odom[1] - y0)
            if driven >= dist:
                break
            if self.free_along(self.scan_points(), 0.0) <= 0.0:
                self.get_logger().warn(f'Wall ahead, stopping after {driven:.2f} m')
                break
            self.drive(0.0, speed)
            self.wait(0.05)
        self.stop()
        return math.hypot(self.odom[0] - x0, self.odom[1] - y0)
