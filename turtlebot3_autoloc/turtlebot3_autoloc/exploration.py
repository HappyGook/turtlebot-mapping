"""Where to drive next: free directions from the live scan, ranked by discovery value."""

import math

import numpy as np


class ExplorationMixin:
    """Mixed into AutoLocalize; needs MotionMixin for the actual driving."""

    def remember_stop(self):
        if self.odom is not None:
            self.visited.append(self.odom[:2])

    def discovery(self, heading, free):
        """Entropy-like value of driving towards heading (base frame): high where the robot
        has not stood yet (new views) and where the scan shows open space ahead."""
        dist = min(free, self.p('move_distance'))
        open_ = min(free, self.p('open_lookahead')) / self.p('open_lookahead')
        if self.odom is None or not self.visited:
            return 1.0 + self.p('open_weight') * open_
        x, y, yaw = self.odom
        ex, ey = x + dist * math.cos(yaw + heading), y + dist * math.sin(yaw + heading)
        v = np.array(self.visited)
        d2 = (v[:, 0] - ex) ** 2 + (v[:, 1] - ey) ** 2
        density = float(np.exp(-d2 / (2 * self.p('visit_sigma') ** 2)).sum())
        return 1.0 / (1.0 + density) + self.p('open_weight') * open_

    def pick_direction(self):
        """Free heading with the highest discovery value; on a tie the smaller turn."""
        if self.scan is None:
            return None
        pts = self.scan_points()
        cands = [(th, self.free_along(pts, th))
                 for th in np.radians(np.arange(-180, 180, 10))]
        cands = [(th, f) for th, f in cands if f >= self.p('min_move')]
        if not cands:
            return None
        return max(cands, key=lambda c: self.discovery(*c) - 0.01 * abs(c[0]))

    def move_step(self):
        """Turn towards free space and drive a short distance. False if not possible."""
        choice = self.pick_direction()
        if choice is None:
            self.get_logger().warn('No free direction to drive to, turning instead')
            return False
        heading, free = choice
        dist = min(self.p('move_distance'), free)
        self.get_logger().info(f'Driving {dist:.2f} m towards {math.degrees(heading):+.0f} deg '
                               f'(free {free:.2f} m, discovery {self.discovery(heading, free):.2f})')
        self.turn_by(heading)
        self.wait(0.3)   # fresh scan for the wall check
        driven = self.drive_straight(dist)
        return driven >= 0.02
