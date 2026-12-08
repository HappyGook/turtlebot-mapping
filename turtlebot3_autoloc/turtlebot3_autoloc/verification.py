"""Verification by driving: AMCL motion must agree with the odometry over a few moves."""

import math

from turtlebot3_autoloc.scan_match import angle_diff


class VerificationMixin:
    """Mixed into AutoLocalize; uses its parameters and state."""

    def reset_verification(self):
        self.anchor = None         # (amcl pose, odom pose) at the last consistent stop
        self.verified_moves = 0
        self.verified_dist = 0.0

    def advance_verification(self):
        """Compare AMCL's motion since the last converged stop with the odometry."""
        amcl, odom = self.pose_tuple(), self.odom
        if self.anchor is None:
            self.anchor = (amcl, odom)
            self.get_logger().info(
                f'Candidate at ({amcl[0]:.2f}, {amcl[1]:.2f}, {math.degrees(amcl[2]):.0f} deg), '
                'verifying by driving ...')
            return
        prev_amcl, prev_odom = self.anchor
        self.anchor = (amcl, odom)
        if odom is None or prev_odom is None:   # no odometry: trust AMCL's own motion
            dist = math.hypot(amcl[0] - prev_amcl[0], amcl[1] - prev_amcl[1])
            err = yaw_err = 0.0
        else:
            # odometry displacement rotated into the map frame
            rot = angle_diff(prev_amcl[2], prev_odom[2])
            dx, dy = odom[0] - prev_odom[0], odom[1] - prev_odom[1]
            ex = math.cos(rot) * dx - math.sin(rot) * dy
            ey = math.sin(rot) * dx + math.cos(rot) * dy
            err = math.hypot(amcl[0] - prev_amcl[0] - ex, amcl[1] - prev_amcl[1] - ey)
            yaw_err = abs(angle_diff(angle_diff(amcl[2], prev_amcl[2]),
                                     angle_diff(odom[2], prev_odom[2])))
            dist = math.hypot(dx, dy)
        if err > self.p('max_drift') or yaw_err > self.p('max_yaw_drift'):
            self.get_logger().warn(
                f'AMCL jumped {err:.2f} m / {math.degrees(yaw_err):.0f} deg against odometry, '
                'verification starts over at the new pose')
            self.verified_moves, self.verified_dist = 0, 0.0
            return
        if dist > self.p('min_move') / 2:
            self.verified_moves += 1
            self.verified_dist += dist
            self.get_logger().info(
                f'Verified move {self.verified_moves}/{self.p("verify_moves")}: drove '
                f'{dist:.2f} m, AMCL agrees within {err:.2f} m / '
                f'{math.degrees(yaw_err):.0f} deg')

    def verified(self):
        return (self.verified_moves >= int(self.p('verify_moves'))
                and self.verified_dist >= self.p('verify_distance'))
