"""Talking to AMCL: tuning, sensor setup, (re)initialising the particle cloud, forced updates."""

import math

from rclpy.parameter import Parameter
from rclpy.time import Time
from geometry_msgs.msg import PoseWithCovarianceStamped
from rcl_interfaces.srv import SetParameters
from std_srvs.srv import Empty

from turtlebot3_autoloc.scan_match import GridMap, ScanMatcher


class AmclMixin:
    """Mixed into AutoLocalize; uses its parameters, clients and state."""

    def tune_amcl(self):
        wanted = [
            ('laser_max_range', Parameter.Type.DOUBLE, float(self.p('laser_max_range'))),
            ('laser_min_range', Parameter.Type.DOUBLE, float(self.p('laser_min_range'))),
            ('sigma_hit', Parameter.Type.DOUBLE, float(self.p('sigma_hit'))),
            ('z_hit', Parameter.Type.DOUBLE, float(self.p('z_hit'))),
            ('z_rand', Parameter.Type.DOUBLE, float(self.p('z_rand'))),
            ('laser_likelihood_max_dist', Parameter.Type.DOUBLE,
             float(self.p('laser_likelihood_max_dist'))),
            ('max_particles', Parameter.Type.INTEGER, int(self.p('max_particles'))),
            ('min_particles', Parameter.Type.INTEGER, int(self.p('min_particles'))),
            ('recovery_alpha_slow', Parameter.Type.DOUBLE, float(self.p('recovery_alpha_slow'))),
            ('recovery_alpha_fast', Parameter.Type.DOUBLE, float(self.p('recovery_alpha_fast'))),
        ]
        wanted = [w for w in wanted if w[2] > 0]
        if not wanted:
            return
        if not self.amcl_params.wait_for_service(timeout_sec=5.0):
            self.get_logger().warn('Cannot reach /amcl/set_parameters, AMCL left untuned.')
            return
        req = SetParameters.Request()
        req.parameters = [Parameter(n, t, v).to_parameter_msg() for n, t, v in wanted]
        result = self.call(self.amcl_params, req)
        if result is None:
            self.get_logger().warn('No answer from /amcl/set_parameters.')
            return
        for (name, _, value), res in zip(wanted, result.results):
            if res.successful:
                self.get_logger().info(f'AMCL {name} = {value}')
            else:
                self.get_logger().warn(f'AMCL rejected {name}: {res.reason} '
                                       '-> set it in the Nav2 params file instead')

    def setup_sensors(self):
        """Odometry, scan and laser pose are needed to drive; the map for the scan check."""
        self.wait_for('odometry', lambda: self.odom is not None, 5.0)
        if not self.wait_for('scan', lambda: self.scan is not None, 5.0):
            return
        if self.tf is not None:
            base, frame = self.p('base_frame'), self.scan.header.frame_id
            self.wait_for(f'TF {base} -> {frame}',
                          lambda: self.tf.can_transform(base, frame, Time()), 5.0)
            try:
                t = self.tf.lookup_transform(base, frame, Time())
                tr = t.transform.translation
                self.laser = (tr.x, tr.y, t.transform.rotation)
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f'Laser pose unknown ({e}), assuming base origin')
        if not self.p('scan_check'):
            return
        if not self.wait_for('map', lambda: self.map_msg is not None, 10.0):
            self.get_logger().warn('Scan check disabled: no map')
            return
        max_dist = self.p('laser_likelihood_max_dist')
        self.matcher = ScanMatcher(
            GridMap(self.map_msg, max_dist if max_dist > 0 else 2.0), self.laser,
            z_hit=self.p('z_hit'), z_rand=self.p('z_rand'), sigma_hit=self.p('sigma_hit'),
            max_beams=int(self.p('match_beams')), laser_min_range=self.p('laser_min_range'),
            laser_max_range=self.p('laser_max_range'))

    def send_initial_pose(self, x=0.0, y=0.0, yaw=0.0, xy_std=0.5, yaw_std=0.26):
        while self.init_pub.get_subscription_count() == 0:
            self.wait(0.2)
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = 'map'          # stamp 0 = "use latest transform"
        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)
        msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.pose.orientation.w = math.cos(yaw / 2.0)
        msg.pose.covariance[0] = msg.pose.covariance[7] = xy_std ** 2
        msg.pose.covariance[35] = yaw_std ** 2
        self.init_pub.publish(msg)
        self.wait(1.0)

    def scatter(self):
        self.get_logger().info('Spreading particles over the whole map ...')
        self.call(self.global_loc, Empty.Request())
        self.pose = None
        self.cloud = None
        self.fresh = 'after scatter'
        self.reset_verification()
        self.wait(0.5)

    def seed(self, x, y, yaw):
        self.get_logger().info(f'Re-seeding AMCL at the unique best scan match '
                               f'({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg)')
        self.send_initial_pose(x, y, yaw, xy_std=0.1, yaw_std=0.15)
        self.pose = None
        self.cloud = None
        self.fresh = 'after seed'
        self.reset_verification()

    def update_while_still(self):
        """Let AMCL integrate a few scans taken while the robot is not moving."""
        self.wait(0.3)   # let the robot settle, get a fresh scan
        n = max(int(self.p('updates_per_stop')), 1)
        per_update = max(self.p('pause') / n, 0.25)
        for _ in range(n):
            self.call(self.nomotion, Empty.Request())
            self.wait(per_update)   # next scan triggers the forced update
