"""Autonomous global localization for TurtleBot3 with Nav2 AMCL (ROS 2 Humble).

Flow:
  1. Wait for AMCL, tune its sensor model, send a dummy /initialpose (so AMCL starts
     publishing) and call /reinitialize_global_localization: particles everywhere.
  2. Search: turn in steps, stand still, force AMCL updates. If a full turn does not
     make the cloud converge, drive a short distance into free space and turn again.
     The free directions come from the live scan, not from the map: while the pose is
     unknown, a "free cell in the map" can not be turned into a motion command.
     Among them the one with the highest discovery value wins: far from the spots
     already stood on (odom frame), with open space ahead. Can't localise -> go elsewhere.
     After moves_before_rescatter moves without convergence, scatter again.
  3. Converged = most of the particles sit in one cluster around /amcl_pose AND the
     whole cloud is small (spatial spread). The particle count says nothing here: it
     sits at min_particles both at a wrong spot and at the right one.
     Hysteresis: a strict gate starts the verification and ends it, a looser one keeps
     it alive in between (a drive or a turn spreads the cloud a bit).
  4. Verify: the lab maze has corners that look alike from inside, so a converged
     cloud can sit at the wrong one, and turning in place can not tell them apart.
     Moving can. Drive verify_moves short moves; after each one check that
       - the scan still fits the map at the AMCL pose (own scan match, same model),
       - no other place in the map fits the scan clearly better,
       - AMCL moved the way the odometry did (no jump).
     A failed fit means AMCL took a look-alike: re-seed AMCL at the best global scan
     match if that one is unique, otherwise scatter again.
  5. Stop and exit. Nav2 stays running for goal navigation.

Files (AutoLocalize is assembled from mixins):
  auto_localize.py   parameters, ROS wiring, callbacks, main loop (run)
  amcl_interface.py  AMCL tuning, sensor setup, scatter / seed, forced updates
  convergence.py     cloud gates (mass / spread), scan fit check, recovery, stop logs
  verification.py    AMCL vs odometry consistency over verify_moves
  exploration.py     discovery value, direction choice, one search / verify move
  motion.py          cmd_vel, turning, driving straight, free space from the scan
  scan_match.py      own likelihood-field scan matcher
  loc_debug.py       optional debug output
"""

import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from nav2_msgs.msg import ParticleCloud
from nav_msgs.msg import OccupancyGrid, Odometry
from rcl_interfaces.srv import SetParameters
from sensor_msgs.msg import LaserScan
from std_srvs.srv import Empty

from turtlebot3_autoloc.amcl_interface import AmclMixin
from turtlebot3_autoloc.convergence import ConvergenceMixin
from turtlebot3_autoloc.exploration import ExplorationMixin
from turtlebot3_autoloc.map_source import MapSourcePublisher
from turtlebot3_autoloc.motion import MotionMixin
from turtlebot3_autoloc.scan_match import yaw_of
from turtlebot3_autoloc.verification import VerificationMixin


class AutoLocalize(AmclMixin, ConvergenceMixin, VerificationMixin, ExplorationMixin,
                   MotionMixin, Node):

    def __init__(self):
        super().__init__('auto_localize')

        # searching: turn in place
        self.declare_parameter('angular_speed', 0.4)      # rad/s while turning
        self.declare_parameter('step_angle', 0.785)       # rad per step (45 deg)
        self.declare_parameter('pause', 1.0)              # s standing still per step
        self.declare_parameter('updates_per_stop', 2)     # forced AMCL updates per stop
        self.declare_parameter('turns_before_move', 1)    # full turns w/o convergence, then drive
        self.declare_parameter('moves_before_rescatter', 4)
        # driving (directions are picked from the live scan)
        self.declare_parameter('linear_speed', 0.05)      # m/s
        self.declare_parameter('move_distance', 0.25)     # m per move (= AMCL update_min_d)
        self.declare_parameter('min_move', 0.08)          # m, less free space is not worth it
        self.declare_parameter('robot_radius', 0.105)     # m, TB3 burger
        self.declare_parameter('side_margin', 0.01)       # m extra on each side of the path
        self.declare_parameter('front_margin', 0.05)      # m kept to the wall in front
        self.declare_parameter('base_frame', 'base_footprint')
        # discovery value of a direction (instead of a random pick)
        self.declare_parameter('visit_sigma', 0.2)        # m, how far a stop counts as "seen"
        self.declare_parameter('open_weight', 0.3)        # bonus for free space ahead
        self.declare_parameter('open_lookahead', 1.0)     # m, free space beyond counts no more
        # convergence (particle cloud)
        # (bag 03-12: wrong spot mass <= 0.6 / spread >= 0.65 m, right spot mass >= 0.74 /
        #  spread <= 0.4 m; the old 0.2 m / 20 deg / 0.8 gate dipped to 0.45 while right)
        self.declare_parameter('cluster_radius', 0.3)     # m around /amcl_pose
        self.declare_parameter('cluster_yaw', 0.5)        # rad (29 deg) around /amcl_pose
        self.declare_parameter('min_cluster_mass', 0.7)   # share of particles in that cluster
        self.declare_parameter('max_spread', 0.35)        # m, sqrt(var x + var y) of the cloud
        self.declare_parameter('keep_cluster_mass', 0.5)  # looser gate while verifying
        self.declare_parameter('keep_spread', 0.5)        # m
        # verification by driving
        self.declare_parameter('verify_moves', 2)
        self.declare_parameter('verify_distance', 0.3)    # m driven in total while consistent
        self.declare_parameter('max_drift', 0.15)         # m, AMCL vs odom displacement per move
        self.declare_parameter('max_yaw_drift', 0.3)      # rad, same for heading
        self.declare_parameter('scan_check', True)        # own scan-to-map match
        self.declare_parameter('min_fit', 0.6)            # fit at AMCL pose / perfect fit
        self.declare_parameter('fit_ratio', 0.9)          # fit at AMCL pose / best fit anywhere
        self.declare_parameter('unique_ratio', 0.9)       # 2nd / 1st global peak below = unique
        self.declare_parameter('match_beams', 60)         # like AMCL max_beams
        self.declare_parameter('timeout', 300.0)          # s
        # AMCL tuning (<= 0 keeps AMCL's own value)
        self.declare_parameter('laser_max_range', 3.5)    # m
        self.declare_parameter('laser_min_range', -1.0)   # m, halls are 30-60 cm: keep close hits
        # Likelihood-field sensor model. AMCL's defaults (sigma_hit 0.2, z_hit/z_rand 0.5)
        # are blurrier than the 30-60 cm halls: with them almost every pose in the box
        # maze "fits" and the heading never resolves.
        self.declare_parameter('sigma_hit', 0.06)         # m, ~1 map cell + lidar noise
        self.declare_parameter('z_hit', 0.85)
        self.declare_parameter('z_rand', 0.15)
        self.declare_parameter('laser_likelihood_max_dist', 0.5)  # m
        self.declare_parameter('max_particles', 10000)
        self.declare_parameter('min_particles', 2000)
        self.declare_parameter('recovery_alpha_slow', 0.001)
        self.declare_parameter('recovery_alpha_fast', 0.1)
        # debugging (see loc_debug.py)
        self.declare_parameter('debug', True)
        self.declare_parameter('debug_dir', '~/.ros/autoloc_debug')
        self.declare_parameter('debug_png', True)            # needs matplotlib
        self.declare_parameter('debug_global_search', True)  # brute-force scan match
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('map_file', '')   # '' = ask map_server (for /map_source)
        # optional ground truth in the map frame (nan = unknown), e.g. read off RViz
        self.declare_parameter('true_x', float('nan'))
        self.declare_parameter('true_y', float('nan'))
        self.declare_parameter('true_yaw', float('nan'))   # rad

        self.p = lambda name: self.get_parameter(name).value

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.init_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.pose_cb, 10)
        self.create_subscription(ParticleCloud, '/particle_cloud', self.cloud_cb,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.odom_cb, 10)
        self.create_subscription(LaserScan, self.p('scan_topic'), self.scan_cb,
                                 qos_profile_sensor_data)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self.map_cb, latched)
        # once, latched: which map is loaded -> Lab-Vision names its landmark file after it
        self.map_source = MapSourcePublisher(self, self.p('map_file'))
        self.global_loc = self.create_client(Empty, '/reinitialize_global_localization')
        self.nomotion = self.create_client(Empty, '/request_nomotion_update')
        self.amcl_params = self.create_client(SetParameters, '/amcl/set_parameters')

        try:
            from tf2_ros import Buffer, TransformListener
            self.tf = Buffer()
            self._tfl = TransformListener(self.tf, self)
        except ImportError:
            self.tf = None

        self.pose = None
        self.cloud = None
        self.odom = None           # (x, y, yaw) in the odom frame
        self.scan = None
        self.map_msg = None
        self.laser = None          # (x, y, quaternion) of the laser in the base frame
        self.matcher = None
        self.visited = []          # (x, y) in the odom frame of every stop
        self.fresh = 'start'       # label for the first stop after scatter / seed
        self.reset_verification()

        self.dbg = None
        if self.p('debug'):
            from turtlebot3_autoloc.loc_debug import LocalizationDebugger
            self.dbg = LocalizationDebugger(self)

    # ---------- callbacks / small helpers ----------

    def pose_cb(self, msg):
        self.pose = msg

    def cloud_cb(self, msg):
        self.cloud = msg

    def odom_cb(self, msg):
        p = msg.pose.pose
        self.odom = (p.position.x, p.position.y, yaw_of(p.orientation))

    def scan_cb(self, msg):
        self.scan = msg

    def map_cb(self, msg):
        self.map_msg = msg

    def pose_tuple(self):
        if self.pose is None:
            return None
        pp = self.pose.pose.pose
        return pp.position.x, pp.position.y, yaw_of(pp.orientation)

    def wait(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_for(self, what, cond, timeout):
        end = time.time() + timeout
        while not cond() and time.time() < end:
            self.wait(0.1)
        if not cond():
            self.get_logger().warn(f'No {what} received within {timeout:.0f} s')
        return cond()

    def call(self, client, request):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        return future.result()

    # ---------- main loop ----------

    def run(self):
        self.get_logger().info('Waiting for AMCL ...')
        self.global_loc.wait_for_service()
        self.nomotion.wait_for_service()

        self.tune_amcl()
        self.setup_sensors()
        if self.dbg:
            self.dbg.setup()
        self.send_initial_pose()   # dummy, so AMCL starts publishing
        self.scatter()

        steps_per_turn = math.ceil(2 * math.pi / self.p('step_angle'))
        start = time.time()
        step = 0
        turns = 0      # turn steps since the last move / scatter
        moves = 0      # search moves since the last scatter
        localized = False

        self.get_logger().info('Localizing: turn / drive, stop, update ...')
        while rclpy.ok() and time.time() - start < self.p('timeout'):
            self.update_while_still()
            label, self.fresh = self.fresh, ''
            if label:
                self.log_cloud(f'After first update ({label})')
            if self.dbg:
                self.dbg.on_stop(step, label)
            step += 1
            self.remember_stop()

            mass, spread = self.cloud_stats()
            verifying = self.anchor is not None
            if not self.converged(mass, spread, keep=verifying):
                self.log_stop(step, mass, spread)
                if verifying:
                    self.get_logger().info('Cluster dissolved, verification reset')
                    self.reset_verification()
                if turns < steps_per_turn * int(self.p('turns_before_move')):
                    self.turn_step()
                    turns += 1
                elif moves >= int(self.p('moves_before_rescatter')):
                    self.get_logger().warn(f'Not converged after {moves} moves, re-scattering')
                    self.scatter()
                    turns = moves = 0
                else:
                    self.get_logger().info('Turning alone does not decide, driving elsewhere')
                    if self.move_step():
                        moves += 1
                    turns = 0
                continue

            fit = self.check_fit()
            self.log_stop(step, mass, spread, fit)
            problem = self.fit_problem(fit)
            if problem:
                self.get_logger().warn(f'Rejecting AMCL pose: {problem}')
                self.recover(fit)
                turns = moves = 0
                continue

            self.advance_verification()
            if self.verified():
                if self.converged(mass, spread):
                    localized = True
                    break
                self.turn_step()   # driven enough, but the cloud is loose: look again
                continue
            if not self.move_step():
                self.turn_step()   # boxed in: look around, the next stop picks again
        self.stop()

        if localized:
            x, y, yaw = self.pose_tuple()
            self.get_logger().info(
                f'Localized at x={x:.2f}, y={y:.2f}, yaw={math.degrees(yaw):.0f} deg '
                f'(verified over {self.verified_dist:.2f} m)')
        else:
            self.get_logger().warn(
                'Not localized. Move the robot a bit and run this node again, '
                'or set the pose manually with "2D Pose Estimate" in RViz.')
        if self.dbg:
            self.dbg.finish(localized)


def main():
    rclpy.init()
    node = AutoLocalize()
    try:
        node.run()
    except KeyboardInterrupt:
        node.drive(0.0)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
