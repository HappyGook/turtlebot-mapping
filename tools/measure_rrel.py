#!/usr/bin/env python3
"""Measure r_rel: the distance up to which the lidar still reliably sees a (low) box wall.

Procedure: put the robot ~0.25-0.4 m in front of a box wall, facing it squarely, with
>= 3 m of free floor behind the robot. Start this script, then let the robot reverse
slowly and straight away from the wall. Ctrl+C prints a table and writes a CSV.

For every scan the script compares the beams in a small sector (default: straight ahead)
with the distance the wall SHOULD be at (first reading + distance driven by odometry):
  hit_frac = share of sector beams that end on the wall (+-tol)
r_rel = last distance bin before hit_frac drops below 0.5.

Run on the remote PC:
  python3 measure_rrel.py --ros-args -p sector_deg:=0.0 -p csv:=$HOME/rrel_front.csv
"""
import math
import statistics

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry


class MeasureRRel(Node):
    def __init__(self):
        super().__init__('measure_rrel')
        self.declare_parameter('sector_deg', 0.0)      # 0 = front, 90 = left, 180 = back
        self.declare_parameter('half_width_deg', 5.0)  # sector = center +- this
        self.declare_parameter('tol', 0.08)            # m, beam counts as wall hit
        self.declare_parameter('bin', 0.10)            # m, table resolution
        self.declare_parameter('csv', '')              # optional output file
        g = lambda n: self.get_parameter(n).value
        self.center = math.radians(g('sector_deg'))
        self.half = math.radians(g('half_width_deg'))
        self.tol, self.bin, self.csv = g('tol'), g('bin'), g('csv')

        self.odom_xy = None
        self.start_xy = None
        self.d0 = None
        self.rows = []  # (expected_dist, hit_frac, median_range, n_valid, n_beams)
        self.create_subscription(Odometry, 'odom', self.on_odom, 10)
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.get_logger().info('waiting for /scan and /odom ...')

    def on_odom(self, msg):
        p = msg.pose.pose.position
        self.odom_xy = (p.x, p.y)

    def sector(self, msg):
        out = []
        for i, r in enumerate(msg.ranges):
            a = msg.angle_min + i * msg.angle_increment
            da = math.atan2(math.sin(a - self.center), math.cos(a - self.center))
            if abs(da) <= self.half:
                ok = math.isfinite(r) and msg.range_min <= r <= msg.range_max
                out.append(r if ok else None)
        return out

    def on_scan(self, msg):
        if self.odom_xy is None:
            return
        beams = self.sector(msg)
        valid = [r for r in beams if r is not None]
        if not beams:
            return
        if self.d0 is None:
            if not valid:
                self.get_logger().warn('no valid return in sector - is the wall in front?')
                return
            self.d0 = statistics.median(valid)
            self.start_xy = self.odom_xy
            self.get_logger().info(f'start: wall at {self.d0:.3f} m. Now reverse slowly.')
            if self.d0 > 1.0:
                self.get_logger().warn('start distance > 1 m - start closer to the wall')
        travelled = math.dist(self.odom_xy, self.start_xy)
        expected = self.d0 + travelled
        hits = sum(1 for r in valid if abs(r - expected) <= self.tol)
        frac = hits / len(beams)
        med = statistics.median(valid) if valid else float('nan')
        self.rows.append((expected, frac, med, len(valid), len(beams)))
        self.get_logger().info(
            f'expected {expected:5.2f} m | wall hits {hits:2d}/{len(beams):2d} '
            f'({frac:4.0%}) | median range {med:5.2f} m | valid {len(valid)}')

    def report(self):
        if not self.rows:
            print('no data')
            return
        bins = {}
        for exp, frac, *_ in self.rows:
            bins.setdefault(int(exp / self.bin), []).append(frac)
        print(f'\n{"distance [m]":>14} {"wall-hit share":>15} {"scans":>6}')
        r_rel = None
        for b in sorted(bins):
            m = statistics.mean(bins[b])
            print(f'{b*self.bin:6.2f}-{(b+1)*self.bin:5.2f}  {m:14.0%} {len(bins[b]):6d}')
            if r_rel is None and m < 0.5:
                r_rel = b * self.bin
        if r_rel is None:
            print('\nwall was seen (>=50%) over the whole run -> r_rel > max distance driven')
        else:
            print(f'\nr_rel ~ {r_rel:.2f} m (first bin where < 50% of beams hit the wall)')
        if self.csv:
            with open(self.csv, 'w') as f:
                f.write('expected_m,hit_frac,median_range_m,n_valid,n_beams\n')
                for row in self.rows:
                    f.write(','.join(f'{v:.4f}' if isinstance(v, float) else str(v)
                                     for v in row) + '\n')
            print(f'CSV written to {self.csv}')


def main():
    rclpy.init()
    node = MeasureRRel()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.report()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
