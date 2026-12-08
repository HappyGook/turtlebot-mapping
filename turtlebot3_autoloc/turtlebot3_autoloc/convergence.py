"""Judging the particle cloud: cluster mass / spread gates and the own scan-to-map check."""

import math

import numpy as np

from turtlebot3_autoloc.scan_match import angle_diff, yaw_of


class ConvergenceMixin:
    """Mixed into AutoLocalize; uses its parameters and state."""

    def log_cloud(self, label):
        if self.cloud is None or not self.cloud.particles:
            self.get_logger().info(f'{label}: no particle cloud received yet')
            return
        xs = [pt.pose.position.x for pt in self.cloud.particles]
        ys = [pt.pose.position.y for pt in self.cloud.particles]
        self.get_logger().info(
            f'{label}: {len(xs)} particles, x {min(xs):.1f}..{max(xs):.1f} m, '
            f'y {min(ys):.1f}..{max(ys):.1f} m')

    def cloud_stats(self):
        """(share of particle weight within cluster_radius / cluster_yaw of /amcl_pose,
        spatial spread of the whole cloud in m)."""
        pose = self.pose_tuple()
        if pose is None or self.cloud is None or not self.cloud.particles:
            return 0.0, float('inf')
        pts = np.array([[pt.pose.position.x, pt.pose.position.y,
                         yaw_of(pt.pose.orientation), pt.weight]
                        for pt in self.cloud.particles])
        w = pts[:, 3]
        w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))
        inside = ((np.hypot(pts[:, 0] - pose[0], pts[:, 1] - pose[1]) < self.p('cluster_radius'))
                  & (np.abs(angle_diff(pts[:, 2], pose[2])) < self.p('cluster_yaw')))
        mean = w @ pts[:, :2]
        spread = math.sqrt(float(w @ ((pts[:, :2] - mean) ** 2).sum(axis=1)))
        return float(w[inside].sum()), spread

    def converged(self, mass, spread, keep=False):
        """Strict gate to start / finish verifying, looser one (keep) to stay in it."""
        if keep:
            return mass >= self.p('keep_cluster_mass') and spread <= self.p('keep_spread')
        return mass >= self.p('min_cluster_mass') and spread <= self.p('max_spread')

    def check_fit(self):
        """Own scan match: fit near AMCL's pose and best fit anywhere (both / perfect)."""
        pose = self.pose_tuple()
        if self.matcher is None or self.scan is None or pose is None:
            return None
        beams = self.matcher.beams(self.scan)
        if len(beams[0]) < 10:
            return None
        perfect = self.matcher.perfect(beams)
        local, _ = self.matcher.local_best(pose, beams)
        peaks = self.matcher.global_peaks(beams, k=3)
        best = max([local] + [p[3] for p in peaks])
        return {'local': local / perfect, 'best': best / perfect, 'peaks': peaks,
                'perfect': perfect}

    def fit_problem(self, fit):
        if fit is None:
            return None
        if fit['local'] < self.p('min_fit'):
            return f'scan fits the map poorly there (fit {fit["local"]:.2f} < {self.p("min_fit")})'
        if fit['local'] < self.p('fit_ratio') * fit['best']:
            x, y, _, _ = fit['peaks'][0]
            return (f'another place fits the scan clearly better (fit {fit["best"]:.2f} at '
                    f'({x:.2f}, {y:.2f}) vs {fit["local"]:.2f})')
        return None

    def recover(self, fit):
        """AMCL sits on a wrong look-alike: re-seed if the scan match is unique, else scatter."""
        peaks = (fit or {}).get('peaks') or []
        if peaks and peaks[0][3] / fit['perfect'] >= self.p('min_fit') and (
                len(peaks) == 1 or peaks[1][3] < self.p('unique_ratio') * peaks[0][3]):
            self.seed(*peaks[0][:3])
        else:
            if len(peaks) > 1:
                self.get_logger().info(
                    'Best scan matches are ambiguous (' + ', '.join(
                        f'({x:.2f}, {y:.2f}) {s / fit["perfect"]:.2f}' for x, y, _, s in peaks)
                    + '), scattering instead of seeding')
            self.scatter()

    def log_stop(self, step, mass, spread, fit=None):
        pose = self.pose_tuple()
        line = f'Stop {step}: cluster {100 * mass:.0f}%, spread {spread:.2f} m'
        if pose is not None:
            line += f' around ({pose[0]:.2f}, {pose[1]:.2f}, {math.degrees(pose[2]):.0f} deg)'
        if fit is not None:
            line += f', scan fit {fit["local"]:.2f} (best anywhere {fit["best"]:.2f})'
        self.get_logger().info(line)
