"""Likelihood-field scan matching against the occupancy grid, independent of AMCL.

Same sensor model Nav2 AMCL uses (likelihood_field), so a score here means the same
as a particle weight there. auto_localize uses it to check whether AMCL's pose really
explains the scan and whether some other place explains it better; loc_debug uses
the map helpers for its diagnostics.
"""

import math

import numpy as np


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def angle_diff(a, b):
    return (a - b + np.pi) % (2 * np.pi) - np.pi


def rotate(q, v):
    """Rotate 3-vector(s) v (..., 3) by quaternion q (geometry_msgs Quaternion)."""
    u = np.array([q.x, q.y, q.z])
    t = 2.0 * np.cross(u, v)
    return v + q.w * t + np.cross(u, t)


class GridMap:
    """Occupancy grid interpreted exactly like Nav2 AMCL does (0 free, 100 occ, else unknown)."""

    def __init__(self, msg, max_dist):
        info = msg.info
        self.res = info.resolution
        self.w, self.h = info.width, info.height
        self.ox, self.oy = info.origin.position.x, info.origin.position.y
        self.origin_yaw = yaw_of(info.origin.orientation)
        self.data = np.array(msg.data, dtype=np.int16).reshape(self.h, self.w)
        self.free = self.data == 0
        self.occ = self.data == 100
        self.max_dist = max_dist
        self.dist = self._distance_field()

    def _distance_field(self):
        if not self.occ.any():
            return np.full(self.data.shape, self.max_dist)
        try:
            from scipy.ndimage import distance_transform_edt
            d = distance_transform_edt(~self.occ) * self.res
        except ImportError:   # slow-ish fallback: brushfire with 8-neighbourhood
            d = np.full(self.data.shape, np.inf)
            d[self.occ] = 0.0
            steps = int(math.ceil(self.max_dist / self.res)) + 1
            for _ in range(steps):
                p = np.pad(d, 1, constant_values=np.inf)
                cand = np.minimum.reduce([
                    p[1:-1, :-2] + self.res, p[1:-1, 2:] + self.res,
                    p[:-2, 1:-1] + self.res, p[2:, 1:-1] + self.res,
                    p[:-2, :-2] + self.res * 1.414, p[:-2, 2:] + self.res * 1.414,
                    p[2:, :-2] + self.res * 1.414, p[2:, 2:] + self.res * 1.414])
                d = np.minimum(d, cand)
        return np.minimum(d, self.max_dist)

    def cells(self, x, y):
        gx = np.floor((np.asarray(x) - self.ox) / self.res).astype(np.int64)
        gy = np.floor((np.asarray(y) - self.oy) / self.res).astype(np.int64)
        valid = (gx >= 0) & (gx < self.w) & (gy >= 0) & (gy < self.h)
        return gx, gy, valid

    def dist_at(self, x, y):
        gx, gy, valid = self.cells(x, y)
        out = np.full(gx.shape, self.max_dist)
        out[valid] = self.dist[gy[valid], gx[valid]]
        return out

    def is_free(self, x, y):
        gx, gy, valid = self.cells(x, y)
        out = np.zeros(gx.shape, dtype=bool)
        out[valid] = self.free[gy[valid], gx[valid]]
        return out

    def extent(self):
        return [self.ox, self.ox + self.w * self.res, self.oy, self.oy + self.h * self.res]


class ScanMatcher:
    """Scores robot poses (map frame) by how well a scan fits the map."""

    def __init__(self, grid, laser, z_hit, z_rand, sigma_hit, max_beams,
                 laser_min_range=-1.0, laser_max_range=-1.0):
        self.grid = grid
        self.laser = laser            # (x, y, quaternion) of the laser in the base frame, or None
        self.z_hit = z_hit
        self.z_rand = z_rand
        self.sigma = sigma_hit
        self.max_beams = max_beams
        self.min_range = laser_min_range
        self.max_range = laser_max_range

    def beams(self, scan):
        """Beams selected like AMCL does -> (ranges, base-frame angles, max range)."""
        r = np.array(scan.ranges, dtype=float)
        n = len(r)
        step = max((n - 1) // max(self.max_beams - 1, 1), 1)
        idx = np.arange(0, n, step)
        ang = scan.angle_min + idx * scan.angle_increment
        r = r[idx]
        rmax = scan.range_max if self.max_range <= 0 else min(scan.range_max, self.max_range)
        rmin = max(scan.range_min, self.min_range)
        keep = np.isfinite(r) & (r > rmin) & (r < rmax)
        r, ang = r[keep], ang[keep]
        if self.laser is not None:
            v = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], axis=1)
            v = rotate(self.laser[2], v)
            ang = np.arctan2(v[:, 1], v[:, 0])
        return r, ang, rmax

    def perfect(self, beams):
        r, _, rmax = beams
        return 1.0 + len(r) * (self.z_hit + self.z_rand / rmax) ** 3

    def score(self, xs, ys, yaws, beams):
        """AMCL likelihood-field weight for poses (arrays of equal length)."""
        r, ang, rmax = beams
        lx, ly = (self.laser[0], self.laser[1]) if self.laser is not None else (0.0, 0.0)
        c, s = np.cos(yaws), np.sin(yaws)
        px = xs + c * lx - s * ly
        py = ys + s * lx + c * ly
        a = yaws[:, None] + ang[None, :]
        ex = px[:, None] + r[None, :] * np.cos(a)
        ey = py[:, None] + r[None, :] * np.sin(a)
        d = self.grid.dist_at(ex, ey)
        pz = self.z_hit * np.exp(-d * d / (2 * self.sigma * self.sigma)) + self.z_rand / rmax
        return 1.0 + (pz ** 3).sum(axis=1)

    def search(self, xs, ys, yaws, beams):
        """Best score (and its yaw) for every position over the given yaw set."""
        best = np.full(len(xs), -np.inf)
        best_yaw = np.zeros(len(xs))
        for yaw in yaws:
            sc = self.score(xs, ys, np.full(len(xs), yaw), beams)
            better = sc > best
            best[better] = sc[better]
            best_yaw[better] = yaw
        return best, best_yaw

    def local_best(self, pose, beams, xy=0.1, xy_step=0.025,
                   yaw=math.radians(10), yaw_step=math.radians(2.5)):
        """Best score in a small window around pose (AMCL's mean is rarely the exact peak)."""
        off = np.arange(-xy, xy + 1e-9, xy_step)
        gx, gy = np.meshgrid(pose[0] + off, pose[1] + off)
        yaws = pose[2] + np.arange(-yaw, yaw + 1e-9, yaw_step)
        best, best_yaw = self.search(gx.ravel(), gy.ravel(), yaws, beams)
        i = int(np.argmax(best))
        return best[i], (gx.ravel()[i], gy.ravel()[i], best_yaw[i])

    def global_peaks(self, beams, k=3, sep=0.5, yaw_step_deg=5, max_positions=15000):
        """Top-k poses over all free cells, at least sep apart: [(x, y, yaw, score), ...]."""
        m = self.grid
        gy, gx = np.nonzero(m.free)
        stride = max(1, int(math.ceil(math.sqrt(len(gx) / float(max_positions)))))
        sel = (gx % stride == 0) & (gy % stride == 0)
        xs = m.ox + (gx[sel] + 0.5) * m.res
        ys = m.oy + (gy[sel] + 0.5) * m.res
        best, best_yaw = self.search(xs, ys, np.radians(np.arange(0, 360, yaw_step_deg)), beams)
        peaks = []
        for i in np.argsort(best)[::-1]:
            if all(math.hypot(xs[i] - p[0], ys[i] - p[1]) > sep for p in peaks):
                peaks.append((float(xs[i]), float(ys[i]), float(best_yaw[i]), float(best[i])))
                if len(peaks) == k:
                    break
        return peaks
