"""Wall-visibility model on an occupancy grid (pure numpy, no ROS).

Conventions (same as the other packages): ``data`` is the OccupancyGrid
reshaped to (height, width), rows = y, columns = x, map origin yaw = 0.
Cell (r, c) has its centre at ``origin + (c + 0.5) * res, origin + (r + 0.5) * res``.

What the camera has to see are the *wall faces*: sides of non-free cells that
border the interior free space (a thin wall between two rooms has two). A ray
from the camera stops at the first non-free cell, so only these inner faces
are ever visible. That also covers thick walls and the outer side of the
building (which is never a target).
"""
import math

import numpy as np

UNKNOWN = -1
N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
FACES = [(1, 0), (-1, 0), (0, 1), (0, -1)]   # (dr, dc) towards the interior neighbour


# ---------------------------------------------------------------- grid ops
def shift(mask, dr, dc, fill=False):
    """out[r, c] = mask[r - dr, c - dc]; cells shifted in from outside get ``fill``."""
    h, w = mask.shape
    out = np.full_like(mask, fill)
    out[max(dr, 0):h + min(dr, 0), max(dc, 0):w + min(dc, 0)] = \
        mask[max(-dr, 0):h + min(-dr, 0), max(-dc, 0):w + min(-dc, 0)]
    return out


def disk(radius_cells):
    r = int(math.ceil(radius_cells))
    return [(dr, dc) for dr in range(-r, r + 1) for dc in range(-r, r + 1)
            if dr * dr + dc * dc <= radius_cells * radius_cells]


def dilate(mask, radius_cells):
    out = mask.copy()
    for dr, dc in disk(radius_cells):
        if dr or dc:
            out |= shift(mask, dr, dc)
    return out


def erode(mask, radius_cells):
    return ~dilate(~mask, radius_cells)


def touches(mask, other):
    """Cells of ``mask`` with at least one 8-neighbour in ``other``."""
    near = np.zeros_like(other)
    for dr, dc in N8:
        near |= shift(other, dr, dc)
    return mask & near


def flood_fill(passable, seed_rc):
    """4-connected region of ``passable`` that contains ``seed_rc``."""
    region = np.zeros_like(passable)
    region[seed_rc] = True
    while True:
        grown = region.copy()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            grown |= shift(region, dr, dc)
        grown &= passable
        if np.array_equal(grown, region):
            return region
        region = grown


def distance_field(obstacle, res):
    """Euclidean distance (m) from every cell centre to the nearest obstacle cell centre."""
    try:
        from scipy import ndimage
        return ndimage.distance_transform_edt(~obstacle) * res
    except ImportError:
        pass
    if not obstacle.any():
        return np.full(obstacle.shape, np.inf)
    # only obstacle cells with a non-obstacle neighbour can be the nearest one
    edge = touches(obstacle, ~obstacle)
    if not edge.any():
        edge = obstacle
    er, ec = np.nonzero(edge)
    rr, cc = np.indices(obstacle.shape)
    rr, cc = rr.ravel(), cc.ravel()
    out = np.empty(rr.size)
    chunk = max(1, 2_000_000 // er.size)
    for s in range(0, rr.size, chunk):
        d2 = (rr[s:s + chunk, None] - er[None]) ** 2 + (cc[s:s + chunk, None] - ec[None]) ** 2
        out[s:s + chunk] = np.sqrt(d2.min(axis=1))
    out = out.reshape(obstacle.shape) * res
    out[obstacle] = 0.0
    return out


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


# ---------------------------------------------------------------- model
class WallModel:
    """Interior, wall surface cells and ray-cast visibility of one map."""

    def __init__(self, data, res, origin_xy, start_xy, *, occ_min=65, gap_close_m=0.0,
                 bounds=None, unknown_is_wall=True):
        self.data = np.asarray(data, dtype=np.int16)
        self.res = float(res)
        self.ox, self.oy = float(origin_xy[0]), float(origin_xy[1])
        self.h, self.w = self.data.shape

        self.free = (self.data >= 0) & (self.data < occ_min)
        self.occ = self.data >= occ_min
        self.blocking = ~self.free          # rays stop at walls AND at unknown cells
        self.clearance = distance_field(self.blocking, self.res)

        # ---- interior: free space reachable from the robot, inside the building
        passable = self.free.copy()
        if gap_close_m > 0.0:
            # closing = dilate + erode: fills wall gaps narrower than ~2*gap_close_m
            r = gap_close_m / self.res
            passable &= ~erode(dilate(self.occ, r), r)
        if bounds is not None:
            x0, y0, x1, y1 = bounds
            xs, ys = self.cell_centres()
            passable &= (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
        seed = self.nearest(passable, start_xy, max_dist=0.5)
        if seed is None:
            raise ValueError(f'start {start_xy} is not near any free cell of the map')
        self.interior = flood_fill(passable, seed)

        # ---- targets: wall faces towards the interior. A face is (wall cell,
        # side): a thin wall with rooms on both sides has two faces, and seeing
        # one side says nothing about a text on the other side.
        wall = self.occ | (self.data == UNKNOWN) if unknown_is_wall else self.occ
        self.face_index = np.full(self.data.shape + (4,), -1, dtype=np.int32)
        rcs, sides = [], []
        for k, (dr, dc) in enumerate(FACES):
            m = wall & shift(self.interior, -dr, -dc)     # neighbour (r+dr, c+dc) is interior
            rc = np.argwhere(m)
            self.face_index[rc[:, 0], rc[:, 1], k] = len(sides) + np.arange(len(rc))
            rcs.append(rc)
            sides += [k] * len(rc)
        self.target_rc = np.concatenate(rcs) if rcs else np.zeros((0, 2), dtype=int)
        self.target_side = np.array(sides, dtype=int)
        self.target_normal = self._normals()                      # (N, 2) x, y, pointing inwards

    # ---------------------------------------------------------- helpers
    @property
    def n_targets(self):
        return len(self.target_rc)

    def cell_centres(self):
        rr, cc = np.indices(self.data.shape)
        return self.ox + (cc + 0.5) * self.res, self.oy + (rr + 0.5) * self.res

    def to_cell(self, x, y):
        return int(math.floor((y - self.oy) / self.res)), int(math.floor((x - self.ox) / self.res))

    def to_world(self, r, c):
        return self.ox + (c + 0.5) * self.res, self.oy + (r + 0.5) * self.res

    def nearest(self, mask, xy, max_dist=math.inf):
        """Cell of ``mask`` closest to ``xy`` (None if none within max_dist)."""
        cells = np.argwhere(mask)
        if len(cells) == 0:
            return None
        xs = self.ox + (cells[:, 1] + 0.5) * self.res
        ys = self.oy + (cells[:, 0] + 0.5) * self.res
        d = np.hypot(xs - xy[0], ys - xy[1])
        i = int(np.argmin(d))
        return tuple(cells[i]) if d[i] <= max_dist else None

    def _normals(self):
        """Face normal: mean direction to the interior 8-neighbours on the face's
        side (smooths staircase-shaped diagonal walls)."""
        n = np.zeros((self.n_targets, 2))
        side = np.array(FACES)[self.target_side]                 # (N, 2) dr, dc
        for dr, dc in N8:
            r = self.target_rc[:, 0] + dr
            c = self.target_rc[:, 1] + dc
            ok = (r >= 0) & (r < self.h) & (c >= 0) & (c < self.w)
            ok &= side[:, 0] * dr + side[:, 1] * dc > 0
            inside = np.zeros(self.n_targets, dtype=bool)
            inside[ok] = self.interior[r[ok], c[ok]]
            n[inside] += np.array([dc, dr]) / math.hypot(dc, dr)
        norm = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.maximum(norm, 1e-9)

    def cells_with(self, face_mask):
        """Grid mask of the wall cells that have at least one face in ``face_mask``."""
        out = np.zeros(self.data.shape, dtype=bool)
        rc = self.target_rc[face_mask]
        out[rc[:, 0], rc[:, 1]] = True
        return out

    # ---------------------------------------------------------- visibility
    def cast(self, x, y, d_min, d_max, max_incidence_deg):
        """360 deg ray fan from (x, y).

        Returns (angles, target) arrays of equal length: ``target`` is the index
        of the wall face a ray sees, or -1 if it sees none (too close,
        too far, too oblique, or the hit is not a target).
        """
        step = 0.5 * self.res
        n_rays = max(36, int(math.ceil(2.0 * math.pi * d_max / step)))
        ang = np.arange(n_rays) * (2.0 * math.pi / n_rays)
        dist = np.arange(1, int(math.ceil(d_max / step)) + 2) * step
        dx, dy = np.cos(ang), np.sin(ang)
        px = x + dx[:, None] * dist[None]
        py = y + dy[:, None] * dist[None]
        c = np.floor((px - self.ox) / self.res).astype(int)
        r = np.floor((py - self.oy) / self.res).astype(int)
        inside = (r >= 0) & (r < self.h) & (c >= 0) & (c < self.w)
        rc, cc = np.clip(r, 0, self.h - 1), np.clip(c, 0, self.w - 1)
        blk = ~inside | self.blocking[rc, cc]

        first = np.argmax(blk, axis=1)
        rows = np.arange(n_rays)
        hit_d = dist[first]
        ok = blk[rows, first] & inside[rows, first] & (hit_d >= d_min) & (hit_d <= d_max)
        rh, ch = rc[rows, first], cc[rows, first]

        # face that was hit: the side from which the ray entered the wall cell
        # (last free sample before the hit; samples move <= 1 cell per axis)
        r0, c0 = math.floor((y - self.oy) / self.res), math.floor((x - self.ox) / self.res)
        prev = np.maximum(first - 1, 0)
        rp = np.where(first > 0, r[rows, prev], r0)
        cp = np.where(first > 0, c[rows, prev], c0)
        dr, dc = np.sign(rp - rh), np.sign(cp - ch)
        f_row = np.where(dr != 0, self.face_index[rh, ch, np.where(dr > 0, 0, 1)], -1)
        f_col = np.where(dc != 0, self.face_index[rh, ch, np.where(dc > 0, 2, 3)], -1)
        # diagonal entry: prefer the face the ray meets more head-on
        prefer_row = np.abs(dy) >= np.abs(dx)
        first_choice = np.where(prefer_row, f_row, f_col)
        target = np.where(first_choice >= 0, first_choice, np.maximum(f_row, f_col))
        target = np.where(ok, target, -1)

        # incidence: angle between the face normal and the ray back to the camera
        has = target >= 0
        cos_inc = np.zeros(n_rays)
        nrm = self.target_normal[target[has]]
        cos_inc[has] = -(dx[has] * nrm[:, 0] + dy[has] * nrm[:, 1])
        target[has & (cos_inc < math.cos(math.radians(max_incidence_deg)))] = -1
        return ang, target

    @staticmethod
    def in_fov(ang, target, yaw, fov_deg):
        """Unique target indices of a ray fan that lie inside the camera FOV at ``yaw``."""
        sel = (np.abs(wrap(ang - yaw)) <= math.radians(fov_deg) / 2.0) & (target >= 0)
        return np.unique(target[sel])

    def visible(self, x, y, yaw, fov_deg, d_min, d_max, max_incidence_deg):
        ang, target = self.cast(x, y, d_min, d_max, max_incidence_deg)
        return self.in_fov(ang, target, yaw, fov_deg)

    # ---------------------------------------------------------- candidates
    def candidates(self, min_clearance, spacing):
        """Viewpoint positions: interior cells with enough clearance, thinned so
        that no two are closer than ``spacing``; centred cells are preferred
        (so narrow corridors still get candidates on their centre line)."""
        valid = self.interior & (self.clearance >= min_clearance)
        cells = np.argwhere(valid)
        order = np.argsort(-self.clearance[valid], kind='stable')
        taken = np.zeros_like(valid)
        offs = disk(spacing / self.res - 1e-6)
        out = []
        for r, c in cells[order]:
            if taken[r, c]:
                continue
            out.append((r, c))
            for dr, dc in offs:
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.h and 0 <= cc < self.w:
                    taken[rr, cc] = True
        return out
