"""Wall-visibility model on an occupancy grid (pure numpy, no ROS).

Conventions (same as the other packages): ``data`` is the OccupancyGrid
reshaped to (height, width), rows = y, columns = x, map origin yaw = 0.
Cell (r, c) has its centre at ``origin + (c + 0.5) * res, origin + (r + 0.5) * res``.

What the camera has to see are the *wall faces*: sides of non-free cells that
border the interior free space (a thin wall between two rooms has two). A ray
from the camera stops at the first non-free cell, so only these inner faces
are ever visible. Whether a side of a wall is a target depends only on whether
it borders the interior, never on how thick the wall was mapped.

Inside / outside: map_server loads the saved PGM with free_thresh 0.25, which
turns the unknown grey (205) into FREE, so the live /map has no unknown cells
and the space around the building looks drivable. The building outline is
therefore taken from the walls themselves: the convex hull of the large wall
components (small specks are ignored). Cells outside it are never interior;
where the interior runs into the hull without a mapped wall (an exit, or a
low wall the lidar missed) the hull edge becomes a *virtual* wall: it blocks
travel and sight like a wall (the robot stays inside), but it is no target
unless ``outline_targets`` (an exit needs no looking at).
"""
import math
from collections import deque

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


def label(mask):
    """8-connected components: (labels with 0 = background, count)."""
    lab = np.zeros(mask.shape, dtype=np.int32)
    h, w = mask.shape
    n = 0
    for r0, c0 in np.argwhere(mask):
        if lab[r0, c0]:
            continue
        n += 1
        lab[r0, c0] = n
        q = deque([(r0, c0)])
        while q:
            r, c = q.popleft()
            for dr, dc in N8:
                rr, cc = r + dr, c + dc
                if 0 <= rr < h and 0 <= cc < w and mask[rr, cc] and not lab[rr, cc]:
                    lab[rr, cc] = n
                    q.append((rr, cc))
    return lab, n


def convex_hull(pts):
    """Monotone chain; pts (N, 2) -> hull vertices counter-clockwise."""
    pts = sorted(set(map(tuple, np.asarray(pts, dtype=float))))
    if len(pts) < 3:
        return np.array(pts)

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out
    lower, upper = half(pts), half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def inside_convex(xs, ys, hull):
    """Points (xs, ys) inside or on the convex polygon ``hull`` (ccw)."""
    ok = np.ones(np.shape(xs), dtype=bool)
    for (x0, y0), (x1, y1) in zip(hull, np.roll(hull, -1, axis=0)):
        ok &= (x1 - x0) * (ys - y0) - (y1 - y0) * (xs - x0) >= -1e-9
    return ok


def building_outline(occ, join_cells=3.0, min_frac=0.05, min_cells=8):
    """Grid mask of the building: convex hull (in cell units) of the wall
    components that hold at least ``min_frac`` of all wall cells (components
    are found after joining cells ``join_cells`` apart, so a wall the map broke
    into pieces stays one). Returns (mask, hull vertices in (col, row) units)."""
    if not occ.any():
        return np.ones_like(occ), None
    lab, n = label(dilate(occ, join_cells / 2.0))
    sizes = np.bincount(lab[occ], minlength=n + 1)
    keep = np.flatnonzero(sizes >= max(min_cells, min_frac * occ.sum()))
    walls = occ & np.isin(lab, keep[keep > 0])
    rr, cc = np.nonzero(walls)
    corners = np.concatenate([np.stack([cc + a, rr + b], axis=1)
                              for a in (0.0, 1.0) for b in (0.0, 1.0)])
    hull = convex_hull(corners)
    if len(hull) < 3:
        return np.ones_like(occ), None
    r, c = np.indices(occ.shape)
    return inside_convex(c + 0.5, r + 0.5, hull), hull


# ---------------------------------------------------------------- model
class WallModel:
    """Interior, wall surface cells and ray-cast visibility of one map."""

    def __init__(self, data, res, origin_xy, start_xy, *, occ_min=65, gap_close_m=0.0,
                 bounds=None, unknown_is_wall=True, outline=True, outline_join_m=0.15,
                 outline_min_frac=0.05, outline_targets=False):
        self.data = np.asarray(data, dtype=np.int16)
        self.res = float(res)
        self.ox, self.oy = float(origin_xy[0]), float(origin_xy[1])
        self.h, self.w = self.data.shape
        free = (self.data >= 0) & (self.data < occ_min)
        occ = self.data >= occ_min

        # ---- building: hull of the walls (and/or the bounds box)
        inside = np.ones_like(occ)
        self.hull = None
        if outline:
            inside, hull = building_outline(occ, outline_join_m / self.res, outline_min_frac)
            if hull is not None:
                self.hull = np.stack([self.ox + hull[:, 0] * self.res,
                                      self.oy + hull[:, 1] * self.res], axis=1)
        if bounds is not None:
            x0, y0, x1, y1 = bounds
            xs, ys = self.cell_centres()
            inside &= (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
        self.inside = inside
        # outside cells next to free inside cells: the building edge where no wall was mapped
        self.virtual = ~inside & touches(~inside, free & inside)
        self.free = free & inside
        self.occ = occ | self.virtual
        self.blocking = ~self.free          # rays stop at walls, unknown and outside cells
        self.clearance = distance_field(self.blocking, self.res)

        # ---- interior: free space inside the building, connected to the robot
        passable = self.free.copy()
        if gap_close_m > 0.0:
            # closing = dilate + erode: fills wall gaps narrower than ~2*gap_close_m
            r = gap_close_m / self.res
            passable &= ~erode(dilate(self.occ, r), r)
        seed = self.nearest(passable, start_xy, max_dist=0.5)
        if seed is None:
            raise ValueError(f'start {start_xy} is not near any free cell inside the building')
        self.interior = flood_fill(passable, seed)

        # ---- targets: wall faces towards the interior. A face is (wall cell,
        # side): a thin wall with rooms on both sides has two faces, and seeing
        # one side says nothing about a text on the other side.
        wall = self.occ | (self.data == UNKNOWN) if unknown_is_wall else self.occ.copy()
        if not outline_targets:
            wall &= ~self.virtual            # exits: closed for driving, nothing to look at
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
        self.target_virtual = self.virtual[self.target_rc[:, 0], self.target_rc[:, 1]] \
            if self.n_targets else np.zeros(0, dtype=bool)
        # point in the middle of the face edge (world x, y)
        side = np.array(FACES, dtype=float)[self.target_side] if self.n_targets \
            else np.zeros((0, 2))
        cx, cy = self.to_world(self.target_rc[:, 0], self.target_rc[:, 1])
        self.face_xy = np.stack([cx + 0.5 * self.res * side[:, 1],
                                 cy + 0.5 * self.res * side[:, 0]], axis=1)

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
