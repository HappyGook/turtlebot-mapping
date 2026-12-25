"""Green room from a point on its wall (pure numpy, no ROS).

The recognition side reports where it saw the green plate: a point on a wall
or just in front of it. The room is found on the map from there:

  1. snap the point to the nearest wall face (WallModel targets). The face's
     inward normal ``u`` says on which side of the wall the room is; on a thin
     wall with rooms on both sides the side the robot can see from where it
     is (it saw the plate) wins. ``t`` is the direction along the wall. The
     rooms are boxes: normals within ``axis_snap_deg`` of the building's
     dominant wall directions are snapped to them (face normals are noisy,
     and at a corner or a diagonal hull edge they tilt).
  2. sample the map on a grid along ``u`` / ``t`` and score every rectangle that
     has the plate on its near side (``best_box``): share of its outline that is
     wall, minus the wall inside it. A doorway only costs its own width of
     outline, but a box reaching through it contains the wall pieces beside the
     door and loses. (Rays with a median distance went through any door wider
     than half the room: bag lab_run_21-12, goal in the doorway.)
  3. a side with hardly any wall is reported as open.
  4. the room is the rectangle u in [near, far], t in [right, left]; its
     centre, moved to the nearest cell with ``min_clearance`` to every wall,
     is the goal.
"""
import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class RoomParams:
    snap: float = 0.30            # m: wall face this close to the reported point
    normal_radius: float = 0.12   # m: faces this close to the snapped face average the normal
    axis_snap_deg: float = 25.0   # normal this close to a dominant wall direction -> snapped (0 = off)
    min_room: float = 0.4         # m: shortest room side
    max_room: float = 2.0         # m: longest room side
    wall_band: float = 0.10       # m: wall this far outside a side still belongs to it (tilt)
    inner_weight: float = 1.0     # penalty per wall cell inside, relative to a missing one
    min_clearance: float = 0.18   # m: goal at least this far from every wall


@dataclass
class Room:
    plate_xy: tuple               # snapped point on the wall surface
    u: tuple                      # unit vector into the room (away from the plate wall)
    t: tuple                      # unit vector along the plate wall
    near: float                   # extent along u (plate wall at about 0)
    far: float
    right: float                  # extent along t (negative)
    left: float
    centre: tuple                 # geometric centre of the rectangle
    goal: tuple                   # drivable point closest to the centre
    open_sides: list = field(default_factory=list)   # sides with hardly any wall
    rays: list = field(default_factory=list)         # ((x0, y0), (x1, y1)) for RViz

    def corners(self):
        """Rectangle corners (x, y), counter-clockwise."""
        return [self.at(a, b) for a, b in ((self.near, self.right), (self.far, self.right),
                                           (self.far, self.left), (self.near, self.left))]

    def at(self, a, b):
        """World point at a along u and b along t (from plate_xy)."""
        return (self.plate_xy[0] + a * self.u[0] + b * self.t[0],
                self.plate_xy[1] + a * self.u[1] + b * self.t[1])

    @property
    def size(self):
        return self.far - self.near, self.left - self.right


def ray(model, x, y, dx, dy, max_range):
    """Distance from (x, y) along (dx, dy) to the first blocking cell; max_range
    if none (bool second value: wall hit). Starting in a blocked cell: 0."""
    step = 0.25 * model.res
    for k in range(int(max_range / step) + 1):
        d = k * step
        r, c = model.to_cell(x + d * dx, y + d * dy)
        if not (0 <= r < model.h and 0 <= c < model.w) or model.blocking[r, c]:
            return d, True
    return max_range, False


def wall_grid_angle(model):
    """Dominant wall direction modulo 90 deg (rad), from the mapped (not
    virtual) wall faces: circular mean of 4 * normal angle."""
    n = model.target_normal[~model.target_virtual] if model.n_targets else np.zeros((0, 2))
    if len(n) == 0:
        return 0.0
    a = 4.0 * np.arctan2(n[:, 1], n[:, 0])
    return float(math.atan2(np.sin(a).sum(), np.cos(a).sum()) / 4.0)


def snap_axis(u, grid, max_deg):
    """Turn ``u`` onto the nearest of the four directions grid + k * 90 deg if
    it is within ``max_deg`` of it."""
    if max_deg <= 0:
        return u
    ang = math.atan2(u[1], u[0])
    axis = grid + round((ang - grid) / (math.pi / 2)) * (math.pi / 2)
    if abs(math.remainder(ang - axis, 2 * math.pi)) <= math.radians(max_deg):
        ang = axis
    return math.cos(ang), math.sin(ang)


def sees(model, a_xy, b_xy, tol):
    """Line of sight from a to b: nothing blocks it before ``tol`` short of b."""
    d = math.hypot(b_xy[0] - a_xy[0], b_xy[1] - a_xy[1])
    if d < 1e-6:
        return True
    hit, _ = ray(model, a_xy[0], a_xy[1], (b_xy[0] - a_xy[0]) / d, (b_xy[1] - a_xy[1]) / d, d)
    return hit >= d - tol


def plate_face(model, point_xy, robot_xy, p):
    """(face point, inward normal) of the wall the plate is on, or None."""
    if model.n_targets == 0:
        return None
    fx, fy = model.face_xy[:, 0], model.face_xy[:, 1]
    d = np.hypot(fx - point_xy[0], fy - point_xy[1])
    cand = d <= p.snap
    if not cand.any():
        return None
    if robot_xy is not None:
        # faces the robot can see from where it is (it saw the plate from there):
        # turned towards it and nothing in between
        n = model.target_normal
        facing = cand & ((robot_xy[0] - fx) * n[:, 0] + (robot_xy[1] - fy) * n[:, 1] > 0)
        for k in np.flatnonzero(facing):
            facing[k] = sees(model, robot_xy, (fx[k], fy[k]), 1.5 * model.res)
        if facing.any():
            cand = facing
    i = int(np.argmin(np.where(cand, d, np.inf)))
    # same side of a wall cell only: at corners / wall ends the faces of the
    # other wall would tilt the normal diagonally
    near = (np.hypot(fx - fx[i], fy - fy[i]) <= p.normal_radius) \
        & (model.target_side == model.target_side[i])
    u = model.target_normal[near].mean(axis=0)
    u = u / max(np.linalg.norm(u), 1e-9)
    u = snap_axis((float(u[0]), float(u[1])), wall_grid_angle(model), p.axis_snap_deg)
    return (float(fx[i]), float(fy[i])), u


NEAR_CELLS = 2      # the plate wall may be this many cells off the plate's own face


def best_box(model, room, near, p):
    """Best rectangle [near, far] x [right, left] (room coords, plate at (0, 0)):
    (score, near, far, right, left, {side: wall share}). All rectangles with
    sides of ``min_room``..``max_room`` are compared, in steps of one map cell."""
    res = model.res
    n, lo = int(round(p.max_room / res)), max(1, int(round(p.min_room / res)))
    w = max(1, int(round(p.wall_band / res)))
    # blocked[i, j]: cell i along u (0 = first one behind near), j along t; margin w around
    ia, jb = np.arange(-w, n + w), np.arange(-n - w, n + w)
    a, b = np.meshgrid((ia + 0.5) * res, (jb + 0.5) * res, indexing='ij')
    x, y = room.at(near + a, b)
    c = np.floor((x - model.ox) / res).astype(int)
    r = np.floor((y - model.oy) / res).astype(int)
    ok = (r >= 0) & (r < model.h) & (c >= 0) & (c < model.w)
    blocked = np.ones(ok.shape, dtype=bool)
    blocked[ok] = model.blocking[r[ok], c[ok]]

    def csum(m, axis):
        """Cumulative sum with a leading 0: sum over [k0, k1) = s[k1] - s[k0]."""
        z = np.zeros_like(np.take(m, [0], axis=axis), dtype=np.int32)
        return np.concatenate([z, np.cumsum(m, axis=axis, dtype=np.int32)], axis=axis)

    # wall within the band outside a line. Lines lie between cells: line k = before cell k
    beyond = csum(blocked, 0)                    # along u
    up = csum(beyond[w:] - beyond[:-w] > 0, 1)   # [line, j]: band at line .. line + w
    side = csum(blocked, 1)                      # along t
    band = csum(side[:, w:] - side[:, :-w] > 0, 0)
    inner = csum(csum(blocked, 0), 1)

    i1 = np.arange(lo, n + 1)[:, None, None]     # far line
    j0 = np.arange(-n, 1)[None, :, None]         # right line
    j1 = np.arange(0, n + 1)[None, None, :]      # left line
    depth, width = i1, j1 - j0
    valid = (width >= lo) & (width <= n)
    i0, k0, k1 = w, j0 + n + w, j1 + n + w       # indices into the arrays (margin)
    near_ = up[0, k1] - up[0, k0]
    far_ = up[i1 + w, k1] - up[i1 + w, k0]
    left_ = band[i1 + w, k1] - band[i0, k1]
    right_ = band[i1 + w, k0 - w] - band[i0, k0 - w]
    # wall inside, without the outermost ring of cells (rough or slightly tilted walls)
    in0, in1, jn0, jn1 = i0 + 1, i1 + w - 1, np.minimum(k0 + 1, n + w), np.maximum(k1 - 1, n + w)
    inside = inner[in1, jn1] - inner[in0, jn1] - inner[in1, jn0] + inner[in0, jn0]
    score = (near_ + far_ + left_ + right_ - p.inner_weight * inside) / (2.0 * (depth + width))
    score = np.where(valid, score, -np.inf)
    i, j, k = np.unravel_index(int(np.argmax(score)), score.shape)
    d, wd = i + lo, int(k + n - j)
    share = {'near': near_[0, j, k] / wd, 'far': far_[i, j, k] / wd,
             'left': left_[i, 0, k] / d, 'right': right_[i, j, 0] / d}
    return score[i, j, k], near, near + d * res, (j - n) * res, k * res, share


def find_room(model, point_xy, robot_xy=None, p=RoomParams()):
    """Room rectangle around the plate reported at ``point_xy``. Returns a Room
    or None (point not near a wall and not in free space either)."""
    face = plate_face(model, point_xy, robot_xy, p)
    on_wall = face is not None
    if face is None:
        # not at a wall: take the point itself as inside the room, map axes
        r, c = model.to_cell(*point_xy)
        if not (0 <= r < model.h and 0 <= c < model.w) or model.blocking[r, c]:
            return None
        g = wall_grid_angle(model)
        face = (tuple(point_xy), (math.cos(g), math.sin(g)))
    (px, py), u = face
    t = (-u[1], u[0])
    if not on_wall:
        # start at the wall behind the point
        back, _ = ray(model, px, py, -u[0], -u[1], p.max_room)
        px, py = px - back * u[0], py - back * u[1]
    room = Room((px, py), u, t, 0.0, 0.0, 0.0, 0.0, (px, py), (px, py))
    # the plate's face may be a bump or a dent in the wall: shift the near side by up to
    # NEAR_CELLS (smallest shift first, so it wins a tie)
    best = -math.inf
    for k in sorted(range(-NEAR_CELLS, NEAR_CELLS + 1), key=abs):
        score, near, far, right, left, sh = best_box(model, room, k * model.res, p)
        if score > best + 1e-9:
            best, box, share = score, (near, far, right, left), sh
    room.near, room.far, room.right, room.left = box
    room.open_sides = [name for name, s in share.items() if s < 0.15]
    room.centre = room.at(0.5 * (room.near + room.far), 0.5 * (room.left + room.right))
    room.goal = drivable_goal(model, room, p.min_clearance)
    a, b = 0.5 * (room.near + room.far), 0.5 * (room.left + room.right)
    room.rays = [(room.centre, room.at(*q)) for q in ((room.near, b), (room.far, b),
                                                      (a, room.left), (a, room.right))]
    return room


def drivable_goal(model, room, min_clearance):
    """Cell inside the room rectangle with ``min_clearance`` closest to its centre;
    if none, the cell with the most clearance in it; the centre if the room is empty."""
    xs, ys = model.cell_centres()
    a = (xs - room.plate_xy[0]) * room.u[0] + (ys - room.plate_xy[1]) * room.u[1]
    b = (xs - room.plate_xy[0]) * room.t[0] + (ys - room.plate_xy[1]) * room.t[1]
    inside = model.free & (a >= room.near) & (a <= room.far) \
        & (b >= room.right) & (b <= room.left)
    if not inside.any():
        return room.centre
    ok = inside & (model.clearance >= min_clearance)
    if ok.any():
        d = np.where(ok, np.hypot(xs - room.centre[0], ys - room.centre[1]), np.inf)
        r, c = np.unravel_index(int(np.argmin(d)), d.shape)
    else:
        r, c = np.unravel_index(int(np.argmax(np.where(inside, model.clearance, -1.0))),
                                inside.shape)
    return model.to_world(r, c)
