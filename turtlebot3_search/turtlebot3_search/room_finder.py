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
  2. cast rays from inside the room in the four directions +u, -u, +t, -t up
     to the first wall. Every direction uses a bundle of parallel rays and
     takes the median distance, so one doorway / gap does not open the room.
  3. iterate: lateral rays at several depths, depth rays across the width,
     each time from the middle of the current box.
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
    max_range: float = 3.0        # m: no wall within this -> the room is open there
    bundle: int = 5               # parallel rays per direction (median of them counts)
    iterations: int = 3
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
    open_sides: list = field(default_factory=list)   # directions without a wall in max_range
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


def find_room(model, point_xy, robot_xy=None, p=RoomParams()):
    """Room rectangle around the plate reported at ``point_xy``. Returns a Room
    or None (point not near a wall and not in free space either)."""
    face = plate_face(model, point_xy, robot_xy, p)
    if face is None:
        # not at a wall: take the point itself as inside the room, map axes
        r, c = model.to_cell(*point_xy)
        if not (0 <= r < model.h and 0 <= c < model.w) or model.blocking[r, c]:
            return None
        g = wall_grid_angle(model)
        face = (tuple(point_xy), (math.cos(g), math.sin(g)))
    (px, py), u = face
    t = (-u[1], u[0])
    room = Room((px, py), u, t, 0.0, 0.0, 0.0, 0.0, (px, py), (px, py))
    eps = 0.75 * model.res               # start rays just off the wall surface

    def cast(starts, direction):
        """Median distance of a ray bundle (starts given as (a, b) in room coords)."""
        dx = direction[0] * u[0] + direction[1] * t[0]
        dy = direction[0] * u[1] + direction[1] * t[1]
        hits, walls = [], 0
        for a, b in starts:
            x, y = room.at(a, b)
            r, c = model.to_cell(x, y)
            if not (0 <= r < model.h and 0 <= c < model.w) or model.blocking[r, c]:
                continue                 # start inside a wall: no information
            dist, hit = ray(model, x, y, dx, dy, p.max_range)
            hits.append(dist)
            walls += hit
            rays.append(((x, y), (x + dist * dx, y + dist * dy)))
        if not hits:
            return 0.0, True
        return float(np.median(hits)), walls * 2 > len(hits)

    def spread(lo, hi, n):
        """n points across [lo, hi] without the ends (those are walls)."""
        return [lo + (hi - lo) * (k + 1) / (n + 1) for k in range(n)]

    n = max(1, p.bundle)
    # pass 0: depth straight out from the plate (narrow bundle around it)
    rays = []
    far, closed_far = cast([(eps, b) for b in np.linspace(-0.1, 0.1, n)], (1, 0))
    near, closed_near = 0.0, True
    far += eps
    left = right = 0.0
    closed_left = closed_right = True
    for _ in range(max(1, p.iterations)):
        rays = []
        # lateral: bundle across the depth, from the plate's line
        depths = spread(near, far, n)
        mid_b = 0.5 * (left + right)
        dl, closed_left = cast([(a, mid_b) for a in depths], (0, 1))
        dr, closed_right = cast([(a, mid_b) for a in depths], (0, -1))
        left, right = mid_b + dl, mid_b - dr
        # depth: bundle across the width, from the middle of the box
        widths = spread(right, left, n)
        mid_a = 0.5 * (near + far)
        df, closed_far = cast([(mid_a, b) for b in widths], (1, 0))
        dn, closed_near = cast([(mid_a, b) for b in widths], (-1, 0))
        far, near = mid_a + df, mid_a - dn

    room.near, room.far, room.right, room.left = near, far, right, left
    room.open_sides = [name for name, closed in (('far', closed_far), ('near', closed_near),
                                                 ('left', closed_left), ('right', closed_right))
                       if not closed]
    room.rays = rays
    room.centre = room.at(0.5 * (near + far), 0.5 * (left + right))
    room.goal = drivable_goal(model, room, p.min_clearance)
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
