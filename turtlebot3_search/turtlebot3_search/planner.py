"""Search plan: which views to take, in which order (pure numpy, no ROS).

Pipeline (watchman-route / art-gallery style viewpoint planning):
  1. WallModel: interior, wall surface cells, inward normals
  2. candidate positions x ``n_headings`` headings, visibility by ray casting
     (range [d_min, d_max], max incidence angle, camera FOV)
  3. greedy set cover -> few views covering ``coverage_target`` of the walls
  4. views at one position -> one stop (in-place turns, least turning order)
  5. geodesic distances between stops, shortest open path from the robot
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .tour import dijkstra, greedy_cover, order_path, sweep_order, turning
from .visibility import WallModel, dilate


@dataclass
class SearchParams:
    fov_deg: float = 66.0             # Pi Camera Module 3 standard lens (wide: 102)
    d_min: float = 0.25               # closer than this a sheet does not fit into the image
    d_max: float = 1.2                # text still readable (calibrate!)
    max_incidence_deg: float = 65.0   # 0 = looking straight at the wall
    n_headings: int = 12
    cand_spacing: float = 0.15        # m between candidate positions
    cand_clearance: float = 0.14      # m from candidate centre to the nearest wall/unknown
    robot_radius: float = 0.11        # for travel distances
    occ_min: int = 65                 # map value >= this is a wall (as in the explorer)
    gap_close_m: float = 0.1          # seal wall gaps up to ~2x this when finding the interior (corridors >= 0.3 m stay open)
    bounds: tuple = None              # optional [x_min, y_min, x_max, y_max] hard limit
    unknown_is_wall: bool = True      # unknown cells next to the interior are targets too
    coverage_target: float = 0.98
    min_gain_cells: int = 2
    same_stop_bonus: float = 0.3
    exact_max: int = 12               # up to this many stops the order is exact (Held-Karp)
    # time estimate
    dwell_s: float = 3.0
    speed: float = 0.12               # m/s average Nav2 speed
    turn_speed: float = 0.8           # rad/s
    stop_overhead_s: float = 3.0      # accel/decel, goal checker settle


@dataclass
class Stop:
    x: float
    y: float
    headings: list                    # yaws in the order they are taken
    views: list                       # per heading: target indices planned to be seen


@dataclass
class Plan:
    model: WallModel
    params: SearchParams
    stops: list                       # in tour order
    passable: np.ndarray              # cells used for travel distances
    start_xy: tuple
    length_m: float = 0.0
    est_time_s: float = 0.0
    planned: np.ndarray = None        # bool per target: covered by the chosen views
    coverable: np.ndarray = None      # bool per target: visible from some candidate
    unreachable: list = field(default_factory=list)

    def summary(self):
        n = self.model.n_targets
        return (f'{len(self.stops)} stops, {sum(len(s.headings) for s in self.stops)} views, '
                f'path {self.length_m:.1f} m, est. {self.est_time_s / 60:.1f} min, '
                f'wall faces: {n}, coverable {self.coverable.sum()}, '
                f'planned {self.planned.sum()} '
                f'({100.0 * self.planned.sum() / max(1, n):.0f}% of all)')


def build_plan(data, res, origin_xy, start_xy, p: SearchParams, end_xy=None):
    model = WallModel(data, res, origin_xy, start_xy, occ_min=p.occ_min,
                      gap_close_m=p.gap_close_m, bounds=p.bounds,
                      unknown_is_wall=p.unknown_is_wall)

    plan = Plan(model, p, [], travel_mask(model, start_xy, p.robot_radius), tuple(start_xy))

    # ---- visibility of every reachable (position, heading)
    start_cell = travel_cell(plan, start_xy)
    if start_cell is None:
        raise ValueError(f'start {start_xy} is not on a drivable cell')
    reach = dijkstra(plan.passable, start_cell, res)
    positions = [rc for rc in model.candidates(p.cand_clearance, p.cand_spacing)
                 if math.isfinite(reach[rc])]
    headings = [2 * math.pi * k / p.n_headings for k in range(p.n_headings)]
    cover = np.zeros((len(positions) * p.n_headings, model.n_targets), dtype=bool)
    for i, (r, c) in enumerate(positions):
        x, y = model.to_world(r, c)
        ang, tgt = model.cast(x, y, p.d_min, p.d_max, p.max_incidence_deg)
        for k, yaw in enumerate(headings):
            cover[i * p.n_headings + k, WallModel.in_fov(ang, tgt, yaw, p.fov_deg)] = True
    pos_of = np.repeat(np.arange(len(positions)), p.n_headings)

    # ---- set cover
    chosen, planned, coverable = greedy_cover(cover, pos_of, p.coverage_target,
                                              p.min_gain_cells, p.same_stop_bonus)
    by_pos = {}
    for v in chosen:
        by_pos.setdefault(int(pos_of[v]), []).append(v % p.n_headings)
    stops = []
    for i, ks in by_pos.items():
        x, y = model.to_world(*positions[i])
        yaws = sweep_order([headings[k] for k in ks])
        views = [np.flatnonzero(cover[i * p.n_headings + _heading_index(y_, headings)])
                 for y_ in yaws]
        stops.append(Stop(x, y, yaws, views))

    plan.planned, plan.coverable = planned, coverable
    plan.stops, plan.unreachable = order_stops(plan, start_xy, stops, end_xy)
    plan.length_m, plan.est_time_s = estimate(plan, start_xy, plan.stops, end_xy)
    return plan


def _heading_index(yaw, headings):
    return int(np.argmin([abs(math.remainder(yaw - h, 2 * math.pi)) for h in headings]))


def travel_mask(model, start_xy, robot_radius):
    """Cells the robot centre may use (interior, clear of walls); the start
    area is always allowed so a robot standing close to a wall can leave."""
    ok = model.interior & (model.clearance >= robot_radius)
    seed = np.zeros_like(ok)
    r, c = model.to_cell(*start_xy)
    if 0 <= r < model.h and 0 <= c < model.w:
        seed[r, c] = True
    ok |= dilate(seed, robot_radius / model.res + 1) & model.free
    return ok


def travel_cell(plan, xy):
    """Nearest travel cell to xy."""
    m = plan.model
    r, c = m.to_cell(*xy)
    if 0 <= r < m.h and 0 <= c < m.w and plan.passable[r, c]:
        return r, c
    return m.nearest(plan.passable, xy, max_dist=0.5)


def order_stops(plan, start_xy, stops, end_xy=None):
    """Order stops for the shortest path start -> stops -> (end).

    Returns (ordered stops, unreachable stops)."""
    if not stops:
        return [], []
    pts = [start_xy] + [(s.x, s.y) for s in stops] + ([end_xy] if end_xy is not None else [])
    cells = [travel_cell(plan, xy) for xy in pts]
    if cells[0] is None:
        return stops, []                      # robot off the map: keep the given order
    fields = [dijkstra(plan.passable, cl, plan.model.res) if cl is not None else None
              for cl in cells]
    D = np.full((len(pts), len(pts)), math.inf)
    for i, f in enumerate(fields):
        for j, cl in enumerate(cells):
            if f is not None and cl is not None:
                D[i, j] = f[cl]

    reach = [j for j in range(1, len(stops) + 1) if math.isfinite(D[0, j])]
    unreachable = [stops[j - 1] for j in range(1, len(stops) + 1) if j not in reach]
    end = len(pts) - 1 if end_xy is not None and math.isfinite(D[0, -1]) else None
    idx = [0] + reach + ([end] if end is not None else [])
    sub = D[np.ix_(idx, idx)]
    order = order_path(sub, 0, len(idx) - 1 if end is not None else None, plan.params.exact_max)
    ordered = [stops[idx[k] - 1] for k in order if 0 < idx[k] <= len(stops)]
    return ordered, unreachable


def estimate(plan, start_xy, stops, end_xy=None):
    """(path length m, time s) for driving the stops in the given order."""
    p = plan.params
    pts = [start_xy] + [(s.x, s.y) for s in stops] + ([end_xy] if end_xy is not None else [])
    length = 0.0
    for a, b in zip(pts, pts[1:]):
        ca, cb = travel_cell(plan, a), travel_cell(plan, b)
        if ca is None or cb is None:
            length += math.hypot(b[0] - a[0], b[1] - a[1])
            continue
        d = dijkstra(plan.passable, ca, plan.model.res)[cb]
        length += d if math.isfinite(d) else math.hypot(b[0] - a[0], b[1] - a[1])
    n_views = sum(len(s.headings) for s in stops)
    turn = sum(turning(s.headings) for s in stops)
    t = length / p.speed + n_views * p.dwell_s + turn / p.turn_speed \
        + len(stops) * p.stop_overhead_s
    return length, t


def room_center(model, passable, box):
    """Stop pose inside the room box (x_min, y_min, x_max, y_max).

    Among travel cells in the box, take those with at least 80% of the best
    clearance (the open middle of the room) and pick the one closest to the
    box centre. Returns (x, y) or None."""
    x0, y0, x1, y1 = box
    xs, ys = model.cell_centres()
    inside = passable & (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
    if not inside.any():
        return None
    clr = np.where(inside, model.clearance, -1.0)
    good = inside & (clr >= 0.8 * clr.max())
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    d = np.where(good, np.hypot(xs - cx, ys - cy), np.inf)
    r, c = np.unravel_index(int(np.argmin(d)), d.shape)
    return model.to_world(r, c)
