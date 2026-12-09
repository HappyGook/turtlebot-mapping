"""Search plan: which views to take, in which order (pure numpy, no ROS).

Pipeline (watchman-route / art-gallery style viewpoint planning):
  1. WallModel: interior, wall faces, inward normals
  2. candidate positions x ``n_headings`` headings, visibility by ray casting
     (range [d_min, d_max], max incidence angle, camera FOV). For planning a
     view only counts a face if it still sees it with the robot ``pos_margin``
     off in any direction and ``yaw_margin_deg`` off in heading: Nav2 never
     stops exactly on the goal (bag search_1207: 2-14 cm, up to 10 deg).
  3. cost-weighted greedy set cover over whole stops (position + headings);
     stops close to walls cost more, stops in Nav2's inscribed zone are not used
  4. geodesic distances between stops, shortest open path from the robot
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .tour import (dijkstra, greedy_stops, merge_close_stops, order_path, prune_stops,
                   sweep_order, turning)
from .visibility import WallModel, dilate


@dataclass
class SearchParams:
    fov_deg: float = 66.0             # Pi Camera Module 3 standard lens (wide: 102)
    d_min: float = 0.25               # closer than this a sheet does not fit into the image
    d_max: float = 1.2                # text still readable (calibrate!)
    max_incidence_deg: float = 65.0   # 0 = looking straight at the wall
    n_headings: int = 16              # 22.5 deg steps
    cand_spacing: float = 0.15        # m between candidate positions
    cand_clearance: float = 0.14      # m from candidate centre to the nearest wall/unknown
    robot_radius: float = 0.11        # for travel distances
    occ_min: int = 65                 # map value >= this is a wall (as in the explorer)
    gap_close_m: float = 0.1          # seal wall gaps up to ~2x this when finding the interior (corridors >= 0.3 m stay open)
    bounds: tuple = None              # optional [x_min, y_min, x_max, y_max] hard limit
    unknown_is_wall: bool = True      # unknown cells next to the interior are targets too
    coverage_target: float = 0.98
    min_gain_cells: int = 2
    # robustness against pose errors
    pos_margin: float = 0.07          # m: views must work this far off the planned position
    yaw_margin_deg: float = 10.0      # deg: ... and this far off the planned heading
    # stop selection costs (s)
    stop_cost_s: float = 10.0         # one more stop: brake, settle, accelerate
    tight_stop_cost_s: float = 15.0   # extra for a stop right next to a wall
    comfort_clearance: float = 0.25   # m: from here on a stop is not "tight" (no costmap)
    max_cost: int = 99                # Nav2 costmap (0..100) at/above: no stop (inscribed)
    merge_radius: float = 0.3         # m: a stop this close to another one is merged into it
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
    inspect: bool = False             # close look on request (/search/inspect)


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
    # candidate data, kept for re-planning during the run
    positions: list = field(default_factory=list)       # (x, y) per candidate
    headings: list = field(default_factory=list)        # yaw per heading index
    cover_robust: np.ndarray = None   # (P, K, T) seen with pose margins
    cover_nominal: np.ndarray = None  # (P, K, T) seen from the exact pose
    stop_cost: np.ndarray = None      # (P,) s

    def summary(self):
        n = self.model.n_targets
        return (f'{len(self.stops)} stops, {sum(len(s.headings) for s in self.stops)} views, '
                f'path {self.length_m:.1f} m, est. {self.est_time_s / 60:.1f} min, '
                f'wall faces: {n}, coverable {self.coverable.sum()}, '
                f'planned {self.planned.sum()} '
                f'({100.0 * self.planned.sum() / max(1, n):.0f}% of all)')


def build_plan(data, res, origin_xy, start_xy, p: SearchParams, end_xy=None, costmap=None):
    """``costmap``: optional Nav2 global costmap as (data rows=y 0..100/-1, res, ox, oy)."""
    model = WallModel(data, res, origin_xy, start_xy, occ_min=p.occ_min,
                      gap_close_m=p.gap_close_m, bounds=p.bounds,
                      unknown_is_wall=p.unknown_is_wall)
    plan = Plan(model, p, [], travel_mask(model, start_xy, p.robot_radius), tuple(start_xy))

    # ---- candidates: reachable, not in Nav2's inscribed zone (incl. pos_margin)
    start_cell = travel_cell(plan, start_xy)
    if start_cell is None:
        raise ValueError(f'start {start_xy} is not on a drivable cell')
    reach = dijkstra(plan.passable, start_cell, res)
    cost_at = _costmap_lookup(costmap)
    positions, stop_cost = [], []
    for rc in model.candidates(p.cand_clearance, p.cand_spacing):
        if not math.isfinite(reach[rc]):
            continue
        x, y = model.to_world(*rc)
        extra = _tightness(model, rc, x, y, p, cost_at)
        if extra is None:
            continue
        positions.append((x, y))
        stop_cost.append(p.stop_cost_s + extra)
    plan.positions, plan.stop_cost = positions, np.array(stop_cost)
    plan.headings = [2 * math.pi * k / p.n_headings for k in range(p.n_headings)]

    # ---- visibility of every (position, heading), nominal and with margins
    P, K, T = len(positions), p.n_headings, model.n_targets
    plan.cover_nominal = np.zeros((P, K, T), dtype=bool)
    plan.cover_robust = np.zeros((P, K, T), dtype=bool)
    for i, (x, y) in enumerate(positions):
        plan.cover_nominal[i], plan.cover_robust[i] = view_cover(model, x, y, plan.headings, p)
    plan.coverable = plan.cover_nominal.any(axis=(0, 1))

    stops = select_stops(plan, plan.coverable.copy())
    plan.planned = np.zeros(T, dtype=bool)
    for s in stops:
        for v in s.views:
            plan.planned[v] = True
    plan.stops, plan.unreachable = order_stops(plan, start_xy, stops, end_xy)
    plan.length_m, plan.est_time_s = estimate(plan, start_xy, plan.stops, end_xy)
    return plan


def view_cover(model, x, y, headings, p):
    """(nominal, robust) bool arrays (headings x faces) for a position.

    robust: seen from the position and from 4 positions ``pos_margin`` off,
    each with the FOV narrowed by ``yaw_margin_deg`` on both sides."""
    K, T = len(headings), model.n_targets
    nominal = np.zeros((K, T), dtype=bool)
    robust = np.ones((K, T), dtype=bool)
    m = p.pos_margin
    fov_r = max(1.0, p.fov_deg - 2.0 * p.yaw_margin_deg)
    for n, (dx, dy) in enumerate([(0.0, 0.0), (m, 0.0), (-m, 0.0), (0.0, m), (0.0, -m)]):
        r, c = model.to_cell(x + dx, y + dy)
        if not (0 <= r < model.h and 0 <= c < model.w) or not model.free[r, c]:
            continue                        # the robot cannot stand there anyway
        ang, tgt = model.cast(x + dx, y + dy, p.d_min, p.d_max, p.max_incidence_deg)
        for k, yaw in enumerate(headings):
            if n == 0:
                nominal[k, WallModel.in_fov(ang, tgt, yaw, p.fov_deg)] = True
            seen = np.zeros(T, dtype=bool)
            seen[WallModel.in_fov(ang, tgt, yaw, fov_r)] = True
            robust[k] &= seen
    return nominal, robust & nominal


def select_stops(plan, wanted):
    """Stops (unordered) that see the ``wanted`` faces: first with robust views,
    then nominal views for the faces that no robust view sees."""
    p = plan.params
    view_cost = p.dwell_s + (2.0 * math.pi / p.n_headings) / p.turn_speed
    cost = plan.stop_cost.copy()
    chosen, _ = greedy_stops(plan.cover_robust, wanted, cost, view_cost,
                             p.coverage_target, p.min_gain_cells)
    seen = np.zeros_like(wanted)
    for i, ks in chosen.items():
        seen |= plan.cover_nominal[i, ks].any(axis=0)
        cost[i] = 0.0
    rest, _ = greedy_stops(plan.cover_nominal, wanted & ~seen, cost, view_cost,
                           p.coverage_target, p.min_gain_cells)
    for i, ks in rest.items():
        chosen.setdefault(i, []).extend(k for k in ks if k not in chosen.get(i, []))
    # robust views where they exist, nominal ones for the rest of the faces
    combined = plan.cover_robust | (plan.cover_nominal & ~seen)
    chosen = prune_stops(chosen, combined, wanted, plan.stop_cost, view_cost, p.min_gain_cells,
                         plan.positions, plan.cover_nominal, p.merge_radius)
    chosen = merge_close_stops(chosen, plan.cover_nominal, wanted, plan.stop_cost, view_cost,
                               p.min_gain_cells, plan.positions, p.merge_radius)
    stops = []
    for i, ks in chosen.items():
        x, y = plan.positions[i]
        yaws = sweep_order([plan.headings[k] for k in ks])
        views = [np.flatnonzero(plan.cover_nominal[i, _heading_index(yw, plan.headings)])
                 for yw in yaws]
        stops.append(Stop(x, y, yaws, views))
    return stops


def correction_heading(model, x, y, missed, p, step_deg=5.0):
    """Heading from (x, y) that sees the most ``missed`` faces (bool per face),
    with a small FOV margin; (yaw, n) or (None, 0)."""
    ang, tgt = model.cast(x, y, p.d_min, p.d_max, p.max_incidence_deg)
    fov = max(1.0, p.fov_deg - p.yaw_margin_deg)
    best, best_n = None, 0
    for yaw in np.radians(np.arange(0.0, 360.0, step_deg)):
        n = int(missed[WallModel.in_fov(ang, tgt, yaw, fov)].sum())
        if n > best_n:
            best, best_n = float(yaw), n
    return best, best_n


def inspect_view(plan, point_xy, robot_xy, d_best=0.5, d_max=0.8, max_incidence_deg=45.0,
                 snap=0.3):
    """Close, head-on view of the wall near ``point_xy`` (a suspected text or
    colour field). Returns (x, y, yaw, face) or None if no wall face is within
    ``snap`` of the point or no candidate position sees it."""
    m = plan.model
    fx, fy = m.to_world(m.target_rc[:, 0], m.target_rc[:, 1])
    d = np.hypot(fx - point_xy[0], fy - point_xy[1])
    if m.n_targets == 0 or d.min() > snap:
        return None
    face = int(np.argmin(d))
    best, best_score = None, math.inf
    for x, y in plan.positions:
        dist = math.hypot(fx[face] - x, fy[face] - y)
        if dist > d_max or dist < plan.params.d_min:
            continue
        ang, tgt = m.cast(x, y, plan.params.d_min, d_max, max_incidence_deg)
        if face not in tgt:
            continue
        score = math.hypot(x - robot_xy[0], y - robot_xy[1]) + 2.0 * abs(dist - d_best)
        if score < best_score:
            best_score = score
            best = (x, y, math.atan2(fy[face] - y, fx[face] - x), face)
    return best


def _costmap_lookup(costmap):
    """costmap tuple -> function (x, y) -> cost 0..100 (unknown/outside: None)."""
    if costmap is None:
        return None
    data, res, ox, oy = costmap
    h, w = data.shape

    def at(x, y):
        r, c = int(math.floor((y - oy) / res)), int(math.floor((x - ox) / res))
        if not (0 <= r < h and 0 <= c < w) or data[r, c] < 0:
            return None
        return int(data[r, c])
    return at


def _tightness(model, rc, x, y, p, cost_at):
    """Extra stop cost (s) for a candidate close to walls, None = not allowed.

    With the Nav2 costmap: worst cost within pos_margin; at/above max_cost Nav2
    would stop short of the goal (bag search_1207, stop 2: 14 cm short).
    Without: from the map clearance."""
    if cost_at is not None:
        m = p.pos_margin
        costs = [cost_at(x + dx, y + dy) for dx, dy in
                 [(0, 0), (m, 0), (-m, 0), (0, m), (0, -m)]]
        costs = [c for c in costs if c is not None]
        if not costs:
            return 0.0
        worst = max(costs)
        if worst >= p.max_cost:
            return None
        return p.tight_stop_cost_s * min(1.0, max(0.0, (worst - 50.0) / (p.max_cost - 50.0)))
    span = max(1e-6, p.comfort_clearance - p.cand_clearance)
    return p.tight_stop_cost_s * min(1.0, max(0.0, (p.comfort_clearance
                                                     - model.clearance[rc]) / span))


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
