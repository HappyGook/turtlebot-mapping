"""Search plan: which views to take, in which order (pure numpy, no ROS).

Pipeline:
  1. WallModel: building outline, interior, wall faces, inward normals
  2. stand-off views in front of every face (wallscan.make_candidates); a
     face nobody can stand in front of is not a target
  3. view selection (``selection``): greedy set cover that needs the fewest
     seconds (wallscan.cover_views, default) or a sweep along the walls, one
     view per stretch of wall (wallscan.sweep_views); views at the same spot
     become one stop with several headings
  4. geodesic distances between stops, shortest open path from the robot

The same selection re-plans during the run for faces that were missed (failed
stops, pose errors) and for the mop-up rounds at the end.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .tour import dijkstra, order_path, sweep_order, turning
from .visibility import WallModel, dilate, touches
from .wallscan import (cover_views, face_neighbours, make_candidates, sweep_views, wall_runs,
                       wall_walk)


@dataclass
class SearchParams:
    fov_deg: float = 66.0             # Pi Camera Module 3 standard lens (wide: 102)
    standoff: float = 0.30            # m: preferred distance in front of the wall
    d_min: float = 0.20               # m: closer than this a sheet does not fit into the image
    view_range: float = 0.70          # m: farther wall does not count as seen (readability)
    max_incidence_deg: float = 65.0   # 0 = looking straight at the wall
    side_angles_deg: tuple = (30.0, 50.0)   # try these angles off the normal if straight in front is blocked
    stand_clearance: float = 0.15     # m from a stand-off point to the nearest wall
    robot_radius: float = 0.11        # for travel distances
    occ_min: int = 65                 # map value >= this is a wall (as in the explorer)
    gap_close_m: float = 0.1          # seal wall gaps up to ~2x this when finding the interior
    outline: bool = True              # building = convex hull of the walls (see visibility.py)
    outline_join_m: float = 0.15      # wall pieces this close count as one wall for the outline
    outline_min_frac: float = 0.05    # wall components smaller than this share are specks
    outline_targets: bool = False     # hull edge without a mapped wall (exit) is a target too
    bounds: tuple = None              # optional [x_min, y_min, x_max, y_max] hard limit
    unknown_is_wall: bool = True      # unknown cells next to the interior are targets too
    coverage_target: float = 0.98
    min_gain_cells: int = 2           # a view must add at least this many faces (5 cm each)
    # robustness against pose errors (bag search_1207: 2-14 cm, up to 10 deg off)
    pos_margin: float = 0.05          # m: views must work this far off the planned position
    yaw_margin_deg: float = 8.0       # deg: ... and this far off the planned heading
    max_cost: int = 99                # Nav2 costmap (0..100) at/above: no stop (inscribed)
    merge_radius: float = 0.10        # m: views closer than this are one stop (turn on the spot)
    selection: str = 'cover'          # 'cover': greedy set cover (fewest seconds), 'sweep': wall walk
    view_cost_s: float = 3.5          # cover: time of one more view at a stop (turn + dwell)
    stop_cost_s: float = 6.0          # cover: extra time of a new stop (drive, settle, linger)
    exact_max: int = 10               # up to this many stops the order is exact (Held-Karp)
    # time estimate
    dwell_s: float = 3.0
    speed: float = 0.12               # m/s average Nav2 speed
    turn_speed: float = 0.8           # rad/s
    stop_overhead_s: float = 4.0      # accel/decel, goal checker settle, linger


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
    walk: list = field(default_factory=list)   # faces in wall-walk order
    cand: object = None               # wallscan.Candidates
    length_m: float = 0.0
    est_time_s: float = 0.0
    planned: np.ndarray = None        # bool per target: covered by the chosen views
    coverable: np.ndarray = None      # bool per target: some stand-off view sees it
    unreachable: list = field(default_factory=list)
    nbrs: list = None                 # per face: neighbouring faces on the same wall

    def summary(self):
        n = self.model.n_targets
        return (f'{len(self.stops)} stops, {sum(len(s.headings) for s in self.stops)} views, '
                f'path {self.length_m:.1f} m, est. {self.est_time_s / 60:.1f} min, '
                f'wall faces: {n} ({int(self.model.target_virtual.sum())} on the outline'
                + ('' if self.params.outline_targets else
                   f', {int(touches(self.model.virtual, self.model.interior).sum())} exit cells '
                   'not scanned') + '), '
                f'coverable {self.coverable.sum()}, planned {self.planned.sum()} '
                f'({100.0 * self.planned.sum() / max(1, self.coverable.sum()):.0f}% of coverable)')


def build_plan(data, res, origin_xy, start_xy, p: SearchParams, end_xy=None, costmap=None):
    """``costmap``: optional Nav2 global costmap as (data rows=y 0..100/-1, res, ox, oy)."""
    model = WallModel(data, res, origin_xy, start_xy, occ_min=p.occ_min,
                      gap_close_m=p.gap_close_m, bounds=p.bounds,
                      unknown_is_wall=p.unknown_is_wall, outline=p.outline,
                      outline_join_m=p.outline_join_m, outline_min_frac=p.outline_min_frac,
                      outline_targets=p.outline_targets)
    plan = Plan(model, p, [], travel_mask(model, start_xy, p.robot_radius), tuple(start_xy))
    start_cell = travel_cell(plan, start_xy)
    if start_cell is None:
        raise ValueError(f'start {start_xy} is not on a drivable cell')
    reach = dijkstra(plan.passable, start_cell, res)
    cost_at = _costmap_lookup(costmap)

    def standable(x, y):
        r, c = model.to_cell(x, y)
        if not (0 <= r < model.h and 0 <= c < model.w) or not model.interior[r, c] \
                or model.clearance[r, c] < p.stand_clearance or not math.isfinite(reach[r, c]):
            return False
        if cost_at is not None:
            m = p.pos_margin
            costs = [cost_at(x + dx, y + dy) for dx, dy in [(0, 0), (m, 0), (-m, 0), (0, m), (0, -m)]]
            if max((v for v in costs if v is not None), default=0) >= p.max_cost:
                return False                 # Nav2 would stop short (inscribed zone)
        return True

    plan.cand = make_candidates(model, standable, p)
    plan.coverable = plan.cand.nominal.any(axis=0)
    plan.walk = wall_walk(model, start_xy)
    plan.nbrs = face_neighbours(model)
    plan.stops = plan_stops(plan, plan.coverable.copy())
    plan.planned = np.zeros(model.n_targets, dtype=bool)
    for s in plan.stops:
        for v in s.views:
            plan.planned[v] = True
    plan.stops, plan.unreachable = order_stops(plan, start_xy, plan.stops, end_xy)
    plan.length_m, plan.est_time_s = estimate(plan, start_xy, plan.stops, end_xy)
    return plan


def plan_stops(plan, wanted, avoid=()):
    """Stops (in wall-walk order) whose views see the ``wanted`` faces;
    ``avoid``: positions (x, y) not to stand near (Nav2 failed there)."""
    c = plan.cand
    if plan.params.selection == 'sweep':
        views, booked, _ = sweep_views(plan.model, c, wanted, plan.params, plan.walk, avoid)
    else:
        views, booked, _ = cover_views(plan.model, c, wanted, plan.params, avoid)
    stops = []
    for v, faces in zip(views, booked):
        x, y = c.xy[v]
        for s in stops:
            if math.hypot(s.x - x, s.y - y) < plan.params.merge_radius:
                s.headings.append(float(c.yaw[v]))
                s.views.append(faces)
                break
        else:
            stops.append(Stop(float(x), float(y), [float(c.yaw[v])], [faces]))
    for s in stops:
        k = sweep_order(s.headings)
        s.headings, s.views = [s.headings[i] for i in k], [s.views[i] for i in k]
    return stops


def big_holes(plan, missing, hole_max_m, touching=None):
    """Faces of ``missing`` that lie in a run along the wall longer than
    ``hole_max_m``. A shorter run is a small hole between seen wall: a sheet
    hanging there is still mostly in view, and the detector stops the robot for
    a closer look by itself. ``touching``: only runs with a face in this mask."""
    out = np.zeros(plan.model.n_targets, dtype=bool)
    if hole_max_m <= 0.0:
        out[:] = missing if touching is None else missing & touching
        return out
    for run in wall_runs(plan.nbrs, missing):
        if len(run) * plan.model.res > hole_max_m + 1e-9 and \
                (touching is None or touching[run].any()):
            out[run] = True
    return out


def inspect_view(plan, point_xy, robot_xy, d_best=0.35, snap=0.3):
    """Close, head-on view of the wall near ``point_xy`` (a suspected text or
    colour field). Returns (x, y, yaw, face) or None if no wall face is within
    ``snap`` of the point or no stand-off view sees it."""
    m, c = plan.model, plan.cand
    if m.n_targets == 0 or c is None or len(c.yaw) == 0:
        return None
    d = np.hypot(m.face_xy[:, 0] - point_xy[0], m.face_xy[:, 1] - point_xy[1])
    face = int(np.argmin(d))
    if d[face] > snap:
        return None
    cs = np.flatnonzero(c.nominal[:, face])
    if len(cs) == 0:
        return None
    score = (np.hypot(c.xy[cs, 0] - robot_xy[0], c.xy[cs, 1] - robot_xy[1])
             + 2.0 * np.abs(c.dist[cs] - d_best) + 0.5 * c.off[cs])
    i = cs[int(np.argmin(score))]
    return float(c.xy[i, 0]), float(c.xy[i, 1]), float(c.yaw[i]), face


def line_clear(plan, a, b):
    """Straight segment a -> b stays on travel cells (robot fits everywhere on it)."""
    m = plan.model
    n = int(math.hypot(b[0] - a[0], b[1] - a[1]) / (0.5 * m.res)) + 2
    for f in np.linspace(0.0, 1.0, n):
        r, c = m.to_cell(a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))
        if not (0 <= r < m.h and 0 <= c < m.w and plan.passable[r, c]):
            return False
    return True


def via_points(plan, a, b, max_leg=1.5):
    """Intermediate goals for driving a -> b when b is not in straight view.

    Nav2's local controller (DWB) is drawn towards the goal itself: a goal
    close behind a wall makes it turn to the wall and stand still (bags
    search_1218_*: goals 0.8-1.1 m away behind a wall, path 1.7-2.3 m,
    up to 18 s standstill each, then stall + recovery). Along the shortest
    travel path from a to b, take the farthest path point still in straight
    view (``line_clear``), from there the next, ...; legs at most ``max_leg``.
    Returns [] if b is in view (or no path is known)."""
    if line_clear(plan, a, b):
        return []
    ca, cb = travel_cell(plan, a), travel_cell(plan, b)
    if ca is None or cb is None:
        return []
    m = plan.model
    dist = dijkstra(plan.passable, cb, m.res)
    if not math.isfinite(dist[ca]):
        return []
    path, cur = [ca], ca                     # steepest descent towards b
    while cur != cb:
        best = None
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r, c = cur[0] + dr, cur[1] + dc
                if (dr or dc) and 0 <= r < m.h and 0 <= c < m.w and \
                        (best is None or dist[r, c] < dist[best]):
                    best = (r, c)
        if best is None or dist[best] >= dist[cur]:
            break
        path.append(best)
        cur = best
    pts = [m.to_world(*rc) for rc in path]
    vias, i = [], 0
    r, c = m.to_cell(*a)
    # robot off the travel cells (pressed to a wall): plan from the nearest one
    here = a if 0 <= r < m.h and 0 <= c < m.w and plan.passable[r, c] else pts[0]
    while not line_clear(plan, here, b) or math.hypot(b[0] - here[0], b[1] - here[1]) > max_leg:
        j = i
        for k in range(i + 1, len(pts)):
            if math.hypot(pts[k][0] - here[0], pts[k][1] - here[1]) > max_leg:
                break
            if line_clear(plan, here, pts[k]):
                j = k
        if j == i:                           # no progress possible: let Nav2 do it
            break
        here, i = pts[j], j
        if not vias or math.hypot(here[0] - vias[-1][0], here[1] - vias[-1][1]) >= 0.15:
            vias.append(here)
    return vias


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
    """Order stops for the shortest path start -> stops -> (end). The given
    order (wall walk) is one of the starting tours, so the result is never
    longer than simply following the walls.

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
    order = order_path(sub, 0, len(idx) - 1 if end is not None else None, plan.params.exact_max,
                       given=list(range(len(idx))))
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
