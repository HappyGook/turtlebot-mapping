"""Wall-by-wall view planning (pure numpy, no ROS).

Idea: walk along every wall and look at it piece by piece, standing
``standoff`` in front of it and facing it. No search over all positions and
headings, no detection logic:

  1. stand-off views: for every wall face, a few poses in front of it
     (straight in front at ``standoff``, then nearer/farther and from the side
     if that spot is not drivable). A face is a target only if such a pose
     exists: a wall is scanned from a side exactly when the robot can get there.
  2. walk order: faces of one wall surface are chained (neighbouring faces,
     same side), so the walk follows the wall around corners.
  3. selection, one of
     - cover (default): weighted greedy set cover over all stand-off views:
       take the view with the most unseen faces per second (a view costs
       ``view_cost_s``, a new stop ``stop_cost_s`` on top). Once a stop is
       chosen, views in every heading from exactly that spot are added, so
       further walls seen from there cost a turn instead of a new stop.
     - sweep: take the first face not seen yet (wall-walk order), choose the
       view in front of it that sees the longest stretch of the wall ahead,
       book what it sees, continue with the next unseen face.
  4. drop views the others make redundant, merge views at the same spot.
"""
import math
from dataclasses import dataclass

import numpy as np

from .visibility import WallModel


@dataclass
class Candidates:
    """Stand-off views: position, heading, and the faces each one sees."""
    xy: np.ndarray            # (C, 2)
    yaw: np.ndarray           # (C,)
    dist: np.ndarray          # (C,) distance to the face it was made for
    off: np.ndarray           # (C,) angle (rad) off the face normal
    robust: np.ndarray        # (C, T) seen even with pose / heading error
    nominal: np.ndarray       # (C, T) seen from the exact pose
    of_face: list             # per face: candidate indices made for it
    casts: dict = None        # ray fans per position (view_cover cache)
    keys: dict = None         # (row, col, heading bin) -> candidate index

    def add_headings(self, model, x, y, p, step_deg=5.0):
        """Views in every heading from exactly (x, y); returns their indices."""
        r, c = model.to_cell(x, y)
        new = []
        for k in range(int(round(360.0 / step_deg))):
            h = math.radians(k * step_deg)
            key = ('at', round(x, 3), round(y, 3), k)
            if key in self.keys:
                new.append(self.keys[key])
                continue
            nominal, robust = view_cover(model, x, y, h, p, self.casts)
            if not nominal.any():
                continue
            d = np.hypot(model.face_xy[nominal, 0] - x, model.face_xy[nominal, 1] - y)
            self.keys[key] = len(self.yaw)
            new.append(len(self.yaw))
            self.xy = np.vstack([self.xy, [[x, y]]])
            self.yaw = np.append(self.yaw, h)
            self.dist = np.append(self.dist, float(d.min()))
            self.off = np.append(self.off, 0.0)
            self.robust = np.vstack([self.robust, robust[None]])
            self.nominal = np.vstack([self.nominal, nominal[None]])
        return new


def make_candidates(model, standable, p):
    """Stand-off views for every face. ``standable(x, y)`` -> bool (drivable,
    reachable, not too close to a wall).

    Per face and per direction (normal, then rotated by ``side_angles_deg``),
    the drivable point closest to ``standoff`` along that direction."""
    T = model.n_targets
    dists = np.arange(p.d_min, p.view_range + 1e-6, model.res)
    dists = dists[np.argsort(np.abs(dists - p.standoff), kind='stable')]
    offs = [0.0] + [s * math.radians(a) for a in p.side_angles_deg for s in (1, -1)]
    keys, xy, yaw, dist, off = {}, [], [], [], []
    of_face = [[] for _ in range(T)]
    for f in range(T):
        fx, fy = model.face_xy[f]
        nx, ny = model.target_normal[f]
        for a in offs:
            dx = nx * math.cos(a) - ny * math.sin(a)
            dy = nx * math.sin(a) + ny * math.cos(a)
            for d in dists:
                x, y = fx + d * dx, fy + d * dy
                if not standable(x, y):
                    continue
                r, c = model.to_cell(x, y)
                cx, cy = model.to_world(r, c)              # snap: one cast per cell
                h = math.atan2(fy - cy, fx - cx)
                key = (r, c, int(round(math.degrees(h) / 5.0)) % 72)
                if key not in keys:
                    keys[key] = len(xy)
                    xy.append((cx, cy))
                    yaw.append(h)
                    dist.append(d)
                    off.append(abs(a))
                of_face[f].append(keys[key])
                break
    C = len(xy)
    robust = np.zeros((C, T), dtype=bool)
    nominal = np.zeros((C, T), dtype=bool)
    casts = {}
    for i, ((x, y), h) in enumerate(zip(xy, yaw)):
        nominal[i], robust[i] = view_cover(model, x, y, h, p, casts)
    return Candidates(np.array(xy).reshape(-1, 2), np.array(yaw), np.array(dist),
                      np.array(off), robust, nominal, of_face, casts, keys)


def view_cover(model, x, y, yaw, p, casts=None):
    """(nominal, robust) bool per face for one view.

    nominal: in the camera FOV from the exact pose (within ``view_range``).
    robust: also seen from 4 positions ``pos_margin`` off, with the FOV
    narrowed by ``yaw_margin_deg`` on both sides (Nav2 never stops exactly)."""
    T = model.n_targets
    casts = {} if casts is None else casts
    nominal = np.zeros(T, dtype=bool)
    robust = np.ones(T, dtype=bool)
    fov_r = max(1.0, p.fov_deg - 2.0 * p.yaw_margin_deg)
    m = p.pos_margin
    for n, (dx, dy) in enumerate([(0.0, 0.0), (m, 0.0), (-m, 0.0), (0.0, m), (0.0, -m)]):
        key = (round(x + dx, 3), round(y + dy, 3))
        if key not in casts:
            r, c = model.to_cell(*key)
            if not (0 <= r < model.h and 0 <= c < model.w) or not model.free[r, c]:
                casts[key] = None
            else:
                casts[key] = model.cast(key[0], key[1], p.d_min, p.view_range,
                                        p.max_incidence_deg)
        if casts[key] is None:
            continue                         # the robot cannot be there anyway
        ang, tgt = casts[key]
        if n == 0:
            nominal[WallModel.in_fov(ang, tgt, yaw, p.fov_deg)] = True
        seen = np.zeros(T, dtype=bool)
        seen[WallModel.in_fov(ang, tgt, yaw, fov_r)] = True
        robust &= seen
    return nominal, robust & nominal


# ---------------------------------------------------------------- walk order
def face_neighbours(model):
    """Per face: the faces next to it on the same wall surface (face points at
    most one diagonal cell apart, facing the same way; the two sides of a thin
    wall are 0.05 m apart but face opposite ways)."""
    T = model.n_targets
    if T == 0:
        return []
    P, N = model.face_xy, model.target_normal
    d = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    adj = (d <= 1.5 * model.res) & (N @ N.T > 0.0)
    np.fill_diagonal(adj, False)
    return [np.flatnonzero(row) for row in adj]


def wall_runs(nbrs, mask):
    """Connected runs of the faces in ``mask`` along the walls: list of index arrays."""
    left = set(np.flatnonzero(mask).tolist())
    runs = []
    while left:
        stack = [left.pop()]
        run = []
        while stack:
            f = stack.pop()
            run.append(f)
            for g in nbrs[f]:
                if g in left:
                    left.remove(g)
                    stack.append(g)
        runs.append(np.array(run, dtype=int))
    return runs


def wall_walk(model, start_xy=None):
    """Faces in the order of walking along the walls.

    Two faces are neighbours if their face points are at most one diagonal
    cell apart and they face the same way (the two sides of a thin wall are
    0.05 m apart but face opposite ways). Each chain starts at an end (or
    anywhere on a closed loop) and follows the nearest unvisited neighbour;
    chains are taken nearest-first from ``start_xy``."""
    T = model.n_targets
    if T == 0:
        return []
    P = model.face_xy
    d = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    nbrs = face_neighbours(model)
    deg = np.array([len(n) for n in nbrs])
    visited = np.zeros(T, dtype=bool)
    order = []
    pos = np.asarray(start_xy if start_xy is not None else P[0], dtype=float)
    while not visited.all():
        left = np.flatnonzero(~visited)
        # chain start: an end of a chain (fewest neighbours), nearest to where we are
        dist = np.hypot(P[left, 0] - pos[0], P[left, 1] - pos[1])
        ends = left[deg[left] <= 1]
        pool = ends if len(ends) else left
        pd = np.hypot(P[pool, 0] - pos[0], P[pool, 1] - pos[1])
        cur = int(pool[np.argmin(pd)]) if len(ends) else int(left[np.argmin(dist)])
        while True:
            visited[cur] = True
            order.append(cur)
            nxt = [j for j in nbrs[cur] if not visited[j]]
            if not nxt:
                break
            cur = min(nxt, key=lambda j: d[cur, j])
        pos = P[cur]
    return order


# ---------------------------------------------------------------- sweep
def sweep_views(model, cand, wanted, p, order, avoid=(), avoid_radius=0.15):
    """Views (candidate indices) that see the ``wanted`` faces, wall by wall.

    Returns (views, booked faces per view, faces no view can see)."""
    T = model.n_targets
    ok_c = np.ones(len(cand.yaw), dtype=bool)
    for ax, ay in avoid:                        # positions where Nav2 failed
        ok_c &= np.hypot(cand.xy[:, 0] - ax, cand.xy[:, 1] - ay) > avoid_radius
    pos_in_walk = np.full(T, -1)
    pos_in_walk[np.asarray(order, dtype=int)] = np.arange(len(order))
    window = max(3, int(math.ceil(2.0 * p.standoff * math.tan(math.radians(p.fov_deg) / 2.0)
                                  / model.res)) * 2)
    seen = ~wanted.copy()
    views, booked, blind = [], [], []
    for f in order:
        if seen[f]:
            continue
        # views made for this face first; else any view that sees it (corners,
        # walls whose own stand-off spot is blocked)
        own = [c for c in cand.of_face[f] if ok_c[c]]
        cs = ([c for c in own if cand.robust[c, f]]
              or [c for c in np.flatnonzero(cand.robust[:, f]) if ok_c[c]]
              or [c for c in own if cand.nominal[c, f]]
              or [c for c in np.flatnonzero(cand.nominal[:, f]) if ok_c[c]])
        if not cs:
            blind.append(f)
            seen[f] = True
            continue
        k = pos_in_walk[f]
        ahead = np.asarray(order[k:k + window], dtype=int)
        best, best_score = None, -math.inf
        for c in cs:
            got = cand.robust[c] & ~seen
            got[f] = True
            # the stretch of wall ahead counts most, the rest a little; prefer
            # looking straight at the wall from the stand-off distance
            # (1 point per cell off the stand-off, ~2 points for 45 deg from the side)
            score = (2.0 * got[ahead].sum() + 0.5 * got.sum()
                     - abs(cand.dist[c] - p.standoff) / model.res - 2.5 * cand.off[c])
            if score > best_score:
                best, best_score = c, score
        got = cand.robust[best] & ~seen
        got[f] = True
        seen |= got
        views.append(best)
        booked.append(np.flatnonzero(got & wanted))
    views, booked = prune_views(views, booked, cand, wanted)
    return views, booked, np.array(blind, dtype=int)


def cover_views(model, cand, wanted, p, avoid=(), avoid_radius=0.15):
    """Views (candidate indices) that see the ``wanted`` faces: weighted greedy
    set cover, gain = unseen faces seen robustly (if none is left for a face:
    nominally), cost = ``view_cost_s`` + ``stop_cost_s`` for a new stop.

    A chosen stop gets views in all headings from exactly its spot; other
    candidates closer than ``merge_radius`` to it are not used (they would be
    merged into the stop and taken from the wrong spot).

    Returns (views, booked faces per view, faces no view can see)."""
    def allowed():
        ok = np.ones(len(cand.yaw), dtype=bool)
        for ax, ay in avoid:                    # positions where Nav2 failed
            ok &= np.hypot(cand.xy[:, 0] - ax, cand.xy[:, 1] - ay) > avoid_radius
        return ok

    ok = allowed()
    need = wanted.copy()
    blind = np.flatnonzero(need & ~cand.nominal[ok].any(axis=0))
    need[blind] = False
    stops, at_stop = [], np.zeros(len(cand.yaw), dtype=bool)
    near = np.zeros(len(cand.yaw), dtype=bool)
    views, booked = [], []
    while need.any():
        gain = cand.robust[:, need].sum(axis=1).astype(float)
        src = cand.robust
        if not (gain[ok] > 0).any():
            src = cand.nominal                  # faces nobody sees with pose margins
            gain = src[:, need].sum(axis=1).astype(float)
        cost = p.view_cost_s + p.stop_cost_s * ~at_stop
        # tie-breaks: prefer the stand-off distance and looking straight at the wall
        score = gain / cost - 0.02 * np.abs(cand.dist - p.standoff) / model.res \
            - 0.05 * cand.off
        valid = ok & (gain > 0)
        if (valid & ~near).any():
            valid &= ~near
        score[~valid] = -np.inf
        b = int(np.argmax(score))
        if not np.isfinite(score[b]):
            break
        got = src[b] & need
        views.append(b)
        booked.append(np.flatnonzero(got))
        need &= ~got
        if not at_stop[b]:
            x, y = cand.xy[b]
            stops.append((x, y))
            n_old = len(cand.yaw)
            cand.add_headings(model, float(x), float(y), p)
            ok = np.concatenate([ok, allowed()[n_old:]])
            at_stop = np.concatenate([at_stop, np.zeros(len(cand.yaw) - n_old, dtype=bool)])
            near = np.concatenate([near, np.zeros(len(cand.yaw) - n_old, dtype=bool)])
            d = np.hypot(cand.xy[:, 0] - x, cand.xy[:, 1] - y)
            at_stop |= d < 1e-6
            near |= (d < p.merge_radius) & (d >= 1e-6)
    views, booked = prune_views(views, booked, cand, wanted)
    return views, booked, blind


def prune_views(views, booked, cand, wanted):
    """Drop views whose faces the other views all see as well (fewest own faces
    first). Only fully redundant views go: a lone face at a corner is still a
    place where a sheet could hang."""
    views, booked = list(views), [b.copy() for b in booked]
    changed = True
    while changed and len(views) > 1:
        changed = False
        for i in sorted(range(len(views)), key=lambda i: len(booked[i])):
            others = np.zeros(cand.robust.shape[1], dtype=bool)
            for j, c in enumerate(views):
                if j != i:
                    others |= cand.robust[c]
            own = np.zeros_like(others)
            own[booked[i]] = True
            if not (own & ~others & wanted).any():
                # hand the faces over to the views that see them
                for j, c in enumerate(views):
                    if j != i:
                        extra = own & cand.robust[c]
                        booked[j] = np.union1d(booked[j], np.flatnonzero(extra))
                        own &= ~extra
                del views[i], booked[i]
                changed = True
                break
    return views, booked
