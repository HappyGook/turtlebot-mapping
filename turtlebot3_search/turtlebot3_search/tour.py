"""Viewpoint selection and ordering (pure numpy, no ROS).

* greedy_cover   - weighted greedy set cover: few views that see (almost) all wall cells
* group_stops    - views at the same position become one stop with in-place turns
* dijkstra       - geodesic (grid path) distances, the travel cost between stops
* order_path     - open TSP path with fixed start (and optional fixed end):
                   exact Held-Karp up to ``exact_max`` stops, else nearest neighbour + 2-opt
"""
import heapq
import math

import numpy as np

SQRT2 = math.sqrt(2.0)
INF = float('inf')


# ---------------------------------------------------------------- set cover
def greedy_cover(cover, pos_of, target_fraction, min_gain, same_stop_bonus=0.0):
    """Pick views (rows of the bool matrix ``cover``: views x targets).

    Each round picks the view with the most not-yet-covered targets. A view at a
    position that is already a stop gets ``same_stop_bonus`` more weight,
    because turning on the spot is much cheaper than driving to a new place.
    Stops at ``target_fraction`` of the coverable targets or when the best view
    adds fewer than ``min_gain`` cells.
    """
    coverable = cover.any(axis=0)
    need = target_fraction * coverable.sum()
    covered = np.zeros(cover.shape[1], dtype=bool)
    used_pos = np.zeros(int(pos_of.max()) + 1 if len(pos_of) else 0, dtype=bool)
    chosen = []
    while covered.sum() < need:
        gain = (cover & ~covered).sum(axis=1)
        score = gain * (1.0 + same_stop_bonus * used_pos[pos_of])
        best = int(np.argmax(score))
        if gain[best] < min_gain:
            break
        chosen.append(best)
        covered |= cover[best]
        used_pos[pos_of[best]] = True
    return chosen, covered, coverable


def sweep_order(headings):
    """Order the headings of one stop for the least total turning: turn in one
    direction and leave out the largest angular gap."""
    if len(headings) <= 1:
        return list(headings)
    hs = sorted(h % (2 * math.pi) for h in headings)
    gaps = [(hs[(i + 1) % len(hs)] - hs[i]) % (2 * math.pi) for i in range(len(hs))]
    start = (int(np.argmax(gaps)) + 1) % len(hs)
    return hs[start:] + hs[:start]


def turning(headings):
    return sum(abs(math.remainder(b - a, 2 * math.pi)) for a, b in zip(headings, headings[1:]))


# ---------------------------------------------------------------- distances
def dijkstra(passable, src_rc, res):
    """8-connected path length (m) from src to every cell; no corner cutting."""
    h, w = passable.shape
    dist = np.full((h, w), INF)
    dist[src_rc] = 0.0
    heap = [(0.0, src_rc[0], src_rc[1])]
    while heap:
        d, r, c = heapq.heappop(heap)
        if d > dist[r, c]:
            continue
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if not (dr or dc):
                    continue
                rr, cc = r + dr, c + dc
                if not (0 <= rr < h and 0 <= cc < w and passable[rr, cc]):
                    continue
                if dr and dc and not (passable[r, cc] and passable[rr, c]):
                    continue
                nd = d + res * (SQRT2 if dr and dc else 1.0)
                if nd < dist[rr, cc]:
                    dist[rr, cc] = nd
                    heapq.heappush(heap, (nd, rr, cc))
    return dist


# ---------------------------------------------------------------- ordering
def path_cost(D, order):
    return sum(D[a][b] for a, b in zip(order, order[1:]))


def order_path(D, start=0, end=None, exact_max=12):
    """Visit every node of the distance matrix D once, beginning at ``start``
    and (if given) finishing at ``end``. Returns the node order incl. start/end."""
    n = len(D)
    middle = [i for i in range(n) if i != start and i != end]
    if len(middle) <= exact_max:
        order = _held_karp(D, start, end, middle)
    else:
        order = _nearest_neighbour(D, start, middle)
        if end is not None:
            order.append(end)
        order = _two_opt(D, order, fixed_end=end is not None)
    return order


def _held_karp(D, start, end, nodes):
    """Exact shortest Hamiltonian path (bitmask DP, O(n^2 2^n))."""
    m = len(nodes)
    if m == 0:
        return [start] + ([end] if end is not None else [])
    full = (1 << m) - 1
    d = [[float(D[a][b]) for b in nodes] for a in nodes]     # plain lists: fast inner loop
    cost = [[INF] * m for _ in range(1 << m)]
    parent = [[-1] * m for _ in range(1 << m)]
    for j in range(m):
        cost[1 << j][j] = float(D[start][nodes[j]])
    for mask in range(1, full + 1):
        row = cost[mask]
        for j in range(m):
            cj = row[j]
            if cj == INF or not (mask >> j) & 1:
                continue
            dj = d[j]
            for k in range(m):
                if (mask >> k) & 1:
                    continue
                nm = mask | (1 << k)
                c = cj + dj[k]
                if c < cost[nm][k]:
                    cost[nm][k] = c
                    parent[nm][k] = j
    tail = [float(D[nodes[j]][end]) if end is not None else 0.0 for j in range(m)]
    last = min(range(m), key=lambda j: cost[full][j] + tail[j])
    seq, mask = [], full
    while last != -1:
        seq.append(nodes[last])
        prev = parent[mask][last]
        mask &= ~(1 << last)
        last = prev
    return [start] + seq[::-1] + ([end] if end is not None else [])


def _nearest_neighbour(D, start, nodes):
    order, left = [start], set(nodes)
    while left:
        nxt = min(left, key=lambda j: D[order[-1]][j])
        order.append(nxt)
        left.remove(nxt)
    return order


def _two_opt(D, order, fixed_end):
    """Reverse segments while that shortens the open path (start stays first)."""
    last = len(order) - (2 if fixed_end else 1)
    improved = True
    while improved:
        improved = False
        for i in range(1, last):
            for j in range(i + 1, last + 1):
                a, b = order[i - 1], order[i]
                c = order[j]
                d = order[j + 1] if j + 1 < len(order) else None
                before = D[a][b] + (D[c][d] if d is not None else 0.0)
                after = D[a][c] + (D[b][d] if d is not None else 0.0)
                if after < before - 1e-9:
                    order[i:j + 1] = order[i:j + 1][::-1]
                    improved = True
    return order
