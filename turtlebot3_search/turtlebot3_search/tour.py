"""Ordering helpers (pure numpy, no ROS).

* sweep_order    - order of the headings at one stop (least turning)
* dijkstra       - geodesic (grid path) distances, the travel cost between stops
* order_path     - open TSP path with fixed start (and optional fixed end):
                   exact Held-Karp up to ``exact_max`` stops, else the better of
                   nearest neighbour and a given tour, each improved by 2-opt
"""
import heapq
import math

import numpy as np

SQRT2 = math.sqrt(2.0)
INF = float('inf')


def sweep_order(headings):
    """Indices of the headings of one stop in the order of least total turning:
    turn in one direction and leave out the largest angular gap."""
    if len(headings) <= 1:
        return list(range(len(headings)))
    idx = sorted(range(len(headings)), key=lambda i: headings[i] % (2 * math.pi))
    hs = [headings[i] % (2 * math.pi) for i in idx]
    gaps = [(hs[(i + 1) % len(hs)] - hs[i]) % (2 * math.pi) for i in range(len(hs))]
    start = (int(np.argmax(gaps)) + 1) % len(hs)
    return idx[start:] + idx[:start]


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


def order_path(D, start=0, end=None, exact_max=12, given=None):
    """Visit every node of the distance matrix D once, beginning at ``start``
    and (if given) finishing at ``end``. ``given``: a tour (all nodes, start
    first) to try as well. Returns the node order incl. start/end."""
    n = len(D)
    middle = [i for i in range(n) if i != start and i != end]
    if len(middle) <= exact_max:
        return _held_karp(D, start, end, middle)
    tails = [end] if end is not None else []
    tours = [_nearest_neighbour(D, start, middle) + tails]
    if given is not None:
        tours.append([start] + [i for i in given if i in set(middle)] + tails)
    tours = [_two_opt(D, t, fixed_end=end is not None) for t in tours]
    return min(tours, key=lambda t: path_cost(D, t))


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
