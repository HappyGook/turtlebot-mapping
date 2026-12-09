"""Viewpoint selection and ordering (pure numpy, no ROS).

* greedy_stops   - cost-weighted greedy set cover over stops (position + its headings)
* prune_stops    - drop stops the other stops can replace by turning a bit more
* merge_close_stops - replace two close stops by one position that sees both parts
* sweep_order    - order of the headings at one stop (least turning)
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
def greedy_stops(cover, wanted, stop_cost, view_cost, target_fraction, min_gain):
    """Choose stops (positions) and their headings: cost-weighted greedy set cover.

    cover      (P, K, T) bool: position x heading x wall face
    wanted     (T,) bool: faces that still have to be seen
    stop_cost  (P,) s: cost of stopping at a position (0 = already a stop)
    view_cost  s: cost of one more heading at a stop (turn + dwell)

    Each round evaluates every position with its best headings (each adds at
    least ``min_gain`` new faces and raises the faces per second of the stop)
    and takes the position with the most new faces per second. Choosing whole stops instead of single views keeps
    views at one place together: no second stop 15 cm next to the first.
    Returns ({position: [heading indices]}, faces covered by the choice).
    """
    P, K, T = cover.shape
    coverable = cover.any(axis=(0, 1)) & wanted
    need = target_fraction * coverable.sum()
    done = ~wanted                          # faces that need no view count as done
    got_total = 0
    cost = np.asarray(stop_cost, dtype=float).copy()
    chosen = {}
    while got_total < need:
        best_score, best = 0.0, None
        for i in range(P):
            new = cover[i] & ~done
            if new.any(axis=0).sum() / (cost[i] + view_cost) <= best_score:
                continue                    # upper bound: cannot beat the best
            # headings at this position: add the best one while it raises the
            # stop's faces per second (no 12 overlapping views at one spot)
            heads, got, score = [], np.zeros(T, dtype=bool), 0.0
            while True:
                gain = (new & ~got).sum(axis=1)
                k = int(np.argmax(gain))
                if gain[k] < min_gain:
                    break
                s_new = (got.sum() + gain[k]) / (cost[i] + view_cost * (len(heads) + 1))
                if heads and s_new <= score:
                    break
                heads.append(k)
                got |= new[k]
                score = s_new
            if not heads:
                continue
            if score > best_score:
                best_score, best = score, (i, heads, got)
        if best is None:
            break
        i, heads, got = best
        chosen.setdefault(i, []).extend(heads)
        done |= got
        got_total += int(got.sum())
        cost[i] = 0.0                       # more headings here later are cheap
    return chosen, done & wanted


def prune_stops(chosen, cover, wanted, stop_cost, view_cost, min_gain,
                positions=None, cover_near=None, near=0.0):
    """Remove stops whose faces the other stops can take over with extra headings.

    Greedy never revisits an early choice, so it can leave two stops 15 cm apart
    (bag search_1207: corner pocket). For each stop (cheapest to lose first):
    if the other chosen positions see everything only it sees, and the extra
    headings there cost less time than the stop, drop it. A stop closer than
    ``near`` to the one being removed may take over with ``cover_near``
    (e.g. nominal instead of robust visibility): two stops that close are
    worse than a slightly less robust view, which corrections / mop-up catch.
    """
    chosen = {i: list(ks) for i, ks in chosen.items()}

    def seen_by(sel):
        out = np.zeros(cover.shape[2], dtype=bool)
        for i, ks in sel.items():
            if ks:
                out |= cover[i, ks].any(axis=0)
        return out

    changed = True
    while changed and len(chosen) > 1:
        changed = False
        order = sorted(chosen, key=lambda i: len(chosen[i]))
        for i in order:
            others = {j: ks for j, ks in chosen.items() if j != i}
            need = seen_by({i: chosen[i]}) & ~seen_by(others) & wanted
            takeover = {j: cover_near[j] if cover_near is not None and positions is not None
                        and math.dist(positions[i], positions[j]) < near else cover[j]
                        for j in others}
            added = {}
            while need.sum() >= min_gain:
                best, best_gain = None, 0
                for j in others:
                    gain = (takeover[j] & need).sum(axis=1)
                    k = int(np.argmax(gain))
                    if gain[k] > best_gain and k not in others[j] + added.get(j, []):
                        best, best_gain = (j, k), int(gain[k])
                if best is None or best_gain < min_gain:
                    break
                j, k = best
                added.setdefault(j, []).append(k)
                need &= ~takeover[j][k]
            n_added = sum(len(v) for v in added.values())
            saving = stop_cost[i] + view_cost * len(chosen[i]) - view_cost * n_added
            if need.sum() < min_gain and saving > 0:
                del chosen[i]
                for j, ks in added.items():
                    chosen[j].extend(ks)
                changed = True
                break
    return chosen


def merge_close_stops(chosen, cover, wanted, stop_cost, view_cost, min_gain, positions, near):
    """Replace two chosen stops closer than ``near`` by ONE candidate position
    (any candidate near them) that sees what only those two see, if that is
    cheaper. Covers the case prune_stops cannot: each of the two sees faces the
    other cannot (e.g. a wall closer than d_min from one of them)."""
    chosen = {i: list(ks) for i, ks in chosen.items()}
    P = len(positions)

    def seen_by(sel):
        out = np.zeros(cover.shape[2], dtype=bool)
        for i, ks in sel.items():
            if ks:
                out |= cover[i, ks].any(axis=0)
        return out

    changed = True
    while changed:
        changed = False
        ids = list(chosen)
        pairs = [(a, b) for n, a in enumerate(ids) for b in ids[n + 1:]
                 if math.dist(positions[a], positions[b]) < near]
        for a, b in pairs:
            rest = {j: ks for j, ks in chosen.items() if j not in (a, b)}
            need = seen_by({a: chosen[a], b: chosen[b]}) & ~seen_by(rest) & wanted
            old_cost = (stop_cost[a] + stop_cost[b]
                        + view_cost * (len(chosen[a]) + len(chosen[b])))
            best = None
            for q in range(P):
                if min(math.dist(positions[q], positions[a]),
                       math.dist(positions[q], positions[b])) >= near:
                    continue
                heads, left = [], need.copy()
                while left.sum() >= min_gain:
                    gain = (cover[q] & left).sum(axis=1)
                    k = int(np.argmax(gain))
                    if gain[k] < min_gain:
                        break
                    heads.append(k)
                    left &= ~cover[q, k]
                cost = stop_cost[q] + view_cost * len(heads)
                if left.sum() < min_gain and cost < old_cost and (best is None or cost < best[0]):
                    best = (cost, q, heads)
            if best is not None:
                _, q, heads = best
                del chosen[a], chosen[b]
                chosen.setdefault(q, []).extend(k for k in heads if k not in chosen.get(q, []))
                changed = True
                break
    return chosen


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
