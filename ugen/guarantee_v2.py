"""Guarantee with objects (spec Sections 7.2 to 7.6):
rebuild route -> separate -> (cleanup) -> lock -> snap keys/doors onto the route in order -> clear danger off the route
-> move chests off the route -> seal door bypasses (min vertex cut) -> validate -> repair if needed -> witness -> checker.
Every grid cell changed counts in guarantee_share; object edits are counted separately."""
import math, time
import numpy as np
import networkx as nx
from .voxels import AIR, SOLID, HORIZ
from .route import rebuild, separate, lock, repair
from .objects import Objects, World, shortest_path, reachable, door_necessary, keys_in_order
from . import checker


def overlaps_v2(path):
    """Conflict only between cells in one column with 1 <= |dz| <= 3 (same-cell revisits are consistent for the lock)."""
    cols = {}
    for z, y, x in path: cols.setdefault((y, x), set()).add(z)
    return any(1 <= abs(a - b) <= 3 for v in cols.values() for a in v for b in v)


def table_to_objects(T):
    o = Objects()
    for slot in range(4):
        if T[slot, 0] == 1: (o.keys if slot % 2 == 0 else o.doors).append(tuple(int(v) for v in T[slot, 1:4]))
    o.doors = o.doors[:len(o.keys)]; o.keys = o.keys[:len(o.doors)]
    for c in range(3):
        if T[4 + c, 0] == 1: o.chests.append(tuple(int(v) for v in T[4 + c, 1:4]))
    for h in range(4):
        if T[7 + h, 0] == 1: o.hazards.append(tuple(int(v) for v in T[7 + h, 1:6]))
    return o


def objects_to_table(o):
    T = np.full((11, 6), -1, np.int16); T[:, 0] = 0
    for i, k in enumerate(o.keys[:2]): T[2 * i] = (1, *k, -1, -1)
    for i, d in enumerate(o.doors[:2]): T[2 * i + 1] = (1, *d, -1, -1)
    for i, c in enumerate(o.chests[:3]): T[4 + i] = (1, *c, -1, -1)
    for i, h in enumerate(o.hazards[:4]): T[7 + i] = (1, *h)
    return T


def snap_pairs(path, o):
    """Place KEY_i and DOOR_i on route cells in order start < KEY1 < DOOR1 < KEY2 < DOOR2 < goal."""
    n = len(path); npairs = min(len(o.keys), len(o.doors))
    if npairs == 0 or n < 4 * npairs + 3: return [], [], 0
    keys, doors, moved, prev = [], [], 0, 0
    dist = lambda a, b: sum(abs(p - q) for p, q in zip(a, b))
    for i in range(npairs):
        slots_left = 2 * (npairs - i)
        lo, hi = prev + 1, n - 1 - slots_left
        if hi < lo: break
        kj = min(range(lo, hi + 1), key=lambda j: dist(path[j], o.keys[i]))
        lo2, hi2 = kj + 1, n - 1 - (slots_left - 1)
        if hi2 < lo2: break
        dj = min(range(lo2, hi2 + 1), key=lambda j: dist(path[j], o.doors[i]))
        if dj <= kj: dj = kj + math.ceil((hi2 - kj) / 2)
        moved += int(path[kj] != o.keys[i]) + int(path[dj] != o.doors[i])
        keys.append(path[kj]); doors.append(path[dj]); prev = dj
    return keys, doors, moved


def seal_door(g, o, s, t, i, route_cells, cap_near=1, cap_far=5, radius=6):
    """Min s-t vertex cut that removes every way around DOOR_i. Returns (new grid, sealed cells) or (None, [])."""
    w = World(g, o, solid_doors=(i,)); par, _ = w.bfs(s)
    if par is None or not any(c[:3] == tuple(t) for c in par): return g, []
    G = nx.DiGraph(); INF = float("inf"); d = o.doors[i]
    protected = set(route_cells) | {tuple(s), tuple(t)} | set(o.keys) | set(o.doors) | set(o.chests)
    cells = {c[:3] for c in par}
    for c in cells:
        cap = INF if c in protected else (cap_near if max(abs(c[0] - d[0]), abs(c[1] - d[1]), abs(c[2] - d[2])) <= radius else cap_far)
        G.add_edge((c, 0), (c, 1), capacity=cap)
    for st in par:
        for nb in w.moves(st):
            if nb[:3] in cells: G.add_edge((st[:3], 1), (nb[:3], 0), capacity=INF)
    try:
        val, (S, T) = nx.minimum_cut(G, (tuple(s), 1), (tuple(t), 0))
    except Exception:
        return None, []
    if val == INF: return None, []
    cut = [c for c in cells if (c, 0) in S and (c, 1) in T]
    g2 = g.copy()
    for z, y, x in cut: g2[z, y, x] = SOLID; g2[z + 1, y, x] = SOLID
    return g2, cut


def guarantee_v2(raw, wps, T_obj, D=32, cleanup_fn=None):
    t0 = time.perf_counter(); rec = {}
    o_in = table_to_objects(T_obj)
    path, exact = rebuild(wps, D); s, t = path[0], path[-1]; s, t, nudged = separate(s, t, D)
    if t != path[-1]: path = path + [t] if abs(t[2] - path[-1][2]) == 1 else rebuild([path[0], t], D)[0]
    rec.update(exact=bool(exact), nudged=bool(nudged), route_len=len(path), objects_in=dict(keys=len(o_in.keys), chests=len(o_in.chests), hazards=len(o_in.hazards)))
    W_raw = World(raw, o_in); par, hit = W_raw.bfs(s, t); rec["playable_before"] = hit is not None
    base = raw if cleanup_fn is None else cleanup_fn(raw, path)
    rec["cleanup_changed"] = int((base != raw).sum())
    repaired = False; doors_dropped = 0
    for attempt in range(2):
        if overlaps_v2(path) and attempt == 0:
            g2, rp = repair(base, s, t, D)
            if rp is not None: path = rp; repaired = True
        g = lock(base, path); route = set(path)
        o = Objects(); o.keys, o.doors, moved = snap_pairs(path, o_in)
        o.hazards = list(o_in.hazards); zone = o.hazard_cells(); o.hazard_off = zone & route; danger_moved = len(o.hazard_off)
        # chests: keep on a walkable floor cell off the route, else move to the nearest such cell, else drop
        R = reachable(g, o, s); taken = route | set(o.keys) | set(o.doors) | o.hazard_cells(); chest_moved = 0
        for c in o_in.chests:
            ok = lambda q: q in R and q not in taken and any((q[0], q[1] + dy, q[2] + dx) in R for dy, dx in HORIZ)
            if ok(c): o.chests.append(c); taken.add(c); continue
            cand = sorted((q for q in R if ok(q)), key=lambda q: sum(abs(a - b) for a, b in zip(q, c)))
            if cand: o.chests.append(cand[0]); taken.add(cand[0]); chest_moved += 1
            else: chest_moved += 1
        # seal bypasses around each door
        nec_before = [door_necessary(g, o, s, t, i) for i in range(len(o.doors))]
        sealed = 0
        for i in range(len(o.doors)):
            if door_necessary(g, o, s, t, i): continue
            g2, cut = seal_door(g, o, s, t, i, route)
            if g2 is not None and cut and shortest_path(g2, o, s, t) is not None and door_necessary(g2, o, s, t, i):
                g = g2; sealed += len(cut)
        # a door that no seal can make necessary is decoration: drop it with its key, re-check the rest, repeat
        while o.doors:
            un = [i for i in range(len(o.doors)) if not door_necessary(g, o, s, t, i)]
            if not un: break
            o.keys.pop(un[-1]); o.doors.pop(un[-1]); doors_dropped += 1
        # chests block their own cell, so one chest can wall off another (1-wide corridor), and sealing can cut one
        # off: with every chest in place, check each again; move a cut-off chest to the nearest cell that is reachable
        # and does not cut off any other chest, else drop it. Repeat until stable.
        for _ in range(4):
            R2 = reachable(g, o, s); nb = lambda q, R=None: any((q[0], q[1] + dy, q[2] + dx) in (R or R2) for dy, dx in HORIZ)
            bad = [c for c in o.chests if not nb(c)]
            if not bad: break
            for c in bad:
                o.chests.remove(c); chest_moved += 1
                R3 = reachable(g, o, s); busy = route | set(o.keys) | set(o.doors) | o.hazard_cells() | set(o.chests)
                for q in sorted((q for q in R3 if q not in busy and nb(q, R3)), key=lambda q: sum(abs(a - b) for a, b in zip(q, c)))[:20]:
                    o.chests.append(q); R4 = reachable(g, o, s)
                    if all(nb(x, R4) for x in o.chests) and t in R4: break
                    o.chests.pop()
        walk = shortest_path(g, o, s, t)
        if walk is not None: break
        g2, rp = repair(base, s, t, D)                          # fall back to a staircase route, then redo objects
        if rp is None: break
        path = rp; repaired = True
    nec_after = [door_necessary(g, o, s, t, i) for i in range(len(o.doors))]
    ok, why = (False, "no walk") if walk is None else checker.replay(g, s, t, walk, o.keys, o.doors, o.chests, o.hazard_cells())
    nopen = max(1, int((g == AIR).sum()))
    rec.update(repaired=repaired, playable_final=walk is not None, checker_ok=ok, checker_msg=why, start=tuple(map(int, s)),
               goal=tuple(map(int, t)), open_cells=nopen, guarantee_share=float((g != raw).sum() / nopen),
               cleanup_share=rec["cleanup_changed"] / nopen, seal_cells=sealed, seal_share=sealed / nopen,
               danger_moved=danger_moved, keys_moved=moved, doors_dropped=doors_dropped, chest_moved=chest_moved,
               door_necessary_before=nec_before, door_necessary_after=nec_after,
               keys_in_order=bool(walk is not None and keys_in_order(walk, o)), n_pairs=len(o.doors),
               witness_len=len(walk) if walk else 0, ms=1000 * (time.perf_counter() - t0))
    return g, o, rec, walk
