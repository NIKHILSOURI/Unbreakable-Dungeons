"""Generator v2 (spec Section 3.2): 2 or 3 floors, one 1-wide straight staircase between consecutive floors in a random
direction, 2 to 5 rooms per floor, L-shaped corridors, 0 to 2 key/door pairs at chokepoints, chests, fire and poison.
Every kept level is playable with keys, every door is necessary, hazards and chests never touch the shortest walk."""
import numpy as np
from .voxels import AIR, SOLID, STAIR, HORIZ
from .objects import Objects, World, shortest_path, playable, reachable, door_necessary, SIZES, FIRE, POISON

DIRS = ((0, 1), (0, -1), (1, 0), (-1, 0))


def _room_around(rng, y, x, D):
    h, w = int(rng.integers(3, 7)), int(rng.integers(3, 7))
    ry = int(np.clip(y - rng.integers(0, h), 1, D - 1 - h)); rx = int(np.clip(x - rng.integers(0, w), 1, D - 1 - w))
    return (ry, rx, h, w)


def structure(rng, D=32):
    F = int(rng.choice([2, 3])); floors = [1, 17] if F == 2 else [1, 11, 21]
    g = np.full((D, D, D), SOLID, np.int8); rooms = {f: [] for f in floors}; stairs = []; cols = set()
    for a, b in zip(floors[:-1], floors[1:]):
        h = b - a
        for _ in range(200):
            dy, dx = DIRS[int(rng.integers(4))]
            ys = int(rng.integers(2, D - 2)); xs = int(rng.integers(2, D - 2))
            cells = [(ys + i * dy, xs + i * dx) for i in range(h)]
            lo = (ys - dy, xs - dx); hi = (ys + h * dy, xs + h * dx)
            if all(2 <= p <= D - 3 for c in cells + [lo, hi] for p in c) and not (set(cells) & cols): break
        else:
            return None
        cols |= set(cells); stairs.append((a, cells))
        rooms[a].append(_room_around(rng, *lo, D)); rooms[b].insert(0, _room_around(rng, *hi, D))
    for f in floors:
        for _ in range(int(rng.integers(1, 5))):
            hh, ww = int(rng.integers(3, 9)), int(rng.integers(3, 9))
            rooms[f].append((int(rng.integers(1, D - hh)), int(rng.integers(1, D - ww)), hh, ww))
    for f, rs in rooms.items():
        for (ry, rx, hh, ww) in rs: g[f:f + 3, ry:ry + hh, rx:rx + ww] = AIR
        cy = [r[0] + r[2] // 2 for r in rs]; cx = [r[1] + r[3] // 2 for r in rs]
        for i in range(1, len(rs)):
            ya, yb = sorted((cy[i - 1], cy[i])); xa, xb = sorted((cx[i - 1], cx[i]))
            g[f:f + 2, cy[i - 1], xa:xb + 1] = AIR; g[f:f + 2, ya:yb + 1, cx[i]] = AIR
    for a, cells in stairs:
        for i, (y, x) in enumerate(cells):
            z = a + i; g[z, y, x] = STAIR; g[z + 1:min(D, z + 4), y, x] = AIR
    return g, floors, rooms


def _room_cells(g, f, room, w):
    ry, rx, hh, ww = room
    return [(f, y, x) for y in range(ry, ry + hh) for x in range(rx, rx + ww) if w.walkable((f, y, x), 0)]


def make_dungeon_v2(rng, D=32, pairs_p=(0.3, 0.4, 0.3), max_chests=3, max_hazards=4):
    st = structure(rng, D)
    if st is None: return None
    g, floors, rooms = st; w0 = World(g)
    first = [c for r in rooms[floors[0]] for c in _room_cells(g, floors[0], r, w0)]
    last_rooms = rooms[floors[-1]][1:] or rooms[floors[-1]]
    last = [c for r in last_rooms for c in _room_cells(g, floors[-1], r, w0)]
    if not first or not last: return None
    allroom = [c for f in floors for r in rooms[f] for c in _room_cells(g, f, r, w0)]
    return place_objects(rng, g, first, last, allroom, len(floors), D, pairs_p, max_chests, max_hazards)


def place_objects(rng, g, first, last, allroom, nfloors, D=32, pairs_p=(0.3, 0.4, 0.3), max_chests=3, max_hazards=4, min_path=20):
    """Start in `first`, goal in `last`, keys/doors at chokepoints of the shortest walk, chests and hazards on `allroom`
    cells (shared by every environment generator; same random draws as before the split)."""
    s = first[int(rng.integers(len(first)))]; t = last[int(rng.integers(len(last)))]
    obj = Objects(); path = shortest_path(g, obj, s, t)
    if path is None or len(path) < min_path: return None
    # ---- keys and doors at chokepoints of the shortest walk ----
    npairs = int(rng.choice(3, p=pairs_p)); doors = []
    if npairs:
        cand = list(range(4, len(path) - 4)); rng.shuffle(cand); tested = 0
        for idx in cand:
            c = path[idx]
            if tested >= 25 or len(doors) >= npairs: break
            if g[c[0] - 1, c[1], c[2]] == STAIR and g[c[0], c[1], c[2]] != AIR: continue
            tested += 1
            if t not in reachable(g, Objects(doors=[c]), s, solid_doors=(0,)): doors.append((idx, c))
        doors = sorted(doors)[:npairs]
        if len(doors) == 2 and doors[1][0] - doors[0][0] < 3: doors = doors[:1]
    for i, (idx, d) in enumerate(doors):
        cur = Objects(keys=list(obj.keys), doors=[dd for _, dd in doors])
        before = reachable(g, cur, s, solid_doors=tuple(range(i, len(doors))))
        if i > 0:
            prev = reachable(g, cur, s, solid_doors=tuple(range(i - 1, len(doors))))
            fresh = before - prev
            if fresh: before = fresh
        occ = {tuple(s), t} | {dd for _, dd in doors} | {(dd[0] + 1, dd[1], dd[2]) for _, dd in doors} | set(obj.keys)
        opts = sorted(c for c in before if c not in occ)
        if not opts: return None
        obj.keys.append(opts[int(rng.integers(len(opts)))])
    obj.doors = [d for _, d in doors]
    if not playable(g, obj, s, t): return None
    for i in range(len(obj.doors)):
        if not door_necessary(g, obj, s, t, i): return None
    walk = shortest_path(g, obj, s, t); on_walk = set(walk)
    # ---- chests: room floor cells next to a wall, off the walk, reachable ----
    def by_wall(c):
        z, y, x = c
        return any(0 <= y + dy < D and 0 <= x + dx < D and g[z, y + dy, x + dx] != AIR for dy, dx in HORIZ)
    taken = on_walk | set(obj.keys) | set(obj.doors)
    ch = [c for c in allroom if by_wall(c) and c not in taken]
    for _ in range(int(rng.integers(0, max_chests + 1))):
        if not ch: break
        c = ch[int(rng.integers(len(ch)))]; trial = obj.copy(); trial.chests.append(c)
        if playable(g, trial, s, t) and chest_reachable(g, trial, s, c):
            obj = trial; taken.add(c); ch = [x for x in ch if x != c]
    # ---- hazards: s x s feet-level zones, never on the walk; level stays playable, doors stay necessary ----
    for _ in range(int(rng.integers(0, max_hazards + 1))):
        for _try in range(20):
            c = allroom[int(rng.integers(len(allroom)))]; sz = int(rng.choice(SIZES)); typ = int(rng.integers(2))
            zone = {(c[0], c[1] + dy, c[2] + dx) for dy in range(sz) for dx in range(sz)}
            if zone & on_walk or zone & taken: continue
            trial = obj.copy(); trial.hazards.append((c[0], c[1], c[2], sz, typ))
            if playable(g, trial, s, t) and all(chest_reachable(g, trial, s, cc) for cc in trial.chests):
                obj = trial; taken |= zone; break
    walk = shortest_path(g, obj, s, t)
    return dict(grid=g, start=tuple(s), goal=tuple(t), obj=obj, walk=walk, floors=nfloors)


def chest_reachable(g, obj, s, c):
    R = reachable(g, obj, s); z, y, x = c
    return any((z, y + dy, x + dx) in R for dy, dx in HORIZ)


def sample_v2(n, seed, D=32, **kw):
    rng = np.random.default_rng(seed); out = []
    while len(out) < n:
        lv = make_dungeon_v2(rng, D, **kw)
        if lv is not None: out.append(lv)
    return out
