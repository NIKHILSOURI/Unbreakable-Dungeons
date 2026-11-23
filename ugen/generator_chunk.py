"""Chunk generator for endless mode (spec 3.2 long mode, 8.5). Deviation from the spec, stated in the summary: chunks are
built directly as 32^3 levels with an entrance cell on the entrance face and an exit cell on an exit face, instead of
cutting a 32 x 32 x 32n dungeon; the chain stitch then joins them. Same rooms, stairs and objects as generator v2.

Faces name the direction of travel, as in E9: entering with face "+x" means the entrance is on x = 0; "-y" on y = 31;
"+y" on y = 0. Exits: "+x" on x = 31, "-y" on y = 0, "+y" on y = 31 (never back towards the entrance side).
Depth bin b (spec v5 difficulty schedule): floors 1-2 (b0), 2 (b1), 2-3 (b2), 3 (b3), so floor changes >= b // 2;
key/door pairs with probability 0.2 + 0.2 b (two pairs half the time when b >= 2); hazard zones ~ Uniform{0..b+1}.
The entrance floor height is one of {1, 11, 17, 21} (every floor height a previous exit can have); the exit is on the
floor farthest from it."""
import numpy as np
from .voxels import AIR, SOLID, STAIR, HORIZ
from .objects import Objects, World, shortest_path, playable, reachable, door_necessary, SIZES
from .generator_v2 import _room_around, _room_cells, chest_reachable, DIRS

HEIGHTS = (1, 11, 17, 21)
SETS = {1: [(h,) for h in HEIGHTS], 2: [(a, b) for a in HEIGHTS for b in HEIGHTS if b - a >= 6], 3: [(1, 11, 17), (1, 11, 21)]}
F_BY_DEPTH = {0: (1, 2), 1: (2,), 2: (2, 3), 3: (3,)}
ENTRY = ("+x", "-y", "+y")
EXITS = {"+x": ("+x", "-y", "+y"), "-y": ("+x", "-y"), "+y": ("+x", "+y")}


def entry_cell(face, z, k, D=32):
    return {"+x": (z, k, 0), "-y": (z, D - 1, k), "+y": (z, 0, k)}[face]


def exit_cell_on(face, z, k, D=32):
    return {"+x": (z, k, D - 1), "-y": (z, 0, k), "+y": (z, D - 1, k)}[face]


def structure_floors(rng, floors, D=32):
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
    return g, rooms


def link(g, cell, rooms_f):
    """2-high L corridor from a boundary cell to the nearest room centre on its floor."""
    z, y, x = cell
    cy, cx = min(((r[0] + r[2] // 2, r[1] + r[3] // 2) for r in rooms_f), key=lambda c: abs(c[0] - y) + abs(c[1] - x))
    xa, xb = sorted((x, cx)); ya, yb = sorted((y, cy))
    if y in (0, g.shape[1] - 1):                       # on a y face: leave along y first
        g[z:z + 2, ya:yb + 1, x] = AIR; g[z:z + 2, cy, xa:xb + 1] = AIR
    else:
        g[z:z + 2, y, xa:xb + 1] = AIR; g[z:z + 2, ya:yb + 1, cx] = AIR


def make_chunk(rng, face, exit_face, b, z_in, D=32, max_chests=3):
    F = int(rng.choice(F_BY_DEPTH[b])); opts = [s for s in SETS[F] if z_in in s]
    floors = list(opts[int(rng.integers(len(opts)))])
    st = structure_floors(rng, floors, D)
    if st is None: return None
    g, rooms = st
    z_out = max(floors, key=lambda f: abs(f - z_in))
    s = entry_cell(face, z_in, int(rng.integers(3, D - 3)), D); t = exit_cell_on(exit_face, z_out, int(rng.integers(3, D - 3)), D)
    if s == t: return None
    link(g, s, rooms[z_in]); link(g, t, rooms[z_out])
    w0 = World(g); obj = Objects()
    if not (w0.walkable(s, 0) and w0.walkable(t, 0)): return None
    path = shortest_path(g, obj, s, t)
    if path is None or len(path) < 12: return None
    # ---- keys and doors (depth schedule) ----
    npairs = 0
    if rng.random() < 0.2 + 0.2 * b: npairs = 2 if (b >= 2 and rng.random() < 0.5) else 1
    doors = []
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
    allroom = [c for f in floors for r in rooms[f] for c in _room_cells(g, f, r, w0)]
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
    # ---- hazards: Uniform{0..b+1} zones (spec v5 schedule), never on the walk ----
    for _ in range(int(rng.integers(0, b + 2))):
        for _try in range(20):
            c = allroom[int(rng.integers(len(allroom)))]; sz = int(rng.choice(SIZES)); typ = int(rng.integers(2))
            zone = {(c[0], c[1] + dy, c[2] + dx) for dy in range(sz) for dx in range(sz)}
            if zone & on_walk or zone & taken: continue
            trial = obj.copy(); trial.hazards.append((c[0], c[1], c[2], sz, typ))
            if playable(g, trial, s, t) and all(chest_reachable(g, trial, s, cc) for cc in trial.chests):
                obj = trial; taken |= zone; break
    walk = shortest_path(g, obj, s, t)
    return dict(grid=g, start=tuple(s), goal=tuple(t), obj=obj, walk=walk, floors=len(floors), face=face, exit_face=exit_face, depth=b)


def sample_chunks(n, seed, D=32):
    rng = np.random.default_rng(seed); out = []
    while len(out) < n:
        face = ENTRY[int(rng.integers(3))]; ef = EXITS[face][int(rng.integers(len(EXITS[face])))]
        b = int(rng.integers(4)); z_in = HEIGHTS[int(rng.integers(4))]
        lv = make_chunk(rng, face, ef, b, z_in, D)
        if lv is not None: out.append(lv)
    return out
