"""Long-mode generator (spec 3.2 long mode): a 32 x 32 x 32n dungeon (n in 3..6) along x, cut into n chunks of 32^3.
- Each 32-wide segment gets its own floors, rooms and stairs (the chunk structure), with the spec v5 depth schedule:
  the dungeon starts at a random chain index i0 in 0..4 and segment j has depth bin min((i0 + j) // 2, 3).
- At every cut a room straddles the cut (2-5 cells on each side) on the floor where the route crosses, so walls and
  floors continue across the seam as they do in one dungeon. The route crosses each cut once, through that room: the
  previous chunk's exit cell (x = 31) and the next chunk's entrance cell (x = 0) have the same (z, y).
- Objects are placed per chunk after the cut (so nothing straddles a cut), with the depth schedule, and every chunk is
  playable from its entrance to its exit with every door necessary.
- Each chunk is rotated by 0, 90 or 270 degrees about z, so chunks travel +x, -y or +y (the directions chains use).
  Chunks run straight through: the exit face is the entrance face's opposite side."""
import numpy as np
from .voxels import AIR, SOLID, STAIR, HORIZ
from .objects import Objects, World, shortest_path, playable, reachable, door_necessary, SIZES
from .generator_v2 import chest_reachable
from .generator_chunk import HEIGHTS, SETS, F_BY_DEPTH, structure_floors

ROT_FACE = {0: "+x", 1: "-y", 3: "+y"}       # np.rot90(k, axes=(1, 2)) maps travel +x to these


def rot_pt(p, k, D=32):
    z, y, x = p
    if k == 0: return (z, y, x)
    if k == 1: return (z, D - 1 - x, y)
    if k == 3: return (z, x, D - 1 - y)
    raise ValueError(k)


def _corridor(G, cell, rooms, off):
    """2-high L corridor (along x first) from a cell to the nearest room centre of one segment (rooms in local x)."""
    z, y, x = cell
    cy, cx = min(((r[0] + r[2] // 2, off + r[1] + r[3] // 2) for r in rooms), key=lambda c: abs(c[0] - y) + abs(c[1] - x))
    xa, xb = sorted((x, cx)); ya, yb = sorted((y, cy))
    G[z:z + 2, y, xa:xb + 1] = AIR; G[z:z + 2, ya:yb + 1, cx] = AIR


def make_long(rng, n, i0, D=32):
    X = D * n; G = np.full((D, D, X), SOLID, np.int8); segs = []; z_in = HEIGHTS[int(rng.integers(4))]
    for j in range(n):
        b = min((i0 + j) // 2, 3); F = int(rng.choice(F_BY_DEPTH[b])); opts = [s for s in SETS[F] if z_in in s]
        floors = list(opts[int(rng.integers(len(opts)))]); st = structure_floors(rng, floors, D)
        if st is None: return None
        g, rooms = st; z_out = max(floors, key=lambda f: abs(f - z_in))
        G[:, :, D * j:D * (j + 1)] = g; segs.append(dict(b=b, rooms=rooms, z_in=z_in, z_out=z_out)); z_in = z_out
    cross = []
    for j in range(n - 1):                                         # a room straddling each cut, on the crossing floor
        z = segs[j]["z_out"]; h = int(rng.integers(3, 7)); y0 = int(rng.integers(2, D - 2 - h)); xc = D * (j + 1)
        a, c = int(rng.integers(2, 6)), int(rng.integers(2, 6))
        G[z:z + 3, y0:y0 + h, xc - a:xc + c] = AIR; yc = y0 + int(rng.integers(h)); cross.append((z, yc))
        _corridor(G, (z, yc, xc - 1), segs[j]["rooms"][z], D * j); _corridor(G, (z, yc, xc), segs[j + 1]["rooms"][z], D * (j + 1))
    s0 = (segs[0]["z_in"], int(rng.integers(3, D - 3)), 0); _corridor(G, s0, segs[0]["rooms"][s0[0]], 0)
    tN = (segs[-1]["z_out"], int(rng.integers(3, D - 3)), X - 1); _corridor(G, tN, segs[-1]["rooms"][tN[0]], D * (n - 1))
    out = []
    for j in range(n):
        g = G[:, :, D * j:D * (j + 1)].copy()
        s = (s0[0], s0[1], 0) if j == 0 else (cross[j - 1][0], cross[j - 1][1], 0)
        t = (tN[0], tN[1], D - 1) if j == n - 1 else (cross[j][0], cross[j][1], D - 1)
        w0 = World(g)
        if not (w0.walkable(s, 0) and w0.walkable(t, 0)) or shortest_path(g, Objects(), s, t) is None: return None
        out.append(dict(grid=g, start=s, goal=t, depth=segs[j]["b"], idx=j))
    return out


def place_objects(rng, g, s, t, b, D=32, max_chests=3):
    """Keys/doors, chests and hazards on one chunk with the depth schedule (as generator_chunk.make_chunk)."""
    obj = Objects(); path = shortest_path(g, obj, s, t)
    if path is None or len(path) < 12: return None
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
    walk = shortest_path(g, obj, s, t); on_walk = set(walk); w0 = World(g)
    floor = [tuple(int(v) for v in c) for c in zip(*np.nonzero(g == AIR)) if w0.walkable(tuple(int(v) for v in c), 0) and g[c[0] - 1, c[1], c[2]] != STAIR]
    def by_wall(c):
        z, y, x = c
        return any(0 <= y + dy < D and 0 <= x + dx < D and g[z, y + dy, x + dx] != AIR for dy, dx in HORIZ)
    taken = on_walk | set(obj.keys) | set(obj.doors)
    ch = [c for c in floor if by_wall(c) and c not in taken]
    for _ in range(int(rng.integers(0, max_chests + 1))):
        if not ch: break
        c = ch[int(rng.integers(len(ch)))]; trial = obj.copy(); trial.chests.append(c)
        if playable(g, trial, s, t) and chest_reachable(g, trial, s, c):
            obj = trial; taken.add(c); ch = [x for x in ch if x != c]
    for _ in range(int(rng.integers(0, b + 2))):
        for _try in range(20):
            c = floor[int(rng.integers(len(floor)))]; sz = int(rng.choice(SIZES)); typ = int(rng.integers(2))
            zone = {(c[0], c[1] + dy, c[2] + dx) for dy in range(sz) for dx in range(sz)}
            if zone & on_walk or zone & taken: continue
            trial = obj.copy(); trial.hazards.append((c[0], c[1], c[2], sz, typ))
            if playable(g, trial, s, t) and all(chest_reachable(g, trial, s, cc) for cc in trial.chests):
                obj = trial; taken |= zone; break
    return obj, shortest_path(g, obj, s, t)


def sample_long_chunks(n_chunks, seed, D=32):
    """Chunks cut from long dungeons, objects placed per chunk, each chunk rotated to travel +x, -y or +y.
    Every chunk records the long dungeon it came from (lid, local to this call) and its index, for seam references."""
    rng = np.random.default_rng(seed); out = []; lid = 0
    while len(out) < n_chunks:
        L = make_long(rng, int(rng.integers(3, 7)), int(rng.integers(0, 5)), D)
        if L is None: continue
        for ch in L:
            k = int(rng.choice([0, 1, 3]))
            g = np.ascontiguousarray(np.rot90(ch["grid"], k, axes=(1, 2))); s = rot_pt(ch["start"], k, D); t = rot_pt(ch["goal"], k, D)
            res = None
            for _ in range(3):
                res = place_objects(rng, g, s, t, ch["depth"], D)
                if res is not None: break
            if res is None: continue
            obj, walk = res
            out.append(dict(grid=g, start=s, goal=t, obj=obj, walk=walk, face=ROT_FACE[k], exit_face=ROT_FACE[k], depth=ch["depth"],
                            lid=lid, idx=ch["idx"], rot=k, floors=len({c[0] for c in walk if g[c[0] - 1, c[1], c[2]] != STAIR})))
        lid += 1
    return out[:n_chunks]
