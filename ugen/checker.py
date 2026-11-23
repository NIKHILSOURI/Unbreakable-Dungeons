"""Independent witness-walk checker (spec Section 2.4). Written from the spec only: imports nothing from validator.py,
objects.py's World, route.py or guarantee code, so a bug there cannot hide a bug here.
Input objects are plain lists: keys, doors, chests, hazard cells (already expanded)."""
AIR = 0


def replay(grid, start, goal, walk, keys=(), doors=(), chests=(), hazard_cells=()):
    D = grid.shape[0]; keys = [tuple(k) for k in keys]; doors = [tuple(d) for d in doors]
    chest = {tuple(c) for c in chests}; haz = {tuple(h) for h in hazard_cells}
    door_cells = {}
    for i, (z, y, x) in enumerate(doors):
        door_cells[(z, y, x)] = i; door_cells[(z + 1, y, x)] = i

    def passable(c, bits):
        z, y, x = c
        if not (0 <= z < D and 0 <= y < D and 0 <= x < D): return False
        if int(grid[z, y, x]) != AIR or c in chest: return False
        i = door_cells.get(c)
        return i is None or (bits >> i) & 1 == 1

    def walkable(c, bits):
        z, y, x = c
        if not (0 < z < D - 1): return False
        return passable(c, bits) and passable((z + 1, y, x), bits) and int(grid[z - 1, y, x]) != AIR and c not in haz

    if not walk: return False, "empty walk"
    walk = [tuple(int(v) for v in c) for c in walk]
    if walk[0] != tuple(start): return False, "does not start at the start"
    if walk[-1] != tuple(goal): return False, "does not end at the goal"
    bits = 0
    for i, k in enumerate(keys):
        if walk[0] == k: bits |= 1 << i
    if not walkable(walk[0], bits): return False, "start not walkable"
    for n, (a, b) in enumerate(zip(walk[:-1], walk[1:])):
        dz, dy, dx = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        if abs(dy) + abs(dx) != 1 or abs(dz) > 1: return False, f"step {n}: not a legal move"
        if dz == 1 and not passable((a[0] + 2, a[1], a[2]), bits): return False, f"step {n}: no head room to climb"
        if not walkable(b, bits): return False, f"step {n}: target not walkable"
        for i, k in enumerate(keys):
            if b == k: bits |= 1 << i
    return True, "ok"
