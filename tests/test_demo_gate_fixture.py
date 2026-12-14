"""A short checker-verified corridor shared with the browser regression (demo_gates.cjs)."""
import base64
import json
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ugen.checker import replay


def checked_chunk():
    grid = np.ones((32, 32, 32), dtype=np.int8)
    for x in range(2, 9):
        feet_z = 2 if x in (4, 6) else 1
        grid[feet_z:6, 4, x] = 0
        grid[7:9, 4, x] = 0  # A different storey, separated by the ceiling at 6.
    key, door = (1, 4, 3), (1, 4, 5)
    start, goal = (2, 4, 4), (2, 4, 6)
    walk = [start, key, start, door, goal]
    assert replay(grid, start, goal, walk, [key], [door]) == (True, "ok")
    assert not replay(grid, start, goal, [start, door, goal], [key], [door])[0]
    assert not replay(grid, start, goal, [start, (3, 4, 5), goal], [key], [door])[0]
    return dict(k=0, pos=[0, 0], depth=0, grid=base64.b64encode(grid.tobytes()).decode("ascii"),
                start=start, exit=goal, keys=[key], doors=[door], chests=[], hazards=[],
                hazard_off=[], walk=walk, gen_ms=0, from_disk=False, disk_ms=0)


def test_checker_raised_door_corridor():
    checked_chunk()


if __name__ == "__main__":
    print(json.dumps(checked_chunk()))
